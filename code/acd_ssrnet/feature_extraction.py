from __future__ import annotations

"""
第二阶段真实数据特征抽取工具 / Stage 2 feature extraction utilities for real data.

本模块把论文中的“上游特征抽取模块”工程化为可复用代码：
1. 将长语音切成固定时长片段；
2. 为每个片段抽取通用语音特征、情感特征、通用文本特征和认知歪曲特征；
3. 生成现有 ACD-SSRNet 模型可直接读取的 `.npz` 张量。

This module implements the upstream feature-extraction stage described in the
paper:
1. split each long call recording into fixed-duration segments;
2. extract general speech, affective, general text, and cognitive-distortion
   features for every segment;
3. produce `.npz` tensors that can be consumed by the existing ACD-SSRNet model.

说明 / Notes:
- 当前项目采用两阶段结构：第一阶段训练 CD-RoBERTa，第二阶段使用该模型参与
  真实语音特征构建与主模型训练。
- 正式模式要求全部上游模型可用：diarization、SenseVoice、WavLM、RoBERTa、
  Emotion2Vec 和训练后的 CD-RoBERTa。

- The current project follows a two-stage structure: Stage 1 trains CD-RoBERTa,
  and Stage 2 uses it for real-speech feature building and downstream model training.
- The formal pipeline requires all upstream models: diarization, SenseVoice,
  WavLM, RoBERTa, Emotion2Vec, and trained CD-RoBERTa.
"""

import csv
import hashlib
import json
import math
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore


TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")


def read_text_with_auto_encoding(path: str | Path) -> str:
    """
    自动尝试常见中文编码读取文本 / Read text with common Chinese encodings.

    认知歪曲 TSV 常见来源可能是 UTF-8、GBK 或 GB18030。这里逐个尝试，最后
    使用替换模式保证脚本不中断。

    Cognitive-distortion TSV files may come in UTF-8, GBK, or GB18030. We try
    those encodings in order and finally fall back to replacement mode.
    """
    path = Path(path)
    raw = path.read_bytes()
    for encoding in TEXT_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


@dataclass
class CognitiveExample:
    """认知歪曲训练样本 / One cognitive-distortion text example."""

    labels: np.ndarray
    text: str

    @property
    def has_distortion(self) -> int:
        """是否含任一类认知歪曲 / Whether any distortion label is positive."""
        return int(self.labels.sum() > 0)


@dataclass
class AudioSegment:
    """
    语音片段元数据 / Audio segment metadata.

    audio 是单声道 waveform；start/end 使用秒为单位；speaker 为空表示没有使用
    diarization 或无法确定说话人。

    audio is a mono waveform; start/end are in seconds; speaker is empty when
    diarization is not used or no speaker can be identified.
    """

    audio: np.ndarray
    start: float
    end: float
    speaker: str = ""


def audio_segment_audit_row(
    index: int,
    segment: AudioSegment,
    text: str,
    *,
    original_speaker: str | None = None,
    selected_speaker: str | None = None,
    kept_for_model: bool = True,
) -> dict[str, Any]:
    """
    构造可审计片段记录 / Build an auditable segment record.

    中文：该记录专门用于保存“分割时间戳、ASR 文本、原始说话人、大模型修正后说话人、
    是否作为来电者片段进入模型”等信息，便于论文复查和人工质检。

    English: This record stores diarization timestamps, ASR text, original
    speaker, LLM-corrected speaker, and whether the segment is kept as a caller
    segment for the model, making the pipeline auditable.
    """
    corrected_speaker = str(segment.speaker or "")
    original = str(original_speaker if original_speaker is not None else corrected_speaker)
    return {
        "index": int(index),
        "start_seconds": float(segment.start),
        "end_seconds": float(segment.end),
        "duration_seconds": float(max(0.0, segment.end - segment.start)),
        "original_speaker": original,
        "speaker": corrected_speaker,
        "corrected_speaker": corrected_speaker,
        "speaker_changed_by_llm": bool(original != corrected_speaker),
        "selected_caller_speaker": str(selected_speaker or ""),
        "kept_for_model": bool(kept_for_model),
        "text": str(text or ""),
    }


def load_cognitive_tsv(path: str | Path, num_label_columns: int = 12) -> list[CognitiveExample]:
    """
    读取 SocialCD 风格 TSV / Load a SocialCD-style TSV file.

    文件约定：前 12 列是多标签认知歪曲标注，最后一列是中文文本。若文本中本身
    含制表符，后续列会被重新拼回文本，提升容错性。

    Expected format: the first 12 columns are multi-label cognitive-distortion
    annotations and the last column is Chinese text. If the text itself contains
    tabs, the trailing columns are joined back into text for robustness.
    """
    content = read_text_with_auto_encoding(path)
    examples: list[CognitiveExample] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= num_label_columns:
            raise ValueError(f"{path}:{line_no} has too few columns for a cognitive TSV row.")
        try:
            labels = np.asarray([int(float(x)) for x in parts[:num_label_columns]], dtype=np.float32)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no} has non-numeric label columns.") from exc
        text = "\t".join(parts[num_label_columns:]).strip()
        examples.append(CognitiveExample(labels=labels, text=text))
    return examples


def stable_hash_vector(text: str, dim: int, salt: str = "acd") -> np.ndarray:
    """
    将文本映射为确定性哈希向量 / Convert text into a deterministic hash vector.

    这是缺少 RoBERTa 或转写文本时的轻量退回方案。它不是语义模型，但具备两个
    工程优点：维度稳定、重复运行完全一致。

    This fallback is used when RoBERTa or transcripts are unavailable. It is not
    a semantic model, but it has stable dimensions and deterministic outputs.
    """
    vec = np.zeros(dim, dtype=np.float32)
    text = (text or "").strip()
    if not text:
        return vec

    # 中文按字符 n-gram，英文按 token；两类都加入，兼容混合文本。
    # Use character n-grams for Chinese and word-like tokens for English/mixed text.
    tokens: list[str] = []
    compact = re.sub(r"\s+", "", text)
    for n in (1, 2, 3):
        tokens.extend(compact[i : i + n] for i in range(max(0, len(compact) - n + 1)))
    tokens.extend(re.findall(r"[A-Za-z0-9_]+", text.lower()))

    for token in tokens:
        digest = hashlib.blake2b(f"{salt}:{token}".encode("utf-8", errors="ignore"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _projection_matrix(in_dim: int, out_dim: int, salt: str) -> np.ndarray:
    """
    构造确定性随机投影矩阵 / Build a deterministic random projection matrix.

    该矩阵只用于轻量声学特征退回路径，使手工统计量可以投影到 WavLM/Emotion2Vec
    常用的 1024 维空间。

    The matrix is only used in the fallback acoustic path, projecting handcrafted
    statistics into a WavLM/Emotion2Vec-like 1024-dimensional space.
    """
    digest = hashlib.blake2b(salt.encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little") % (2**32)
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0 / math.sqrt(max(1, in_dim)), size=(in_dim, out_dim)).astype(np.float32)
    return mat


_PROJECTION_CACHE: dict[tuple[int, int, str], np.ndarray] = {}


def deterministic_project(x: np.ndarray, out_dim: int, salt: str) -> np.ndarray:
    """确定性投影 / Deterministically project a vector to the requested dimension."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    key = (x.shape[0], out_dim, salt)
    if key not in _PROJECTION_CACHE:
        _PROJECTION_CACHE[key] = _projection_matrix(x.shape[0], out_dim, salt)
    projected = np.tanh(x @ _PROJECTION_CACHE[key])
    return projected.astype(np.float32)


def linear_resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """
    使用线性插值重采样 / Resample audio with linear interpolation.

    这样在没有 torchaudio/librosa/scipy 时仍能工作。正式实验建议安装 torchaudio
    获得更高质量的重采样。

    This keeps the project runnable without torchaudio/librosa/scipy. For formal
    experiments, torchaudio resampling is recommended.
    """
    if source_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    if len(audio) == 0:
        return audio.astype(np.float32)
    duration = len(audio) / float(source_sr)
    new_len = max(1, int(round(duration * target_sr)))
    old_t = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    new_t = np.linspace(0.0, duration, num=new_len, endpoint=False)
    return np.interp(new_t, old_t, audio).astype(np.float32)


def load_audio_mono(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    读取单声道音频并重采样 / Load mono audio and resample it.

    优先使用 torchaudio；若不可用，则退回 soundfile；最后退回 Python 标准库 wave
    读取 PCM WAV。当前自杀样例为 WAV 文件，因此标准库路径也能覆盖基本需求。

    torchaudio is preferred, then soundfile, and finally Python's wave module for
    PCM WAV files. The current suicide examples are WAV files, so the standard
    library fallback covers the basic path.
    """
    path = Path(path)

    try:
        import torchaudio  # type: ignore

        waveform, sample_rate = torchaudio.load(str(path))
        waveform = waveform.mean(dim=0, keepdim=False)
        if int(sample_rate) != target_sr:
            waveform = torchaudio.functional.resample(waveform, int(sample_rate), target_sr)
        audio = waveform.detach().cpu().numpy().astype(np.float32)
        return audio, target_sr
    except Exception:
        pass

    try:
        import soundfile as sf  # type: ignore

        audio, sample_rate = sf.read(str(path), always_2d=True)
        mono = audio.mean(axis=1).astype(np.float32)
        mono = linear_resample(mono, int(sample_rate), target_sr)
        return mono, target_sr
    except Exception:
        pass

    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    data = linear_resample(data, int(sample_rate), target_sr)
    return data.astype(np.float32), target_sr


def write_wav_mono(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """
    写出单声道 PCM WAV / Write mono PCM WAV.

    ASR 和 emotion2vec 等上游模型常接受文件路径输入，因此这里提供一个统一的
    临时 WAV 写出函数。音频会被裁剪到 [-1, 1] 并保存为 16-bit PCM。

    ASR and emotion2vec backends often accept file paths, so this helper writes
    a temporary 16-bit PCM WAV after clipping audio to [-1, 1].
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return path


def _new_temp_wav(segment: np.ndarray, sample_rate: int) -> Path:
    """写一个临时 WAV / Write one temporary WAV."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    return write_wav_mono(tmp_path, segment, sample_rate)


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    segment_seconds: float = 30.0,
    hop_seconds: float | None = None,
    min_segment_seconds: float = 2.0,
    max_segments: int = 256,
) -> list[np.ndarray]:
    """
    将长语音切成片段 / Split a long recording into segments.

    论文针对长热线语音做片段级建模。这里默认每 30 秒切一个片段，与论文描述
    保持一致；hop_seconds 为空时不重叠。

    The paper models long hotline calls at segment level. The default segment
    length is 30 seconds, matching the described setup. When hop_seconds is not
    provided, segments are non-overlapping.
    """
    audio = np.asarray(audio, dtype=np.float32)
    seg_len = max(1, int(round(segment_seconds * sample_rate)))
    hop_len = seg_len if hop_seconds is None else max(1, int(round(hop_seconds * sample_rate)))
    min_len = max(1, int(round(min_segment_seconds * sample_rate)))
    if len(audio) == 0:
        return [np.zeros(seg_len, dtype=np.float32)]
    if len(audio) <= seg_len:
        return [audio]

    segments: list[np.ndarray] = []
    start = 0
    while start < len(audio) and len(segments) < max_segments:
        end = min(start + seg_len, len(audio))
        chunk = audio[start:end]
        if len(chunk) >= min_len:
            segments.append(chunk)
        if end >= len(audio):
            break
        start += hop_len
    return segments or [audio[:seg_len]]


def fixed_audio_segments(
    audio: np.ndarray,
    sample_rate: int,
    segment_seconds: float = 30.0,
    hop_seconds: float | None = None,
    min_segment_seconds: float = 2.0,
    max_segments: int = 256,
) -> list[AudioSegment]:
    """
    固定窗口切分并保留时间戳 / Fixed-window segmentation with timestamps.

    当没有 diarization 模型或 diarization 失败时使用该路径。
    This path is used when diarization is unavailable or fails.
    """
    audio = np.asarray(audio, dtype=np.float32)
    seg_len = max(1, int(round(segment_seconds * sample_rate)))
    hop_len = seg_len if hop_seconds is None else max(1, int(round(hop_seconds * sample_rate)))
    min_len = max(1, int(round(min_segment_seconds * sample_rate)))
    if len(audio) == 0:
        return [AudioSegment(audio=np.zeros(seg_len, dtype=np.float32), start=0.0, end=segment_seconds)]
    if len(audio) <= seg_len:
        return [AudioSegment(audio=audio, start=0.0, end=len(audio) / float(sample_rate))]

    segments: list[AudioSegment] = []
    start = 0
    while start < len(audio) and len(segments) < max_segments:
        end = min(start + seg_len, len(audio))
        chunk = audio[start:end]
        if len(chunk) >= min_len:
            segments.append(
                AudioSegment(
                    audio=chunk,
                    start=start / float(sample_rate),
                    end=end / float(sample_rate),
                )
            )
        if end >= len(audio):
            break
        start += hop_len
    return segments or [AudioSegment(audio=audio[:seg_len], start=0.0, end=min(len(audio), seg_len) / float(sample_rate))]


class SpeakerDiarizationSegmenter:
    """
    说话人分割后端 / Speaker diarization segmenter.

    默认使用 `pretrained_model/speaker-diarization-community-1`。本类只负责产生
    diarization 片段；如果没有显式 caller_speaker，来电者选择会在 ASR 后由
    LLMCallerSpeakerSelector 根据转写文本和说话角色判断。

    The default backend is `pretrained_model/speaker-diarization-community-1`.
    This class only produces diarized segments. If caller_speaker is not
    explicitly supplied, caller selection is performed after ASR by
    LLMCallerSpeakerSelector using transcripts and speaking roles.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | Any = "cpu",
        caller_speaker: str | None = None,
        min_segment_seconds: float = 2.0,
        force_fixed: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = device
        self.caller_speaker = caller_speaker
        self.min_segment_seconds = float(min_segment_seconds)
        self.backend = "fixed"
        self.pipeline: Any = None
        self.error: str | None = None

        if force_fixed:
            self.error = "fixed-window segmentation requested"
            return
        if self.model_dir is None:
            self.error = "diarization model directory is empty; fixed-window segmentation will be used"
            return

        try:
            from pyannote.audio import Pipeline  # type: ignore

            self.pipeline = Pipeline.from_pretrained(str(self.model_dir))
            if torch is not None and str(device) == "cuda":
                self.pipeline.to(torch.device("cuda"))
            self.backend = "pyannote"
            self.error = None
        except Exception as exc:
            self.error = f"pyannote diarization failed to load: {exc}"
            self.backend = "fixed"
            self.pipeline = None

    @property
    def available(self) -> bool:
        """diarization 后端是否可用 / Whether diarization backend is available."""
        return self.backend == "pyannote" and self.pipeline is not None

    def _iter_tracks(self, diarization: Any) -> Iterable[tuple[float, float, str]]:
        """从 pyannote 输出中抽取 turn / Extract turns from pyannote output."""
        source = getattr(diarization, "exclusive_speaker_diarization", None)
        if source is None:
            source = getattr(diarization, "speaker_diarization", diarization)
        try:
            iterator = source.itertracks(yield_label=True)
            for turn, _track, speaker in iterator:
                yield float(turn.start), float(turn.end), str(speaker)
        except Exception:
            try:
                for turn, speaker in source:
                    yield float(turn.start), float(turn.end), str(speaker)
            except Exception:
                return

    def _select_speaker(self, turns: list[tuple[float, float, str]]) -> str | None:
        """
        仅返回人工指定的来电者说话人 / Return only a manually specified caller speaker.

        中文：未指定时返回 None，保留所有说话人片段，等待 ASR 后由本地 Qwen3 判断来电者。

        English: Without a manual speaker id, return None and keep all speakers
        until local Qwen3 selects the caller after ASR.
        """
        if self.caller_speaker:
            return self.caller_speaker
        return None

    def segment(
        self,
        audio_path: str | Path,
        audio: np.ndarray,
        sample_rate: int,
        segment_seconds: float,
        hop_seconds: float | None,
        max_segments: int,
    ) -> tuple[list[AudioSegment], dict[str, Any]]:
        """
        执行说话人分割 / Run speaker diarization.

        返回片段列表和分割报告。若 diarization 不可用则自动退回固定窗口切分。
        Returns segments and a report. Falls back to fixed-window segmentation
        when diarization is unavailable.
        """
        if not self.available:
            segments = fixed_audio_segments(
                audio,
                sample_rate,
                segment_seconds=segment_seconds,
                hop_seconds=hop_seconds,
                min_segment_seconds=self.min_segment_seconds,
                max_segments=max_segments,
            )
            return segments, {
                "backend": "fixed",
                "available": False,
                "error": self.error,
                "selected_speaker": "",
                "num_raw_turns": 0,
            }

        try:
            if torch is not None:
                waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
                diarization_input: Any = {"waveform": waveform, "sample_rate": int(sample_rate)}
            else:
                diarization_input = str(audio_path)
            diarization = self.pipeline(diarization_input, num_speakers=2)
            turns = list(self._iter_tracks(diarization))
            selected = self._select_speaker(turns)
            segments: list[AudioSegment] = []
            for start_sec, end_sec, speaker in turns:
                if selected and speaker != selected:
                    continue
                start_idx = max(0, int(round(start_sec * sample_rate)))
                end_idx = min(len(audio), int(round(end_sec * sample_rate)))
                if end_idx <= start_idx:
                    continue
                if (end_idx - start_idx) / float(sample_rate) < self.min_segment_seconds:
                    continue
                segments.append(
                    AudioSegment(
                        audio=audio[start_idx:end_idx],
                        start=start_idx / float(sample_rate),
                        end=end_idx / float(sample_rate),
                        speaker=speaker,
                    )
                )
                if len(segments) >= max_segments:
                    break
            if not segments:
                raise ValueError("diarization returned no usable caller segments")
            return segments, {
                "backend": self.backend,
                "available": True,
                "error": None,
                "selected_speaker": selected or "",
                "speaker_selection_source": "manual" if selected else "pending_llm",
                "num_raw_turns": len(turns),
            }
        except Exception as exc:
            self.error = f"diarization inference failed: {exc}"
            segments = fixed_audio_segments(
                audio,
                sample_rate,
                segment_seconds=segment_seconds,
                hop_seconds=hop_seconds,
                min_segment_seconds=self.min_segment_seconds,
                max_segments=max_segments,
            )
            return segments, {
                "backend": "fixed",
                "available": False,
                "error": self.error,
                "selected_speaker": "",
                "num_raw_turns": 0,
            }


def acoustic_statistics(segment: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    计算轻量声学统计量 / Compute lightweight acoustic statistics.

    这些统计量仅用于预训练语音模型不可用时的退回路径，包括能量、过零率、分位数
    和粗粒度频带能量。

    These statistics are used only when pretrained speech models are unavailable:
    energy, zero-crossing rate, percentiles, and coarse spectral-band energies.
    """
    x = np.asarray(segment, dtype=np.float32)
    if len(x) == 0:
        x = np.zeros(1, dtype=np.float32)
    x = np.nan_to_num(x)
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.float32))))) if len(x) > 1 else 0.0
    duration = float(len(x) / max(1, sample_rate))

    stats = [
        float(x.mean()),
        float(x.std()),
        rms,
        float(abs_x.mean()),
        float(abs_x.std()),
        float(abs_x.max(initial=0.0)),
        zcr,
        duration,
        float(np.percentile(x, 5)),
        float(np.percentile(x, 25)),
        float(np.percentile(x, 50)),
        float(np.percentile(x, 75)),
        float(np.percentile(x, 95)),
    ]

    # 粗粒度频谱：取前 32 个均匀频带的 log 能量。
    # Coarse spectrum: log energy over 32 uniformly spaced frequency bands.
    n_fft = int(2 ** math.ceil(math.log2(max(256, min(len(x), sample_rate)))))
    spectrum = np.abs(np.fft.rfft(x[:n_fft], n=n_fft)).astype(np.float32)
    bands = np.array_split(spectrum, 32)
    band_energy = [float(np.log1p(np.mean(b * b))) if len(b) else 0.0 for b in bands]
    base = np.asarray(stats + band_energy, dtype=np.float32)
    base = np.nan_to_num(base)
    base = (base - base.mean()) / (base.std() + 1e-6)
    return base.astype(np.float32)


def fallback_acoustic_embedding(segment: np.ndarray, sample_rate: int, dim: int = 1024, salt: str = "speech") -> np.ndarray:
    """退回声学嵌入 / Fallback acoustic embedding."""
    return deterministic_project(acoustic_statistics(segment, sample_rate), dim, salt=salt)


class SpeechToTextTranscriber:
    """
    语音转文本后端 / Speech-to-text backend.

    该类优先尝试本地 ASR 模型：
    1. FunASR `AutoModel`，适合 Paraformer 等中文 ASR 模型；
    2. transformers `pipeline("automatic-speech-recognition")`，适合 Whisper/Wav2Vec2
       ASR 模型。

    若没有提供 ASR 模型或依赖不可用，则返回空转写。这样项目结构仍是完整的
    `语音分割 -> ASR -> 特征抽取 -> 预测`，后续只需把 ASR 模型目录放入
    pretrained_model 并传入 `--asr-model-dir` 即可启用真实转写。

    This class first tries local ASR models:
    1. FunASR `AutoModel`, suitable for Chinese Paraformer-style ASR models;
    2. transformers `pipeline("automatic-speech-recognition")`, suitable for
       Whisper/Wav2Vec2 ASR models.

    If no ASR model or dependency is available, it returns empty transcripts.
    The pipeline shape remains complete: segmentation -> ASR -> feature
    extraction -> prediction. Later, place an ASR model under pretrained_model
    and pass `--asr-model-dir` to enable real transcription.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | Any = "cpu",
        force_empty: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = device
        self.backend = "empty"
        self.model: Any = None
        self.error: str | None = None
        self.postprocess: Any = None

        if force_empty:
            self.error = "ASR fallback requested; transcripts will be blank"
            return
        if self.model_dir is None:
            self.error = "ASR model directory is empty; transcripts will be blank"
            return

        try:
            from funasr import AutoModel  # type: ignore

            kwargs = {
                "model": str(self.model_dir),
                "device": str(device),
                "disable_update": True,
                "trust_remote_code": True,
            }
            if (self.model_dir / "model.py").exists():
                kwargs["remote_code"] = str(self.model_dir / "model.py")
            self.model = AutoModel(**kwargs)
            try:
                from funasr.utils.postprocess_utils import rich_transcription_postprocess  # type: ignore

                self.postprocess = rich_transcription_postprocess
            except Exception:
                self.postprocess = None
            self.backend = "funasr"
            return
        except Exception as exc:
            self.error = f"FunASR unavailable or failed: {exc}"

        try:
            from modelscope.pipelines import pipeline  # type: ignore
            from modelscope.utils.constant import Tasks  # type: ignore

            self.model = pipeline(
                task=Tasks.auto_speech_recognition,
                model=str(self.model_dir),
                device="cuda:0" if str(device) == "cuda" else "cpu",
            )
            self.backend = "modelscope"
            self.error = None
            return
        except Exception as exc:
            previous = f"{self.error}; " if self.error else ""
            self.error = previous + f"ModelScope ASR failed: {exc}"

        try:
            from transformers import pipeline  # type: ignore

            device_id = 0 if str(device) == "cuda" else -1
            self.model = pipeline(
                task="automatic-speech-recognition",
                model=str(self.model_dir),
                device=device_id,
                local_files_only=True,
            )
            self.backend = "transformers"
            self.error = None
        except Exception as exc:
            previous = f"{self.error}; " if self.error else ""
            self.error = previous + f"transformers ASR failed: {exc}"
            self.backend = "empty"
            self.model = None

    @property
    def available(self) -> bool:
        """ASR 后端是否可用 / Whether an ASR backend is available."""
        return self.backend != "empty" and self.model is not None

    def _parse_funasr_text(self, result: Any) -> str:
        """解析 FunASR 输出文本 / Parse text from FunASR output."""
        item = result[0] if isinstance(result, list) and result else result
        text = ""
        if isinstance(item, dict):
            for key in ("text", "sentence", "preds", "value"):
                value = item.get(key)
                if isinstance(value, str):
                    text = value.strip()
                    break
            if isinstance(item.get("sentence_info"), list):
                parts = [str(x.get("text", "")).strip() for x in item["sentence_info"] if isinstance(x, dict)]
                text = "".join(parts).strip()
        elif isinstance(item, str):
            text = item.strip()
        if self.postprocess is not None and text:
            try:
                return str(self.postprocess(text)).strip()
            except Exception:
                return text
        return text

    def transcribe_segment(self, segment: np.ndarray, sample_rate: int) -> str:
        """转写单个语音片段 / Transcribe one audio segment."""
        if not self.available:
            return ""

        if self.backend == "funasr":
            try:
                result = self.model.generate(
                    input=np.asarray(segment, dtype=np.float32),
                    cache={},
                    language="auto",
                    use_itn=True,
                    fs=int(sample_rate),
                    batch_size_s=60,
                    merge_vad=False,
                )
                return self._parse_funasr_text(result)
            except Exception as exc:
                self.error = f"ASR inference failed: {exc}"
                return ""

        tmp_path = _new_temp_wav(segment, sample_rate)
        try:
            if self.backend == "modelscope":
                result = self.model(str(tmp_path))
                return self._parse_funasr_text(result)
            if self.backend == "transformers":
                result = self.model(str(tmp_path))
                if isinstance(result, dict):
                    return str(result.get("text", "")).strip()
                return str(result).strip()
        except Exception as exc:
            self.error = f"ASR inference failed: {exc}"
            return ""
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        return ""

    def transcribe_many(self, segments: list[np.ndarray], sample_rate: int) -> list[str]:
        """逐片段转写 / Transcribe segments one by one."""
        return [self.transcribe_segment(segment, sample_rate) for segment in segments]


class QwenCallerSpeakerSelector:
    """
    使用本地 Qwen3 校验说话人并识别来电者 / Verify speakers and identify the caller with local Qwen3.

    中文：
    diarization 只能给出 SPEAKER_00、SPEAKER_01 等匿名说话人，无法知道谁是来电者。
    因此本类在 ASR 之后，把每个说话人的总时长、轮次数和代表性文本片段提供给
    本地 `pretrained_model/Qwen3-0___6B`，由 Qwen3 根据语义角色检查局部说话人错误并判断来电者。
    模型必须只返回 JSON，例如 {"caller_speaker": "SPEAKER_01", "speaker_corrections": [...]}。

    English:
    Diarization only produces anonymous IDs such as SPEAKER_00 and SPEAKER_01.
    It cannot know which speaker is the caller. After ASR, this selector feeds
    per-speaker duration, turn counts, and representative transcript snippets to
    local `pretrained_model/Qwen3-0___6B`. The model must return JSON only, e.g.
    {"caller_speaker": "SPEAKER_01", "speaker_corrections": [...]}.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | Any = "cpu",
        force_fallback: bool = False,
        max_text_chars_per_speaker: int = 800,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = device
        self.max_text_chars_per_speaker = int(max_text_chars_per_speaker)
        self.backend = "unavailable"
        self.tokenizer: Any = None
        self.model: Any = None
        self.error: str | None = None
        if force_fallback:
            self.error = "Qwen caller selection fallback requested"
            return
        if self.model_dir is None:
            self.error = "Qwen caller model directory is empty"
            return
        try:
            if torch is None:
                raise RuntimeError("PyTorch is not available")
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                trust_remote_code=True,
                local_files_only=True,
            )
            dtype = torch.float16 if str(device) == "cuda" and torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            if str(device) == "cuda" and torch.cuda.is_available():
                self.model.to(torch.device("cuda"))
            else:
                self.model.to(torch.device("cpu"))
            self.model.eval()
            self.backend = "qwen3_local"
            self.error = None
        except Exception as exc:
            self.error = f"Qwen caller selector failed to load: {exc}"
            self.backend = "unavailable"
            self.tokenizer = None
            self.model = None

    @property
    def available(self) -> bool:
        """本地 Qwen3 是否可用 / Whether local Qwen3 is available."""
        return self.backend == "qwen3_local" and self.model is not None and self.tokenizer is not None

    def _speaker_summary(
        self,
        segments: list[AudioSegment],
        texts: list[str],
    ) -> list[dict[str, Any]]:
        """
        汇总每个匿名说话人的时长、轮次数和文本 / Summarize duration, turns, and text per speaker.

        中文：为了保护上下文长度，每个说话人的文本会截断到 max_text_chars_per_speaker。
        English: Per-speaker text is truncated to max_text_chars_per_speaker to
        keep the prompt compact.
        """
        stats: dict[str, dict[str, Any]] = {}
        for idx, (segment, text) in enumerate(zip(segments, texts)):
            speaker = segment.speaker or "UNKNOWN"
            item = stats.setdefault(
                speaker,
                {
                    "speaker": speaker,
                    "total_duration_seconds": 0.0,
                    "num_turns": 0,
                    "segments": [],
                    "transcript_excerpt": "",
                },
            )
            item["total_duration_seconds"] += max(0.0, float(segment.end - segment.start))
            item["num_turns"] += 1
            item["segments"].append(
                {
                    "index": idx,
                    "start_seconds": round(float(segment.start), 3),
                    "end_seconds": round(float(segment.end), 3),
                    "text": text,
                }
            )
        summaries: list[dict[str, Any]] = []
        for item in stats.values():
            non_empty_texts = [str(seg.get("text", "")).strip() for seg in item["segments"] if str(seg.get("text", "")).strip()]
            if non_empty_texts:
                sample_count = min(8, len(non_empty_texts))
                sample_indices = sorted({int(round(i * (len(non_empty_texts) - 1) / max(1, sample_count - 1))) for i in range(sample_count)})
                sampled_texts = [non_empty_texts[i][:120] for i in sample_indices]
                item["transcript_excerpt"] = " | ".join(sampled_texts)[: self.max_text_chars_per_speaker]
            else:
                item["transcript_excerpt"] = ""
            # 中文：segments 只保留前若干个代表片段，完整片段仍在 samples/*.segments.json 中保存。
            # English: Keep only representative segments in the prompt; full segments remain in samples/*.segments.json.
            item["segments"] = item["segments"][:8]
            summaries.append(item)
        summaries.sort(key=lambda row: str(row["speaker"]))
        return summaries

    def _segment_sequence(
        self,
        segments: list[AudioSegment],
        texts: list[str],
    ) -> list[dict[str, Any]]:
        """
        构造按时间排序的片段序列 / Build a time-ordered segment sequence.

        中文：该序列用于让 Qwen3 检查“某个片段是否更像相邻另一位说话人”，从而修正
        因语音风格相似造成的 diarization 局部错误。
        English: This sequence lets Qwen3 check whether a segment looks more
        consistent with a neighboring speaker, correcting local diarization
        mistakes caused by similar speaking styles.
        """
        rows: list[dict[str, Any]] = []
        for idx, (segment, text) in enumerate(zip(segments, texts)):
            rows.append(
                {
                    "index": idx,
                    "speaker": segment.speaker or "UNKNOWN",
                    "start_seconds": round(float(segment.start), 3),
                    "end_seconds": round(float(segment.end), 3),
                    "text": str(text or "")[:160],
                }
            )
        if len(rows) <= 24:
            return rows
        sample_indices = sorted({int(round(i * (len(rows) - 1) / 23.0)) for i in range(24)})
        return [rows[i] for i in sample_indices]

    def _extract_json_object(self, text: str) -> dict[str, Any]:
        """从大模型回复中提取 JSON 对象 / Extract a JSON object from an LLM response."""
        text = text.strip()
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1].strip()
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError(f"LLM response did not contain JSON: {text[:200]}")
        loaded = json.loads(match.group(0))
        if not isinstance(loaded, dict):
            raise ValueError("LLM response JSON is not an object.")
        return loaded

    def review_and_select(
        self,
        segments: list[AudioSegment],
        texts: list[str],
        audio_path: str | Path | None = None,
    ) -> tuple[list[AudioSegment], str | None, dict[str, Any]]:
        """
        调用本地 Qwen3 校验说话人并选择来电者 / Call local Qwen3 to verify speakers and select the caller.

        返回修正后的片段、selected speaker 和结构化报告；报告会写入 segmentation_report 便于复查。
        Returns corrected segments, the selected speaker, and a structured report
        saved into segmentation_report for auditing.
        """
        speakers = sorted({segment.speaker for segment in segments if segment.speaker})
        if len(speakers) <= 1:
            selected = speakers[0] if speakers else None
            return segments, selected, {
                "backend": "single_speaker",
                "selected_speaker": selected or "",
                "speaker_corrections": [],
                "reason": "Only one diarized speaker is available.",
                "available": True,
            }
        if not self.available:
            return segments, None, {
                "backend": "unavailable",
                "selected_speaker": "",
                "speaker_corrections": [],
                "reason": self.error or "Qwen caller selector is unavailable.",
                "available": False,
            }

        speaker_summary = self._speaker_summary(segments, texts)
        segment_sequence = self._segment_sequence(segments, texts)
        prompt_lines = [
            "你是热线通话分析助手。请在匿名说话人中判断谁是来电者/求助者。",
            "不要选择咨询员、接线员或干预者。",
            "如果某个片段明显被分错给了另一位已存在说话人，可以修正，但不要创建新说话人。",
            f"允许的说话人ID: {', '.join(speakers)}",
            "请只输出一个 JSON 对象，不要解释，不要重复输入。",
            "输出格式示例:",
            '{"caller_speaker": "SPEAKER_00", "speaker_corrections": [{"index": 3, "from_speaker": "SPEAKER_01", "to_speaker": "SPEAKER_00", "reason": "语义更像同一说话人"}], "confidence": 0.82, "reason": "简短说明"}',
            "",
            "说话人摘要:",
        ]
        for item in speaker_summary:
            prompt_lines.append(
                f"- {item['speaker']}: total_duration_seconds={item['total_duration_seconds']:.1f}, num_turns={item['num_turns']}, transcript_excerpt={item['transcript_excerpt']}"
            )
        prompt_lines.append("")
        prompt_lines.append("按时间均匀抽样的代表片段:")
        for row in segment_sequence:
            prompt_lines.append(
                f"[{row['index']}] {row['speaker']} {row['start_seconds']:.3f}-{row['end_seconds']:.3f}: {row['text']}"
            )
        prompt = "\n".join(prompt_lines)
        content = ""
        try:
            if hasattr(self.tokenizer, "apply_chat_template"):
                messages = [
                    {"role": "system", "content": "Return JSON only."},
                    {"role": "user", "content": prompt},
                ]
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                model_inputs = self.tokenizer([prompt_text], return_tensors="pt")
            else:
                model_inputs = self.tokenizer([prompt], return_tensors="pt")
            model_inputs = {k: v.to(self.model.device) for k, v in model_inputs.items()}
            with torch.no_grad():
                output_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=384,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=getattr(self.tokenizer, "eos_token_id", None),
                )
            input_length = int(model_inputs["input_ids"].shape[-1])
            new_tokens = output_ids[0][input_length:]
            content = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            parsed = self._extract_json_object(str(content))
            selected = str(parsed.get("caller_speaker", "")).strip()
            if selected not in speakers:
                raise ValueError(f"Qwen selected {selected!r}, not in allowed speakers {speakers}.")
            corrections_raw = parsed.get("speaker_corrections", [])
            corrections: list[dict[str, Any]] = []
            corrected_segments = [
                AudioSegment(audio=s.audio, start=s.start, end=s.end, speaker=s.speaker)
                for s in segments
            ]
            if isinstance(corrections_raw, list):
                for item in corrections_raw:
                    if not isinstance(item, dict):
                        continue
                    try:
                        index = int(item.get("index"))
                    except (TypeError, ValueError):
                        continue
                    if index < 0 or index >= len(corrected_segments):
                        continue
                    to_speaker = str(item.get("to_speaker", "")).strip()
                    from_speaker = str(item.get("from_speaker", corrected_segments[index].speaker)).strip()
                    if to_speaker not in speakers:
                        continue
                    if from_speaker and from_speaker != corrected_segments[index].speaker:
                        continue
                    if to_speaker == corrected_segments[index].speaker:
                        continue
                    corrections.append(
                        {
                            "index": index,
                            "from_speaker": corrected_segments[index].speaker,
                            "to_speaker": to_speaker,
                            "reason": str(item.get("reason", "")),
                        }
                    )
                    corrected_segments[index].speaker = to_speaker
            return corrected_segments, selected, {
                "backend": self.backend,
                "model_dir": str(self.model_dir),
                "selected_speaker": selected,
                "speaker_corrections": corrections,
                "confidence": parsed.get("confidence"),
                "reason": parsed.get("reason", ""),
                "available": True,
                "speaker_summary": speaker_summary,
                "segment_sequence_preview": segment_sequence[:20],
            }
        except (RuntimeError, KeyError, ValueError, json.JSONDecodeError) as exc:
            self.error = f"Qwen caller selection failed: {exc}"
            return segments, None, {
                "backend": self.backend,
                "model_dir": str(self.model_dir),
                "selected_speaker": "",
                "speaker_corrections": [],
                "reason": self.error,
                "available": False,
                "speaker_summary": speaker_summary,
                "raw_response_preview": str(content)[:1200],
            }

    def select(
        self,
        segments: list[AudioSegment],
        texts: list[str],
        audio_path: str | Path | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """
        兼容旧调用的来电者选择接口 / Backward-compatible caller selection wrapper.

        中文：新流程应使用 review_and_select，以便同时获得说话人修正结果。
        English: New code should use review_and_select to also receive speaker corrections.
        """
        _segments, selected, report = self.review_and_select(segments, texts, audio_path=audio_path)
        return selected, report


class WavLMFeatureExtractor:
    """
    WavLM 通用语音特征抽取器 / General speech feature extractor based on WavLM.

    当 transformers 或本地模型不可用时，自动退回到 acoustic_statistics。
    It falls back to acoustic_statistics when transformers or the local model are
    unavailable.
    """

    def __init__(
        self,
        model_dir: str | Path | None,
        device: str | torch.device = "cpu",
        fallback_dim: int = 1024,
        force_fallback: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = torch.device(device) if torch is not None else None
        self.fallback_dim = fallback_dim
        self.available = False
        self.processor: Any = None
        self.model: Any = None
        self.output_dim = fallback_dim
        self.error: str | None = None

        if force_fallback or self.model_dir is None or torch is None:
            self.error = "fallback requested or model_dir is empty"
            if torch is None:
                self.error = "PyTorch is not installed; using fallback features"
            return

        try:
            from transformers import AutoFeatureExtractor, AutoModel  # type: ignore

            self.processor = AutoFeatureExtractor.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model.to(self.device)
            self.model.eval()
            self.output_dim = int(getattr(self.model.config, "hidden_size", fallback_dim))
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def extract_many(self, segments: list[np.ndarray], sample_rate: int) -> np.ndarray:
        """抽取多个语音片段的 WavLM 均值池化特征 / Extract mean-pooled WavLM features."""
        if not self.available:
            return np.stack(
                [fallback_acoustic_embedding(seg, sample_rate, self.fallback_dim, "wavlm_fallback") for seg in segments],
                axis=0,
            )

        features: list[np.ndarray] = []
        with torch.no_grad():  # type: ignore[union-attr]
            for seg in segments:
                inputs = self.processor(seg, sampling_rate=sample_rate, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                hidden = outputs.last_hidden_state
                pooled = hidden.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
                features.append(pooled)
        return np.stack(features, axis=0)


class EmotionFeatureExtractor:
    """
    情感特征抽取器 / Affective feature extractor.

    优先尝试 emotion2vec+；如果不可用，则使用与语音特征同维度的确定性声学情感
    退回特征，并给出 {-1, 0, 1} 的启发式情感标签。

    It tries emotion2vec+ first. If unavailable, it produces deterministic
    acoustic affective features with heuristic {-1, 0, 1} emotion labels.
    """

    def __init__(
        self,
        model_dir: str | Path | None,
        device: str | torch.device = "cpu",
        fallback_dim: int = 1024,
        force_fallback: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = torch.device(device) if torch is not None else None
        self.fallback_dim = fallback_dim
        self.available = False
        self.model: Any = None
        self.error: str | None = None

        if force_fallback or self.model_dir is None or torch is None:
            self.error = "fallback requested or model_dir is empty"
            if torch is None:
                self.error = "PyTorch is not installed; using fallback features"
            return

        try:
            from funasr import AutoModel  # type: ignore

            # disable_update 避免在离线环境自动联网更新 / avoid online updates in offline environments.
            self.model = AutoModel(model=str(self.model_dir), device=str(self.device), disable_update=True)
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def _write_temp_wav(self, segment: np.ndarray, sample_rate: int) -> Path:
        """写临时 WAV 给 FunASR 使用 / Write a temporary WAV for FunASR."""
        return _new_temp_wav(segment, sample_rate)

    def _parse_funasr_result(self, result: Any) -> tuple[np.ndarray | None, int | None]:
        """
        尽量解析 FunASR 输出 / Best-effort parser for FunASR output.

        不同版本的 emotion2vec 输出字段可能略有差异，因此这里只做容错解析；无法
        解析时返回 None 并退回轻量特征。

        emotion2vec output fields may vary across versions. We parse common
        fields and fall back if no usable embedding is found.
        """
        item = result[0] if isinstance(result, list) and result else result
        if not isinstance(item, dict):
            return None, None

        emb: np.ndarray | None = None
        for key in ("feats", "embedding", "embeddings", "sentence_embedding"):
            if key in item:
                arr = np.asarray(item[key], dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    emb = arr
                    break

        label: int | None = None
        labels = item.get("labels")
        scores = item.get("scores")
        if isinstance(labels, list) and isinstance(scores, list) and labels and scores:
            best = str(labels[int(np.argmax(scores))]).lower()
            if any(x in best for x in ("sad", "angry", "fear", "disgust")):
                label = -1
            elif any(x in best for x in ("happy", "surpris")):
                label = 1
            else:
                label = 0
        return emb, label

    def _heuristic_label(self, stats: np.ndarray, call_rms_median: float) -> int:
        """
        退回情感标签 / Fallback emotion label.

        高能量或高过零率片段更可能对应紧张、愤怒或哭泣等负性状态；低能量片段
        标为中性。该规则只用于无 emotion2vec 时的工程联调。

        High-energy or high-zero-crossing segments are treated as more likely
        negative affect; low-energy segments are neutral. This is only a debug
        heuristic when emotion2vec is unavailable.
        """
        rms = float(stats[2]) if stats.size > 2 else 0.0
        zcr = float(stats[6]) if stats.size > 6 else 0.0
        if rms > call_rms_median * 1.20 or zcr > 0.20:
            return -1
        if rms < call_rms_median * 0.65:
            return 0
        return 1

    def extract_many(self, segments: list[np.ndarray], sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        """抽取情感特征和情感标签 / Extract affective features and emotion labels."""
        stats = [acoustic_statistics(seg, sample_rate) for seg in segments]
        rms_values = np.asarray([float(s[2]) if s.size > 2 else 0.0 for s in stats], dtype=np.float32)
        rms_median = float(np.median(rms_values) + 1e-6)

        features: list[np.ndarray] = []
        labels: list[int] = []

        for segment, stat in zip(segments, stats):
            emb: np.ndarray | None = None
            label: int | None = None

            if self.available:
                tmp_path = self._write_temp_wav(segment, sample_rate)
                try:
                    result = self.model.generate(str(tmp_path), granularity="utterance", extract_embedding=True)
                    emb, label = self._parse_funasr_result(result)
                except Exception:
                    emb, label = None, None
                finally:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass

            if emb is None:
                emb = deterministic_project(stat, self.fallback_dim, salt="emotion_fallback")
            elif emb.size != self.fallback_dim:
                emb = deterministic_project(emb, self.fallback_dim, salt="emotion_resize")

            if label is None:
                label = self._heuristic_label(stat, rms_median)

            features.append(emb.astype(np.float32))
            labels.append(int(label))

        return np.stack(features, axis=0), np.asarray(labels, dtype=np.int64)


class TextFeatureExtractor:
    """
    RoBERTa 文本特征抽取器 / RoBERTa text feature extractor.

    文本为空或模型不可用时返回确定性哈希向量；文本为空时返回全零向量，明确表示
    该样本缺少转写文本。

    Empty text or unavailable models use deterministic hash vectors. Empty text
    returns all zeros to explicitly encode missing transcripts.
    """

    def __init__(
        self,
        model_dir: str | Path | None,
        device: str | torch.device = "cpu",
        fallback_dim: int = 1024,
        force_fallback: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.device = torch.device(device) if torch is not None else None
        self.fallback_dim = fallback_dim
        self.available = False
        self.tokenizer: Any = None
        self.model: Any = None
        self.output_dim = fallback_dim
        self.error: str | None = None

        if force_fallback or self.model_dir is None or torch is None:
            self.error = "fallback requested or model_dir is empty"
            if torch is None:
                self.error = "PyTorch is not installed; using fallback features"
            return

        try:
            from transformers import AutoModel, AutoTokenizer  # type: ignore

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model.to(self.device)
            self.model.eval()
            self.output_dim = int(getattr(self.model.config, "hidden_size", fallback_dim))
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def extract_many(self, texts: list[str]) -> np.ndarray:
        """抽取多个文本片段的均值池化 RoBERTa 特征 / Extract mean-pooled RoBERTa features."""
        if not texts:
            return np.zeros((0, self.output_dim), dtype=np.float32)

        if not self.available:
            return np.stack([stable_hash_vector(text, self.fallback_dim, salt="text") for text in texts], axis=0)

        features: list[np.ndarray] = []
        with torch.no_grad():  # type: ignore[union-attr]
            for text in texts:
                if not text.strip():
                    features.append(np.zeros(self.output_dim, dtype=np.float32))
                    continue
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                hidden = outputs.last_hidden_state
                attention_mask = inputs.get("attention_mask", torch.ones(hidden.shape[:2], device=hidden.device))
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                features.append(pooled.squeeze(0).detach().cpu().numpy().astype(np.float32))
        return np.stack(features, axis=0)


class CognitiveDistortionExtractor:
    """
    认知歪曲特征抽取器 / Cognitive-distortion feature extractor.

    正式路径：使用 train_cd_roberta.py 微调后的 CD-RoBERTa 模型。
    退回路径：使用认知歪曲 TSV 构造原型/关键词启发式检测，并把检测信号注入文本
    嵌入前若干维。

    Formal path: a CD-RoBERTa model fine-tuned by train_cd_roberta.py.
    Fallback path: prototype/keyword detection from the cognitive TSV, with the
    signal injected into the first dimensions of the text embedding.
    """

    def __init__(
        self,
        model_dir: str | Path | None,
        base_text_extractor: TextFeatureExtractor,
        cognitive_examples: list[CognitiveExample] | None = None,
        device: str | torch.device = "cpu",
        force_fallback: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve() if model_dir else None
        self.base_text_extractor = base_text_extractor
        self.cognitive_examples = cognitive_examples or []
        self.device = torch.device(device) if torch is not None else None
        self.available = False
        self.tokenizer: Any = None
        self.model: Any = None
        self.output_dim = base_text_extractor.output_dim
        self.num_labels = 12
        self.error: str | None = None
        self.positive_prototype, self.negative_prototype = self._build_hash_prototypes()

        if force_fallback or self.model_dir is None or torch is None:
            self.error = "fallback requested or model_dir is empty"
            if torch is None:
                self.error = "PyTorch is not installed; using fallback features"
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model.to(self.device)
            self.model.eval()
            self.output_dim = int(getattr(self.model.config, "hidden_size", self.output_dim))
            self.num_labels = int(getattr(self.model.config, "num_labels", self.num_labels))
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def _build_hash_prototypes(self) -> tuple[np.ndarray, np.ndarray]:
        """从 TSV 构造正负原型 / Build positive and negative hash prototypes from TSV."""
        dim = self.base_text_extractor.output_dim
        positives: list[np.ndarray] = []
        negatives: list[np.ndarray] = []
        for ex in self.cognitive_examples:
            vec = stable_hash_vector(ex.text, dim, salt="text")
            (positives if ex.has_distortion else negatives).append(vec)
        pos = np.mean(positives, axis=0).astype(np.float32) if positives else np.zeros(dim, dtype=np.float32)
        neg = np.mean(negatives, axis=0).astype(np.float32) if negatives else np.zeros(dim, dtype=np.float32)
        return pos, neg

    def _fallback_label_and_scores(self, text: str) -> tuple[int, np.ndarray]:
        """启发式认知歪曲检测 / Heuristic cognitive-distortion detection."""
        dim = self.base_text_extractor.output_dim
        if not text.strip():
            return 0, np.zeros(12, dtype=np.float32)
        vec = stable_hash_vector(text, dim, salt="text")
        pos_sim = float(vec @ self.positive_prototype / ((np.linalg.norm(self.positive_prototype) + 1e-6)))
        neg_sim = float(vec @ self.negative_prototype / ((np.linalg.norm(self.negative_prototype) + 1e-6)))

        # 常见中文认知歪曲/自杀风险表达线索。正式实验应使用 CD-RoBERTa 预测。
        # Common Chinese cues for distorted cognition / suicide risk. Formal
        # experiments should use CD-RoBERTa predictions instead.
        keywords = (
            "总是",
            "永远",
            "都不",
            "没人",
            "没有人",
            "没用",
            "完了",
            "受不了",
            "都是我的错",
            "活不下去",
            "死",
            "自杀",
            "一无是处",
        )
        keyword_hit = any(k in text for k in keywords)
        label = int(keyword_hit or pos_sim >= neg_sim)

        scores = np.zeros(12, dtype=np.float32)
        if label:
            scores[0] = max(0.0, pos_sim - neg_sim)
            scores[1] = 1.0 if any(k in text for k in ("总是", "永远", "都不")) else 0.0
            scores[5] = 1.0 if any(k in text for k in ("没人", "没有人", "都不要")) else 0.0
            scores[6] = 1.0 if any(k in text for k in ("没用", "一无是处", "都是我的错")) else 0.0
            scores[9] = 1.0 if any(k in text for k in ("死", "自杀", "活不下去")) else 0.0
        return label, scores

    def extract_many(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """抽取认知特征和二值认知歪曲标签 / Extract cognitive features and binary CD labels."""
        if not texts:
            return np.zeros((0, self.output_dim), dtype=np.float32), np.zeros(0, dtype=np.int64)

        labels: list[int] = []

        if self.available:
            features = np.zeros((len(texts), self.output_dim), dtype=np.float32)
            with torch.no_grad():  # type: ignore[union-attr]
                for idx, text in enumerate(texts):
                    if not text.strip():
                        features[idx] = np.zeros(self.output_dim, dtype=np.float32)
                        labels.append(0)
                        continue
                    inputs = self.tokenizer(
                        text,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    outputs = self.model(**inputs, output_hidden_states=True)
                    logits = outputs.logits.squeeze(0).detach().cpu().float()
                    probs = torch.sigmoid(logits).numpy().astype(np.float32)
                    labels.append(int(float(probs.max(initial=0.0)) >= 0.5))
                    hidden = outputs.hidden_states[-1]
                    attention_mask = inputs.get("attention_mask", torch.ones(hidden.shape[:2], device=hidden.device))
                    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                    features[idx] = pooled.squeeze(0).detach().cpu().numpy().astype(np.float32)
        else:
            base_features = self.base_text_extractor.extract_many(texts)
            features = base_features.copy()
            for idx, text in enumerate(texts):
                label, scores = self._fallback_label_and_scores(text)
                labels.append(label)
                limit = min(features.shape[1], scores.shape[0])
                features[idx, :limit] += scores[:limit]

        return features.astype(np.float32), np.asarray(labels, dtype=np.int64)


def split_transcript_to_segments(text: str, num_segments: int) -> list[str]:
    """
    将整段转写文本粗略对齐到语音片段 / Roughly align a transcript to audio segments.

    如果没有句级时间戳，只能做均匀文本切分。后续若你有 ASR 逐句时间戳，可在
    build_real_dataset.py 中提供更精确的 transcript manifest。

    Without sentence timestamps, we can only split text uniformly. If ASR
    sentence-level timestamps are available, build_real_dataset.py can be
    extended to use exact alignment.
    """
    text = (text or "").strip()
    if num_segments <= 0:
        return []
    if not text:
        return [""] * num_segments

    sentences = [s.strip() for s in re.split(r"(?<=[。！？!?；;])\s*", text) if s.strip()]
    if not sentences:
        sentences = [text]

    buckets = ["" for _ in range(num_segments)]
    for idx, sentence in enumerate(sentences):
        bucket = min(num_segments - 1, int(idx * num_segments / max(1, len(sentences))))
        buckets[bucket] = (buckets[bucket] + " " + sentence).strip()
    return buckets


@dataclass
class FeatureBuildConfig:
    """真实数据构建配置 / Configuration for real-data feature building."""

    wavlm_dir: Path | None
    roberta_dir: Path | None
    emotion2vec_dir: Path | None
    asr_model_dir: Path | None = None
    diarization_model_dir: Path | None = None
    cd_roberta_dir: Path | None = None
    caller_speaker: str | None = None
    qwen_caller_model_dir: Path | None = None
    disable_diarization: bool = False
    sample_rate: int = 16000
    segment_seconds: float = 30.0
    hop_seconds: float | None = None
    min_segment_seconds: float = 2.0
    max_segments: int = 256
    speech_fallback_dim: int = 1024
    text_fallback_dim: int = 1024
    force_fallback: bool = False
    strict: bool = True
    device: str = "cpu"


class MultimodalFeatureBuilder:
    """
    论文四路特征构建器 / Builder for the four feature streams used by the paper.

    输出键与 SegmentFeatureDataset 完全一致：
    speech_general, text_general, emotion, cognitive, emotion_labels, cd_labels。

    Output keys exactly match SegmentFeatureDataset:
    speech_general, text_general, emotion, cognitive, emotion_labels, cd_labels.
    """

    def __init__(self, config: FeatureBuildConfig, cognitive_examples: list[CognitiveExample] | None = None) -> None:
        self.config = config
        if torch is not None and config.device == "cuda" and torch.cuda.is_available():
            device: str | Any = "cuda"
        else:
            device = "cpu"
        self.speech_extractor = WavLMFeatureExtractor(
            config.wavlm_dir,
            device=device,
            fallback_dim=config.speech_fallback_dim,
            force_fallback=config.force_fallback,
        )
        self.text_extractor = TextFeatureExtractor(
            config.roberta_dir,
            device=device,
            fallback_dim=config.text_fallback_dim,
            force_fallback=config.force_fallback,
        )
        self.emotion_extractor = EmotionFeatureExtractor(
            config.emotion2vec_dir,
            device=device,
            fallback_dim=self.speech_extractor.output_dim,
            force_fallback=config.force_fallback,
        )
        self.segmenter = SpeakerDiarizationSegmenter(
            config.diarization_model_dir,
            device=device,
            caller_speaker=config.caller_speaker,
            min_segment_seconds=config.min_segment_seconds,
            force_fixed=config.force_fallback or config.disable_diarization,
        )
        self.transcriber = SpeechToTextTranscriber(
            config.asr_model_dir,
            device=device,
            force_empty=config.force_fallback,
        )
        self.caller_selector = QwenCallerSpeakerSelector(
            model_dir=config.qwen_caller_model_dir,
            device=device,
            force_fallback=config.force_fallback or bool(config.caller_speaker) or config.disable_diarization,
        )
        self.cognitive_extractor = CognitiveDistortionExtractor(
            config.cd_roberta_dir,
            base_text_extractor=self.text_extractor,
            cognitive_examples=cognitive_examples,
            device=device,
            force_fallback=config.force_fallback,
        )
        if config.strict and not config.force_fallback:
            self._validate_required_backends()

    def _validate_required_backends(self) -> None:
        """
        校验正式流程所需后端 / Validate required formal-pipeline backends.

        正式项目必须具备：
        - WavLM 通用语音特征
        - SenseVoice ASR
        - RoBERTa 通用文本特征
        - Emotion2Vec 情感特征
        - 训练后的 CD-RoBERTa 认知歪曲特征
        - 若未启用 --disable-diarization，则还必须具备 speaker diarization 说话人分割
        """
        missing: list[str] = []
        checks: list[tuple[str, Any]] = [
            ("WavLM speech extractor", self.speech_extractor),
            ("SenseVoice ASR", self.transcriber),
            ("RoBERTa text extractor", self.text_extractor),
            ("Emotion2Vec affective extractor", self.emotion_extractor),
            ("CD-RoBERTa cognitive extractor", self.cognitive_extractor),
        ]
        if not self.config.disable_diarization:
            checks.insert(1, ("speaker diarization", self.segmenter))
        for name, backend in checks:
            if not getattr(backend, "available", False):
                missing.append(f"{name}: {getattr(backend, 'error', None)}")
        if missing:
            raise RuntimeError(
                "Formal ACD-SSRNet pipeline is missing required backend(s):\n"
                + "\n".join(f"- {item}" for item in missing)
                + "\nInstall the missing local backends before building the real dataset."
            )
        if not self.config.caller_speaker and not self.config.disable_diarization and not self.caller_selector.available:
            raise RuntimeError(
                "Formal ACD-SSRNet pipeline requires local Qwen3 caller speaker selection when --caller-speaker is not set.\n"
                "Set --qwen-caller-model-dir to pretrained_model/Qwen3-0___6B or provide --caller-speaker manually."
            )

    def backend_report(self) -> dict[str, Any]:
        """返回各后端状态 / Return backend availability status."""
        return {
            "speech": {"available": self.speech_extractor.available, "error": self.speech_extractor.error},
            "diarization": {
                "available": self.segmenter.available,
                "backend": self.segmenter.backend,
                "error": self.segmenter.error,
            },
            "asr": {
                "available": self.transcriber.available,
                "backend": self.transcriber.backend,
                "error": self.transcriber.error,
            },
            "caller_selector": {
                "available": self.caller_selector.available,
                "backend": self.caller_selector.backend,
                "model_dir": str(self.caller_selector.model_dir) if self.caller_selector.model_dir else "",
                "error": self.caller_selector.error,
            },
            "text": {"available": self.text_extractor.available, "error": self.text_extractor.error},
            "emotion": {"available": self.emotion_extractor.available, "error": self.emotion_extractor.error},
            "cognitive": {"available": self.cognitive_extractor.available, "error": self.cognitive_extractor.error},
        }

    def build_from_audio(self, audio_path: str | Path, transcript: str = "") -> dict[str, Any]:
        """
        从单条热线语音构建 ACD-SSRNet 输入 / Build model inputs from one call recording.

        transcript 可以是整通电话的转写文本；若为空，文本和认知特征会使用全零/退回
        特征，表示当前样本缺少文本视图。

        transcript may be the full-call transcript. If empty, text and cognitive
        streams use zero/fallback features to explicitly encode missing text view.
        """
        cfg = self.config
        audio, sample_rate = load_audio_mono(audio_path, target_sr=cfg.sample_rate)
        audio_segments, segmentation_report = self.segmenter.segment(
            audio_path,
            audio,
            sample_rate,
            segment_seconds=cfg.segment_seconds,
            hop_seconds=cfg.hop_seconds,
            max_segments=cfg.max_segments,
        )
        segments = [item.audio for item in audio_segments]
        if transcript.strip():
            texts = split_transcript_to_segments(transcript, len(segments))
            asr_source = "metadata"
        else:
            texts = self.transcriber.transcribe_many(segments, sample_rate)
            asr_source = self.transcriber.backend
        raw_segments = [
            AudioSegment(audio=item.audio, start=item.start, end=item.end, speaker=item.speaker)
            for item in audio_segments
        ]
        corrected_audio_segments = [
            AudioSegment(audio=item.audio, start=item.start, end=item.end, speaker=item.speaker)
            for item in raw_segments
        ]
        raw_texts = list(texts)
        original_speakers = [item.speaker for item in audio_segments]

        # 中文：如果未人工指定 caller_speaker，则在 ASR 后由本地 Qwen3 先校验/修正片段级说话人，
        # 再根据说话角色选择来电者。
        # English: If caller_speaker is not manually provided, local Qwen3 first
        # verifies/corrects segment-level speakers after ASR, then selects the caller.
        caller_selection_report: dict[str, Any] = {
            "backend": "manual" if cfg.caller_speaker else "not_required",
            "selected_speaker": cfg.caller_speaker or segmentation_report.get("selected_speaker", ""),
            "speaker_corrections": [],
        }
        selected_speaker_for_audit = str(caller_selection_report.get("selected_speaker", "") or "")
        if self.segmenter.available and not cfg.caller_speaker:
            corrected_audio_segments, selected_speaker, caller_selection_report = self.caller_selector.review_and_select(
                audio_segments,
                texts,
                audio_path=audio_path,
            )
            audio_segments = corrected_audio_segments
            selected_speaker_for_audit = str(selected_speaker or caller_selection_report.get("selected_speaker", "") or "")
            if selected_speaker:
                filtered = [
                    (segment, text)
                    for segment, text in zip(audio_segments, texts)
                    if segment.speaker == selected_speaker
                ]
                if not filtered:
                    raise ValueError(f"Qwen selected {selected_speaker}, but no diarized segments matched it.")
                audio_segments = [item[0] for item in filtered[: cfg.max_segments]]
                texts = [item[1] for item in filtered[: cfg.max_segments]]
                segments = [item.audio for item in audio_segments]
                segmentation_report["selected_speaker"] = selected_speaker
                segmentation_report["speaker_selection_source"] = "qwen3"
                segmentation_report["speaker_corrections"] = caller_selection_report.get("speaker_corrections", [])
            elif cfg.strict and not cfg.force_fallback:
                raise RuntimeError(
                    "Qwen3 failed to determine the caller speaker in formal mode: "
                    + str(caller_selection_report.get("reason", ""))
                )
        segmentation_report["caller_selection"] = caller_selection_report
        final_segment_ids = {(round(float(item.start), 6), round(float(item.end), 6), str(item.speaker or "")) for item in audio_segments}
        corrected_audit_segments = [
            audio_segment_audit_row(
                index=i,
                segment=segment,
                text=raw_texts[i] if i < len(raw_texts) else "",
                original_speaker=original_speakers[i] if i < len(original_speakers) else segment.speaker,
                selected_speaker=selected_speaker_for_audit,
                kept_for_model=(round(float(segment.start), 6), round(float(segment.end), 6), str(segment.speaker or "")) in final_segment_ids,
            )
            for i, segment in enumerate(corrected_audio_segments)
        ]
        raw_audit_segments = [
            audio_segment_audit_row(
                index=i,
                segment=segment,
                text=raw_texts[i] if i < len(raw_texts) else "",
                original_speaker=segment.speaker,
                selected_speaker=selected_speaker_for_audit,
                kept_for_model=False,
            )
            for i, segment in enumerate(raw_segments)
        ]
        corrected_lookup = {
            (
                round(float(row["start_seconds"]), 6),
                round(float(row["end_seconds"]), 6),
                str(row["corrected_speaker"]),
            ): row
            for row in corrected_audit_segments
        }
        model_audit_segments: list[dict[str, Any]] = []
        for i, segment in enumerate(audio_segments):
            source_row = corrected_lookup.get(
                (
                    round(float(segment.start), 6),
                    round(float(segment.end), 6),
                    str(segment.speaker or ""),
                ),
                {},
            )
            row = audio_segment_audit_row(
                index=i,
                segment=segment,
                text=texts[i] if i < len(texts) else "",
                original_speaker=str(source_row.get("original_speaker", segment.speaker)),
                selected_speaker=selected_speaker_for_audit,
                kept_for_model=True,
            )
            row["source_index"] = source_row.get("index", i)
            row["model_index"] = i
            model_audit_segments.append(row)
        segmentation_report["audit_saved_fields"] = [
            "start_seconds",
            "end_seconds",
            "duration_seconds",
            "text",
            "original_speaker",
            "corrected_speaker",
            "speaker_changed_by_llm",
            "selected_caller_speaker",
            "kept_for_model",
        ]

        speech_general = self.speech_extractor.extract_many(segments, sample_rate)
        emotion, emotion_labels = self.emotion_extractor.extract_many(segments, sample_rate)
        text_general = self.text_extractor.extract_many(texts)
        cognitive, cd_labels = self.cognitive_extractor.extract_many(texts)

        # 维度保护：模型要求 emotion 与 speech_general 同维，cognitive 与 text_general 同维。
        # Dimension guard: the downstream model expects emotion to match speech
        # dim and cognitive to match text dim.
        if emotion.shape[1] != speech_general.shape[1]:
            emotion = np.stack(
                [deterministic_project(row, speech_general.shape[1], salt="emotion_to_speech_dim") for row in emotion],
                axis=0,
            )
        if cognitive.shape[1] != text_general.shape[1]:
            cognitive = np.stack(
                [deterministic_project(row, text_general.shape[1], salt="cognitive_to_text_dim") for row in cognitive],
                axis=0,
            )

        return {
            "speech_general": speech_general.astype(np.float32),
            "text_general": text_general.astype(np.float32),
            "emotion": emotion.astype(np.float32),
            "cognitive": cognitive.astype(np.float32),
            "emotion_labels": emotion_labels.astype(np.int64),
            "cd_labels": cd_labels.astype(np.int64),
            "transcripts": np.asarray(texts, dtype=object),
            "asr_source": asr_source,
            "segment_starts": np.asarray([item.start for item in audio_segments], dtype=np.float32),
            "segment_ends": np.asarray([item.end for item in audio_segments], dtype=np.float32),
            "segment_speakers": np.asarray([item.speaker for item in audio_segments], dtype=object),
            "segmentation_report": segmentation_report,
            "raw_segments": raw_audit_segments,
            "corrected_segments": corrected_audit_segments,
            "model_segments": model_audit_segments,
        }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL / Read JSONL records."""
    records: list[dict[str, Any]] = []
    content = read_text_with_auto_encoding(path)
    for line in content.splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def read_table_records(path: str | Path) -> list[dict[str, str]]:
    """
    读取 CSV/TSV 元数据表 / Read a CSV/TSV metadata table.

    支持字段：id/sample_id、audio_path/wav_path/path、text/transcript、label、subject_id。
    Supported fields: id/sample_id, audio_path/wav_path/path, text/transcript,
    label, subject_id.
    """
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [{k: str(v) for k, v in record.items()} for record in read_jsonl(path)]

    content = read_text_with_auto_encoding(path)
    sample = content[:2048]
    delimiter = "\t" if sample.count("\t") >= sample.count(",") else ","
    reader = csv.DictReader(content.splitlines(), delimiter=delimiter)
    return [{k: (v or "") for k, v in row.items()} for row in reader]


def collect_audio_files(audio_dir: str | Path) -> list[Path]:
    """递归收集音频文件 / Recursively collect audio files."""
    audio_dir = Path(audio_dir)
    suffixes = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    return sorted(p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def make_relative(path: str | Path, base_dir: str | Path) -> str:
    """生成相对路径，失败则返回绝对路径 / Make a relative path when possible."""
    path = Path(path).resolve()
    base_dir = Path(base_dir).resolve()
    try:
        return str(path.relative_to(base_dir)).replace("\\", "/")
    except ValueError:
        return str(path)
