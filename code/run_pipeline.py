from __future__ import annotations

"""
两阶段真实语音端到端流程 / Two-stage end-to-end real-speech pipeline.

中文：
该脚本把正式流程串起来执行：
- 第一阶段：训练或复用 CD-RoBERTa 认知歪曲模型；
- 第二阶段：构建真实特征数据集，并训练 ACD-SSRNet 主模型。

English:
This script chains together the formal workflow:
- Stage 1: train or reuse the CD-RoBERTa cognitive-distortion model;
- Stage 2: build the real feature dataset and train the ACD-SSRNet main model.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from acd_ssrnet.utils import load_yaml, require_existing_path

DATA_LAYOUT_HINT = "See ../data/README.md for the expected public-repository data layout."
PRETRAINED_MODEL_HINT = "See ../pretrained_model/README.md for the expected local pretrained-model layout."
STAGE1_HINT = "Train Stage 1 first or see ACD_SSRNet_Code/cd_roberta/README.md for the expected output layout."
CONFIG_HINT = "See ACD_SSRNet_Code/configs/ for the public YAML files."


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the formal Stage 1 + Stage 2 ACD-SSRNet pipeline / "
            "执行 ACD-SSRNet 正式第一阶段与第二阶段全流程"
        )
    )
    parser.add_argument("--audio-dir", type=str, default="../data/huilongguan_zisha", help="Real call audio directory / 真实长语音目录。")
    parser.add_argument("--metadata", type=str, default="../data/merged_cleaned_data.csv", help="Call-level metadata file / 长语音级元数据文件。")
    parser.add_argument("--pretrained-root", type=str, default="../pretrained_model", help="Pretrained model root / 预训练模型根目录。")
    parser.add_argument("--asr-model-dir", type=str, default="../pretrained_model/SenseVoiceSmall", help="SenseVoice model directory / SenseVoice 模型目录。")
    parser.add_argument("--qwen-caller-model-dir", type=str, default="../pretrained_model/Qwen3-0___6B", help="Qwen caller-speaker model directory / Qwen 来电者判定模型目录。")
    parser.add_argument(
        "--diarization-model-dir",
        type=str,
        default="../pretrained_model/speaker-diarization-community-1",
        help="Speaker diarization model directory / 说话人分割模型目录。",
    )
    parser.add_argument("--caller-speaker", type=str, default=None, help="Optional manual caller speaker id / 可选的人工来电者说话人编号。")
    parser.add_argument("--disable-diarization", action="store_true", help="Use fixed-window segmentation / 使用固定窗口切分代替 diarization。")
    parser.add_argument("--stage1-config", type=str, default="configs/stage1_full.yaml", help="Stage 1 YAML config path / 第一阶段 YAML 配置路径。")
    parser.add_argument("--cd-output-dir", type=str, default="cd_roberta", help="Stage 1 output directory / 第一阶段输出目录。")
    parser.add_argument("--dataset-dir", type=str, default="real_dataset", help="Stage 2 built feature dataset directory / 第二阶段特征数据集目录。")
    parser.add_argument("--train-config", type=str, default="configs/real_full.yaml", help="Stage 2 training config path / 第二阶段训练配置路径。")
    parser.add_argument("--output-dir", type=str, default="real_outputs", help="Stage 2 training output directory / 第二阶段训练输出目录。")
    parser.add_argument("--device", type=str, default="cuda", help="Runtime device: cuda or cpu / 运行设备：cuda 或 cpu。")
    parser.add_argument("--skip-cd-train", action="store_true", help="Reuse an existing Stage 1 CD-RoBERTa directory / 复用已有第一阶段 CD-RoBERTa 目录。")
    parser.add_argument("--skip-train", action="store_true", help="Only build the Stage 2 feature dataset / 只构建第二阶段特征数据集。")
    return parser.parse_args()


def resolve_from_script(path: str | Path) -> Path:
    """解析脚本相对路径 / Resolve a path relative to this script."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def resolve_under(base_dir: Path, path: str | Path) -> Path:
    """解析输出目录下的相对路径 / Resolve a possibly relative path under a base directory."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def require_exists(path: str | Path, label: str, hint: str | None = None) -> Path:
    """校验路径存在 / Validate that a path exists."""
    return require_existing_path(resolve_from_script(path), label, hint)


def resolve_stage1_model_dir(stage1_config: Path | None, output_dir: Path) -> Path:
    """解析第一阶段真实模型目录 / Resolve the effective Stage 1 model directory."""
    if stage1_config is None or not stage1_config.exists():
        return output_dir
    cfg = load_yaml(stage1_config)
    model_dir = cfg.get("saving", {}).get("model_dir", ".")
    return resolve_under(output_dir, model_dir)


def run(cmd: list[str], cwd: Path) -> None:
    """执行命令 / Run one command."""
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    """主入口 / Main entrypoint."""
    args = parse_args()
    root = Path(__file__).resolve().parent
    py = sys.executable

    require_exists(args.audio_dir, "audio directory", DATA_LAYOUT_HINT)
    require_exists(args.metadata, "metadata file", DATA_LAYOUT_HINT)
    require_exists(args.pretrained_root, "pretrained model root", PRETRAINED_MODEL_HINT)
    require_exists(args.asr_model_dir, "ASR model directory", PRETRAINED_MODEL_HINT)
    if not args.disable_diarization:
        require_exists(args.diarization_model_dir, "diarization model directory", PRETRAINED_MODEL_HINT)
    if not args.caller_speaker:
        require_exists(args.qwen_caller_model_dir, "Qwen caller model directory", PRETRAINED_MODEL_HINT)
    if not args.skip_train:
        require_exists(args.train_config, "training config", CONFIG_HINT)

    stage1_config_path: Path | None = None
    if not args.skip_cd_train:
        stage1_config_path = require_exists(args.stage1_config, "stage1 config", CONFIG_HINT)
    else:
        possible_stage1_config = resolve_from_script(args.stage1_config)
        if possible_stage1_config.exists():
            stage1_config_path = possible_stage1_config

    cd_run_dir = resolve_from_script(args.cd_output_dir)
    cd_model_dir = resolve_stage1_model_dir(stage1_config_path, cd_run_dir)

    if args.skip_cd_train and not cd_model_dir.exists():
        raise FileNotFoundError(
            f"Stage 1 CD-RoBERTa directory does not exist: {cd_model_dir}. "
            f"Train it first or remove --skip-cd-train. {STAGE1_HINT}"
        )

    if not args.skip_cd_train:
        print("[Stage 1] Training CD-RoBERTa cognitive-distortion model.")
        run([py, "train_cd_roberta.py", "--config", args.stage1_config, "--output-dir", args.cd_output_dir, "--device", args.device], cwd=root)

    if not cd_model_dir.exists():
        raise FileNotFoundError(
            f"Stage 1 CD-RoBERTa directory does not exist after training: {cd_model_dir}. "
            f"Stage 2 requires a valid Stage 1 CD-RoBERTa checkpoint. {STAGE1_HINT}"
        )

    print(f"[Stage 1] Using model directory: {cd_model_dir}")
    print("[Stage 2] Building the real feature dataset.")
    build_cmd = [
        py,
        "build_real_dataset.py",
        "--audio-dir",
        args.audio_dir,
        "--metadata",
        args.metadata,
        "--pretrained-root",
        args.pretrained_root,
        "--asr-model-dir",
        args.asr_model_dir,
        "--out-dir",
        args.dataset_dir,
        "--device",
        args.device,
        "--cd-roberta-dir",
        str(cd_model_dir),
    ]
    if args.disable_diarization:
        build_cmd.append("--disable-diarization")
    else:
        build_cmd.extend(["--diarization-model-dir", args.diarization_model_dir])
    if args.caller_speaker:
        build_cmd.extend(["--caller-speaker", args.caller_speaker])
    else:
        build_cmd.extend(["--qwen-caller-model-dir", args.qwen_caller_model_dir])
    run(build_cmd, cwd=root)

    if args.skip_train:
        return

    print("[Stage 2] Training the ACD-SSRNet main model.")
    run(
        [
            py,
            "train.py",
            "--config",
            args.train_config,
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
        ],
        cwd=root,
    )


if __name__ == "__main__":
    main()
