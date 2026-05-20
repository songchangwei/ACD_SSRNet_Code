from __future__ import annotations

"""
第一阶段认知歪曲模型训练入口 / Stage 1 cognitive-distortion model training entrypoint.

中文：
在当前两阶段项目结构中，第一阶段负责训练认知歪曲模型 CD-RoBERTa。
该模型读取 `data/renzhiwaiqu` 下的 TSV 数据，基于本地
`pretrained_model/roberta-large` 微调一个 12 类多标签认知歪曲分类器，
并把结果保存到第一阶段输出目录，供第二阶段真实语音特征构建和主模型训练使用。

English:
In the current two-stage project structure, Stage 1 trains the
cognitive-distortion model CD-RoBERTa. It reads the TSV files under
`data/renzhiwaiqu`, fine-tunes a 12-label multi-label classifier from the local
`pretrained_model/roberta-large`, and saves the outputs under the Stage 1 run
folder for use by Stage 2 real-speech feature building and downstream model
training.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from acd_ssrnet.feature_extraction import CognitiveExample, load_cognitive_tsv
from acd_ssrnet.utils import dump_json, ensure_dir, load_yaml, require_existing_path, set_seed


SUPPORTED_SCHEDULERS = {
    "none",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
    "constant",
    "constant_with_warmup",
}

DATA_LAYOUT_HINT = "See ../data/README.md for the expected public-repository data layout."
PRETRAINED_MODEL_HINT = "See ../pretrained_model/README.md for the expected local pretrained-model layout."
CONFIG_HINT = "See ACD_SSRNet_Code/configs/ for the public Stage 1 YAML files."


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Train the Stage 1 CD-RoBERTa cognitive-distortion model / "
            "训练第一阶段 CD-RoBERTa 认知歪曲模型"
        )
    )
    parser.add_argument("--config", type=str, default="configs/stage1_full.yaml", help="Stage 1 YAML config / 第一阶段 YAML 配置文件。")
    parser.add_argument("--train-tsv", type=str, default=None, help="Stage 1 training TSV / 第一阶段训练 TSV。")
    parser.add_argument("--val-tsv", type=str, default=None, help="Stage 1 validation TSV / 第一阶段验证 TSV。")
    parser.add_argument("--test-tsv", type=str, default=None, help="Stage 1 test TSV / 第一阶段测试 TSV。")
    parser.add_argument("--base-model", type=str, default=None, help="Base RoBERTa directory / 基础 RoBERTa 模型目录。")
    parser.add_argument("--output-dir", type=str, default=None, help="Stage 1 output directory / 第一阶段输出目录。")
    parser.add_argument("--model-dir", type=str, default=None, help="Stage 1 model save directory under output-dir / 第一阶段模型保存目录，相对 output-dir。")
    parser.add_argument("--log-dir", type=str, default=None, help="Stage 1 log directory under output-dir / 第一阶段日志目录，相对 output-dir。")
    parser.add_argument("--log-file", type=str, default=None, help="Stage 1 log filename / 第一阶段日志文件名。")
    parser.add_argument("--log-level", type=str, default=None, help="Stage 1 log level / 第一阶段日志级别。")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs / 训练轮数。")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size / 训练批大小。")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Evaluation batch size / 评估批大小。")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate / 学习率。")
    parser.add_argument("--weight-decay", type=float, default=None, help="Weight decay / 权重衰减。")
    parser.add_argument("--grad-clip-norm", type=float, default=None, help="Gradient clipping norm / 梯度裁剪阈值。")
    parser.add_argument("--max-length", type=int, default=None, help="Maximum token length / 最大 token 长度。")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count / DataLoader 工作线程数。")
    parser.add_argument("--threshold", type=float, default=None, help="Decision threshold for multilabel metrics / 多标签评估阈值。")
    parser.add_argument("--monitor", type=str, default=None, help="Monitor key, e.g. val.micro_f1 / 监控指标，例如 val.micro_f1。")
    parser.add_argument("--seed", type=int, default=None, help="Random seed / 随机种子。")
    parser.add_argument("--device", type=str, default=None, help="Runtime device: cuda or cpu / 运行设备：cuda 或 cpu。")
    return parser.parse_args()


def resolve_from_script(path: str | Path) -> Path:
    """解析脚本相对路径 / Resolve path relative to this script."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def resolve_input_path(path: str | Path | None) -> Path | None:
    """解析可选路径 / Resolve an optional path."""
    if path is None:
        return None
    return resolve_from_script(path)


def resolve_output_path(base_dir: Path, path: str | Path) -> Path:
    """解析输出路径 / Resolve an output path under the run directory."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def get_cfg_value(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """从嵌套配置中读取值 / Read a value from a nested config."""
    current: Any = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def choose(cli_value: Any, cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """命令行优先，其次配置文件 / CLI takes precedence over config."""
    if cli_value is not None:
        return cli_value
    return get_cfg_value(cfg, *keys, default=default)


def as_bool(value: Any, default: bool = False) -> bool:
    """将配置值转为布尔值 / Convert a config value to bool."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


class CognitiveDataset(Dataset):
    """认知歪曲多标签数据集 / Multi-label cognitive-distortion dataset."""

    def __init__(self, examples: list[CognitiveExample], tokenizer: Any, max_length: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ex = self.examples[idx]
        tokens = self.tokenizer(
            ex.text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        return {"tokens": tokens, "labels": ex.labels.astype(np.float32), "text": ex.text}


def make_collate(tokenizer: Any):
    """构造动态 padding collate 函数 / Build a dynamic-padding collate function."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = tokenizer.pad([item["tokens"] for item in batch], padding=True, return_tensors="pt")
        labels = torch.tensor(np.stack([item["labels"] for item in batch], axis=0), dtype=torch.float32)
        encoded["labels"] = labels
        return encoded

    return collate


def create_logger(log_path: Path, level_name: str) -> logging.Logger:
    """创建同时输出到控制台和文件的日志器 / Create a logger for console and file."""
    logger = logging.getLogger("stage1_cd_roberta")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.setLevel(getattr(logging, level_name.upper(), logging.INFO))
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def resolve_device(name: str, logger: logging.Logger | None = None) -> torch.device:
    """解析运行设备 / Resolve runtime device."""
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda" and logger is not None:
        logger.warning("CUDA requested but not available. Falling back to CPU.")
    return torch.device("cpu")


def micro_precision_recall_f1(labels: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    """计算 micro precision/recall/F1 / Compute micro precision/recall/F1."""
    tp = float(((labels == 1) & (preds == 1)).sum())
    fp = float(((labels == 0) & (preds == 1)).sum())
    fn = float(((labels == 1) & (preds == 0)).sum())
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
    return precision, recall, f1


@torch.no_grad()
def evaluate(model: Any, loader: DataLoader, device: torch.device, threshold: float) -> dict[str, float]:
    """验证多标签分类器 / Evaluate the multi-label classifier."""
    model.eval()
    losses: list[float] = []
    probs_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for batch in tqdm(loader, desc="stage1-cd-eval", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
        probs_all.append(torch.sigmoid(out.logits).detach().cpu().numpy())
        labels_all.append(batch["labels"].detach().cpu().numpy())

    probs = np.concatenate(probs_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    preds = (probs >= threshold).astype(np.float32)
    exact = float((preds == labels).all(axis=1).mean())
    precision, recall, micro_f1 = micro_precision_recall_f1(labels, preds)
    return {
        "loss": float(np.mean(losses)),
        "exact_match": exact,
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(micro_f1),
        "threshold": float(threshold),
    }


def monitor_value(record: dict[str, Any], monitor: str) -> float:
    """根据监控键读取指标 / Read the monitored metric from one epoch record."""
    if "." in monitor:
        split, metric = monitor.split(".", 1)
    elif "_" in monitor:
        split, metric = monitor.split("_", 1)
    else:
        raise ValueError(f"Unsupported monitor format: {monitor}")
    if split not in {"val", "test"}:
        raise ValueError(f"Unsupported monitor split: {split}")
    value = record.get(split, {}).get(metric)
    if value is None:
        raise KeyError(f"Monitor {monitor!r} not found in record.")
    return float(value)


def monitor_mode(monitor: str) -> str:
    """根据监控指标决定最大化还是最小化 / Decide whether to maximize or minimize the monitor."""
    if monitor.endswith("loss") or monitor.endswith(".loss"):
        return "min"
    return "max"


def build_loader(
    examples: list[CognitiveExample],
    tokenizer: Any,
    batch_size: int,
    max_length: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    persistent_workers: bool,
    prefetch_factor: int | None,
) -> DataLoader:
    """构建 DataLoader / Build a DataLoader."""
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "collate_fn": make_collate(tokenizer),
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(CognitiveDataset(examples, tokenizer, max_length), **loader_kwargs)


def save_model_bundle(model: Any, tokenizer: Any, save_dir: Path, save_tokenizer: bool) -> None:
    """保存模型及可选 tokenizer / Save model and optionally tokenizer."""
    ensure_dir(save_dir)
    model.save_pretrained(str(save_dir))
    if save_tokenizer:
        tokenizer.save_pretrained(str(save_dir))


def main() -> None:
    """主入口 / Main entrypoint."""
    args = parse_args()
    config_path = resolve_input_path(args.config)
    if config_path is None:
        raise FileNotFoundError("Stage 1 config path could not be resolved.")
    config_path = require_existing_path(config_path, "stage1 config", CONFIG_HINT)
    cfg = load_yaml(config_path)

    seed = int(choose(args.seed, cfg, "seed", default=42))
    output_dir = ensure_dir(resolve_input_path(choose(args.output_dir, cfg, "training", "output_dir", default="cd_roberta")))
    model_dir = ensure_dir(resolve_output_path(output_dir, choose(args.model_dir, cfg, "saving", "model_dir", default=".")))
    log_dir = ensure_dir(resolve_output_path(output_dir, choose(args.log_dir, cfg, "saving", "log_dir", default="logs")))
    log_file = str(choose(args.log_file, cfg, "saving", "log_file", default="stage1_train.log"))
    log_level = str(choose(args.log_level, cfg, "saving", "log_level", default="INFO"))
    log_path = log_dir / log_file
    logger = create_logger(log_path, log_level)

    device_name = str(choose(args.device, cfg, "device", default="cuda"))
    train_tsv = resolve_input_path(choose(args.train_tsv, cfg, "data", "train_tsv", default="../data/renzhiwaiqu/cognitive_distortion_train.tsv"))
    val_tsv = resolve_input_path(choose(args.val_tsv, cfg, "data", "val_tsv", default="../data/renzhiwaiqu/cognitive_distortion_val.tsv"))
    raw_test_tsv = choose(args.test_tsv, cfg, "data", "test_tsv", default=None)
    test_tsv = resolve_input_path(raw_test_tsv) if raw_test_tsv else val_tsv
    train_shuffle = as_bool(get_cfg_value(cfg, "data", "train_shuffle", default=True), default=True)
    eval_shuffle = as_bool(get_cfg_value(cfg, "data", "eval_shuffle", default=False), default=False)

    base_model = resolve_input_path(choose(args.base_model, cfg, "model", "base_model", default="../pretrained_model/roberta-large"))
    max_length = int(choose(args.max_length, cfg, "model", "max_length", default=256))
    local_files_only = as_bool(get_cfg_value(cfg, "model", "local_files_only", default=True), default=True)
    gradient_checkpointing = as_bool(get_cfg_value(cfg, "model", "gradient_checkpointing", default=False), default=False)

    epochs = int(choose(args.epochs, cfg, "training", "epochs", default=3))
    batch_size = int(choose(args.batch_size, cfg, "training", "batch_size", default=4))
    eval_batch_size = int(choose(args.eval_batch_size, cfg, "training", "eval_batch_size", default=batch_size))
    lr = float(choose(args.lr, cfg, "training", "lr", default=2.0e-5))
    weight_decay = float(choose(args.weight_decay, cfg, "training", "weight_decay", default=0.01))
    adam_beta1 = float(get_cfg_value(cfg, "training", "adam_beta1", default=0.9))
    adam_beta2 = float(get_cfg_value(cfg, "training", "adam_beta2", default=0.999))
    adam_epsilon = float(get_cfg_value(cfg, "training", "adam_epsilon", default=1.0e-8))
    grad_clip_norm = float(choose(args.grad_clip_norm, cfg, "training", "grad_clip_norm", default=1.0))
    accumulation_steps = max(1, int(get_cfg_value(cfg, "training", "accumulation_steps", default=1)))
    num_workers = int(choose(args.num_workers, cfg, "training", "num_workers", default=0))
    pin_memory = as_bool(get_cfg_value(cfg, "training", "pin_memory", default=torch.cuda.is_available()), default=torch.cuda.is_available())
    persistent_workers = as_bool(get_cfg_value(cfg, "training", "persistent_workers", default=False), default=False)
    prefetch_factor_value = get_cfg_value(cfg, "training", "prefetch_factor", default=2)
    prefetch_factor = int(prefetch_factor_value) if num_workers > 0 and prefetch_factor_value is not None else None
    train_drop_last = as_bool(get_cfg_value(cfg, "training", "train_drop_last", default=False), default=False)
    eval_drop_last = as_bool(get_cfg_value(cfg, "training", "eval_drop_last", default=False), default=False)
    scheduler_type = str(get_cfg_value(cfg, "training", "scheduler_type", default="none")).lower()
    warmup_ratio = float(get_cfg_value(cfg, "training", "warmup_ratio", default=0.0))
    explicit_warmup_steps = get_cfg_value(cfg, "training", "warmup_steps", default=None)
    warmup_steps = int(explicit_warmup_steps) if explicit_warmup_steps is not None else None
    log_every_steps = max(0, int(get_cfg_value(cfg, "training", "log_every_steps", default=0)))
    threshold = float(choose(args.threshold, cfg, "training", "threshold", default=0.5))
    monitor = str(choose(args.monitor, cfg, "training", "monitor", default="val.micro_f1"))
    evaluate_test_every_epoch = as_bool(get_cfg_value(cfg, "training", "evaluate_test_every_epoch", default=True), default=True)

    save_tokenizer = as_bool(get_cfg_value(cfg, "saving", "save_tokenizer", default=True), default=True)
    save_last_model = as_bool(get_cfg_value(cfg, "saving", "save_last_model", default=False), default=False)
    last_model_dir = resolve_output_path(output_dir, get_cfg_value(cfg, "saving", "last_model_dir", default="last_model"))

    if scheduler_type not in SUPPORTED_SCHEDULERS:
        raise ValueError(f"Unsupported scheduler_type: {scheduler_type}. Supported values: {sorted(SUPPORTED_SCHEDULERS)}")

    set_seed(seed)
    device = resolve_device(device_name, logger)

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "train_cd_roberta.py requires transformers. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    train_tsv = require_existing_path(train_tsv, "Stage 1 training TSV", DATA_LAYOUT_HINT)
    val_tsv = require_existing_path(val_tsv, "Stage 1 validation TSV", DATA_LAYOUT_HINT)
    test_tsv = require_existing_path(test_tsv, "Stage 1 test TSV", DATA_LAYOUT_HINT)
    base_model = require_existing_path(base_model, "Stage 1 base model directory", PRETRAINED_MODEL_HINT)

    if test_tsv == val_tsv:
        logger.warning("No dedicated test TSV was configured. Reusing the validation TSV as the test split.")

    train_examples = load_cognitive_tsv(train_tsv)
    val_examples = load_cognitive_tsv(val_tsv)
    test_examples = load_cognitive_tsv(test_tsv)
    if not train_examples:
        raise ValueError(f"No training examples found in {train_tsv}.")
    if not val_examples:
        raise ValueError(f"No validation examples found in {val_tsv}.")
    if not test_examples:
        raise ValueError(f"No test examples found in {test_tsv}.")

    logger.info("Stage 1 run started.")
    logger.info("Config path: %s", config_path)
    logger.info("Output dir: %s", output_dir)
    logger.info("Model dir: %s", model_dir)
    logger.info("Log file: %s", log_path)
    logger.info("Data splits: train=%d val=%d test=%d", len(train_examples), len(val_examples), len(test_examples))

    tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base_model),
        num_labels=12,
        problem_type="multi_label_classification",
        local_files_only=local_files_only,
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing for Stage 1 model.")
    model.to(device)

    train_loader = build_loader(
        train_examples,
        tokenizer,
        batch_size,
        max_length,
        train_shuffle,
        num_workers,
        pin_memory,
        train_drop_last,
        persistent_workers,
        prefetch_factor,
    )
    val_loader = build_loader(
        val_examples,
        tokenizer,
        eval_batch_size,
        max_length,
        eval_shuffle,
        num_workers,
        pin_memory,
        eval_drop_last,
        persistent_workers,
        prefetch_factor,
    )
    test_loader = build_loader(
        test_examples,
        tokenizer,
        eval_batch_size,
        max_length,
        eval_shuffle,
        num_workers,
        pin_memory,
        eval_drop_last,
        persistent_workers,
        prefetch_factor,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(adam_beta1, adam_beta2),
        eps=adam_epsilon,
    )

    num_update_steps_per_epoch = max(1, math.ceil(len(train_loader) / accumulation_steps))
    total_training_steps = max(1, num_update_steps_per_epoch * epochs)
    if warmup_steps is None:
        warmup_steps = int(total_training_steps * warmup_ratio)
    warmup_steps = max(0, min(warmup_steps, total_training_steps))

    scheduler = None
    if scheduler_type != "none":
        scheduler = get_scheduler(
            scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )

    logger.info(
        "Training settings: device=%s epochs=%d batch_size=%d eval_batch_size=%d accumulation_steps=%d lr=%s weight_decay=%s scheduler=%s warmup_steps=%d monitor=%s",
        device,
        epochs,
        batch_size,
        eval_batch_size,
        accumulation_steps,
        lr,
        weight_decay,
        scheduler_type,
        warmup_steps,
        monitor,
    )
    logger.info(
        "Loader settings: train_shuffle=%s eval_shuffle=%s num_workers=%d pin_memory=%s persistent_workers=%s prefetch_factor=%s train_drop_last=%s eval_drop_last=%s",
        train_shuffle,
        eval_shuffle,
        num_workers,
        pin_memory,
        persistent_workers if num_workers > 0 else False,
        prefetch_factor,
        train_drop_last,
        eval_drop_last,
    )

    optimizer.zero_grad(set_to_none=True)
    best_metric: float | None = None
    best_record: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    mode = monitor_mode(monitor)
    global_update_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for step, batch in enumerate(tqdm(train_loader, desc=f"stage1-cd-train-{epoch}", leave=False), start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            raw_loss = float(out.loss.detach().cpu())
            losses.append(raw_loss)
            (out.loss / accumulation_steps).backward()

            should_step = step % accumulation_steps == 0 or step == len(train_loader)
            if should_step:
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_update_step += 1

                if log_every_steps > 0 and (global_update_step % log_every_steps == 0 or step == len(train_loader)):
                    logger.info(
                        "epoch=%03d step=%04d/%04d update=%04d lr=%.8f loss=%.4f",
                        epoch,
                        step,
                        len(train_loader),
                        global_update_step,
                        optimizer.param_groups[0]["lr"],
                        raw_loss,
                    )

        val_metrics = evaluate(model, val_loader, device, threshold)
        test_metrics = evaluate(model, test_loader, device, threshold) if evaluate_test_every_epoch else {}
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "global_update_step": global_update_step,
            "val": val_metrics,
            "test": test_metrics,
        }
        history.append(record)
        logger.info(
            "epoch=%03d train_loss=%.4f lr=%.8f val_micro_f1=%.4f test_micro_f1=%.4f",
            epoch,
            record["train_loss"],
            record["lr"],
            val_metrics.get("micro_f1", 0.0),
            test_metrics.get("micro_f1", 0.0),
        )

        current_metric = monitor_value(record, monitor)
        is_better = best_metric is None or (current_metric < best_metric if mode == "min" else current_metric > best_metric)
        if is_better:
            best_metric = current_metric
            best_record = record
            save_model_bundle(model, tokenizer, model_dir, save_tokenizer)
            logger.info("Saved new best model to %s using monitor %s=%.6f", model_dir, monitor, current_metric)

    history_path = output_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    if save_last_model:
        save_model_bundle(model, tokenizer, last_model_dir, save_tokenizer)
        logger.info("Saved final epoch model to %s", last_model_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    best_model.to(device)
    best_val_metrics = evaluate(best_model, val_loader, device, threshold)
    best_test_metrics = evaluate(best_model, test_loader, device, threshold)

    resolved_cfg = {
        "seed": seed,
        "device": device_name,
        "data": {
            "train_tsv": str(train_tsv),
            "val_tsv": str(val_tsv),
            "test_tsv": str(test_tsv),
            "test_source": "dedicated_test_tsv" if test_tsv != val_tsv else "same_as_val_tsv",
            "train_shuffle": train_shuffle,
            "eval_shuffle": eval_shuffle,
        },
        "model": {
            "base_model": str(base_model),
            "max_length": max_length,
            "local_files_only": local_files_only,
            "gradient_checkpointing": gradient_checkpointing,
        },
        "saving": {
            "output_dir": str(output_dir),
            "model_dir": str(model_dir),
            "log_dir": str(log_dir),
            "log_file": str(log_path),
            "log_level": log_level,
            "save_tokenizer": save_tokenizer,
            "save_last_model": save_last_model,
            "last_model_dir": str(last_model_dir),
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "adam_beta1": adam_beta1,
            "adam_beta2": adam_beta2,
            "adam_epsilon": adam_epsilon,
            "grad_clip_norm": grad_clip_norm,
            "accumulation_steps": accumulation_steps,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers,
            "prefetch_factor": prefetch_factor,
            "train_drop_last": train_drop_last,
            "eval_drop_last": eval_drop_last,
            "scheduler_type": scheduler_type,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "log_every_steps": log_every_steps,
            "threshold": threshold,
            "monitor": monitor,
            "evaluate_test_every_epoch": evaluate_test_every_epoch,
            "total_training_steps": total_training_steps,
            "num_update_steps_per_epoch": num_update_steps_per_epoch,
        },
    }
    dump_json(output_dir / "resolved_config.json", resolved_cfg)
    dump_json(output_dir / "best_val_metrics.json", best_val_metrics)
    dump_json(output_dir / "best_test_metrics.json", best_test_metrics)

    stage1_summary = {
        "stage": "stage1_cognitive_distortion_training",
        "config_path": str(config_path) if config_path else "",
        "train_tsv": str(train_tsv),
        "val_tsv": str(val_tsv),
        "test_tsv": str(test_tsv),
        "test_source": "dedicated_test_tsv" if test_tsv != val_tsv else "same_as_val_tsv",
        "base_model": str(base_model),
        "output_dir": str(output_dir),
        "model_dir": str(model_dir),
        "last_model_dir": str(last_model_dir),
        "log_file": str(log_path),
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "num_test_examples": len(test_examples),
        "epochs": epochs,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "adam_beta1": adam_beta1,
        "adam_beta2": adam_beta2,
        "adam_epsilon": adam_epsilon,
        "grad_clip_norm": grad_clip_norm,
        "accumulation_steps": accumulation_steps,
        "max_length": max_length,
        "threshold": threshold,
        "scheduler_type": scheduler_type,
        "warmup_steps": warmup_steps,
        "monitor": monitor,
        "device": str(device),
        "save_last_model": save_last_model,
        "save_tokenizer": save_tokenizer,
        "best_monitor_value": float(best_metric) if best_metric is not None else None,
        "best_record": best_record,
        "best_val_metrics": best_val_metrics,
        "best_test_metrics": best_test_metrics,
    }
    with open(output_dir / "stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(stage1_summary, f, ensure_ascii=False, indent=2)

    logger.info("Saved Stage 1 CD-RoBERTa to %s", model_dir)
    logger.info("Saved training history to %s", history_path)
    logger.info("Saved Stage 1 resolved config to %s", output_dir / "resolved_config.json")
    logger.info("Saved Stage 1 best validation metrics to %s", output_dir / "best_val_metrics.json")
    logger.info("Saved Stage 1 best test metrics to %s", output_dir / "best_test_metrics.json")
    logger.info("Saved Stage 1 summary to %s", output_dir / "stage1_summary.json")
    logger.info("Stage 1 run finished.")


if __name__ == "__main__":
    main()
