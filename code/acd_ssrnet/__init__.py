"""
ACD-SSRNet package / ACD-SSRNet 包入口。

中文：
这里暴露训练、评估和推理入口会直接使用到的核心对象：
- `ACDSSRNet`：主模型；
- `SegmentFeatureDataset`：真实数据特征数据集；
- `build_folds`：交叉验证划分；
- `infer_feature_dims`：从真实特征文件推断输入维度；
- `load_manifest`、`pad_collate_fn`：清单读取和批处理补齐工具。

English:
This package exports the core objects used directly by the training,
evaluation, and inference entrypoints:
- `ACDSSRNet`: the main model;
- `SegmentFeatureDataset`: dataset for real feature archives;
- `build_folds`: cross-validation split helper;
- `infer_feature_dims`: infer model input dimensions from real features;
- `load_manifest`, `pad_collate_fn`: manifest loading and batch padding utilities.
"""

try:
    from .data import SegmentFeatureDataset, build_folds, infer_feature_dims, load_manifest, pad_collate_fn
    from .model import ACDSSRNet
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    # 中文：保持依赖 PyTorch 的对象在缺少 torch 时延迟失败，这样纯数据准备脚本
    # 仍可导入 feature_extraction 等模块。
    # English: Defer failures for torch-dependent objects so pure data
    # preparation utilities can still import feature_extraction and friends.
    ACDSSRNet = None  # type: ignore
    SegmentFeatureDataset = None  # type: ignore
    build_folds = None  # type: ignore
    infer_feature_dims = None  # type: ignore
    load_manifest = None  # type: ignore
    pad_collate_fn = None  # type: ignore

__all__ = [
    "ACDSSRNet",
    "SegmentFeatureDataset",
    "build_folds",
    "infer_feature_dims",
    "load_manifest",
    "pad_collate_fn",
]
