# 第二阶段特征数据集格式

## 中文说明

本目录用于保存第二阶段构建后的真实多模态特征数据集。公开仓库不附带任何真实特征文件。

默认结构如下：

```text
real_dataset/
|-- manifest.jsonl
|-- build_report.json
`-- samples/
    |-- <sample_id>.npz
    `-- <sample_id>.segments.json
```

文件含义：

- `manifest.jsonl`：训练与评估时读取的样本索引
- `build_report.json`：构建过程摘要
- `samples/*.npz`：四路特征及辅助标签
- `samples/*.segments.json`：片段文本、说话人和筛选信息

## English

This directory stores the real multimodal feature dataset built for Stage 2. No real features are included in the public repository.

Expected layout:

```text
real_dataset/
|-- manifest.jsonl
|-- build_report.json
`-- samples/
    |-- <sample_id>.npz
    `-- <sample_id>.segments.json
```

File roles:

- `manifest.jsonl`: sample index used by training and evaluation
- `build_report.json`: build summary
- `samples/*.npz`: multimodal features and auxiliary labels
- `samples/*.segments.json`: segment text, speaker, and filtering metadata
