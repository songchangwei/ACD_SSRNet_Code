# 第一阶段模型输出格式

## 中文说明

本目录用于保存第一阶段认知歪曲模型的训练输出。公开仓库不附带任何真实权重文件。

默认结构示例：

```text
cd_roberta/
|-- config.json
|-- model.safetensors
|-- tokenizer_config.json
|-- tokenizer.json
|-- vocab.json
|-- merges.txt
|-- training_history.json
|-- resolved_config.json
|-- best_val_metrics.json
|-- best_test_metrics.json
|-- stage1_summary.json
`-- logs/
    `-- stage1_train.log
```

第二阶段构建真实特征数据集时，`--cd-roberta-dir` 默认指向本目录。

## English

This directory stores the Stage 1 cognitive-distortion model outputs. No real checkpoints are included in the public repository.

Illustrative layout:

```text
cd_roberta/
|-- config.json
|-- model.safetensors
|-- tokenizer_config.json
|-- tokenizer.json
|-- vocab.json
|-- merges.txt
|-- training_history.json
|-- resolved_config.json
|-- best_val_metrics.json
|-- best_test_metrics.json
|-- stage1_summary.json
`-- logs/
    `-- stage1_train.log
```

During Stage 2 feature building, `--cd-roberta-dir` points to this directory by default.
