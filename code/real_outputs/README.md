# 第二阶段训练输出格式

## 中文说明

本目录用于保存第二阶段主模型训练结果。公开仓库不附带任何真实训练结果。

默认结构示例：

```text
real_outputs/
|-- resolved_config.json
|-- cv_summary.json
|-- fold_00/
|   |-- best_model.pt
|   |-- metrics.json
|   |-- history.json
|   `-- timing_summary.json
|-- fold_01/
`-- ...
```

## English

This directory stores the Stage 2 training outputs. No real experiment outputs are included in the public repository.

Illustrative layout:

```text
real_outputs/
|-- resolved_config.json
|-- cv_summary.json
|-- fold_00/
|   |-- best_model.pt
|   |-- metrics.json
|   |-- history.json
|   `-- timing_summary.json
|-- fold_01/
`-- ...
```
