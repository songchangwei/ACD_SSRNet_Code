# 数据目录说明

## 中文说明

本目录不附带真实数据，只保留格式说明。默认目录结构如下：

```text
data/
|-- merged_cleaned_data.csv
|-- huilongguan_zisha/
|   `-- <工单号>/
|       |-- *.wav
|       `-- segment.csv
`-- renzhiwaiqu/
    |-- cognitive_distortion_train.tsv
    `-- cognitive_distortion_val.tsv
```

### 1. 长语音标签文件

默认文件名为 `merged_cleaned_data.csv`。推荐至少包含以下列之一：

- 工单编号列：`工单号`，或等价别名 `order_id`、`work_order_id`、`case_id`、`call_id`
- 标签列：`有自杀行为`，或等价别名 `label`、`suicide_label`、`target`

推荐示例：

```csv
工单号,有自杀行为
201604098828,1
201604155653,0
```

### 2. 原始长语音目录

`huilongguan_zisha/` 下每个样本对应一个子目录，目录名应与 `merged_cleaned_data.csv` 中的工单号一致。目录内至少需要一个 `.wav` 文件。

`segment.csv` 可以保留，但正式构建流程会忽略它；第二阶段只递归读取真实音频文件。

### 3. 认知歪曲 TSV

`renzhiwaiqu/` 下默认需要：

- `cognitive_distortion_train.tsv`
- `cognitive_distortion_val.tsv`

当前代码读取 SocialCD 风格 TSV。默认约定为：

- 前 12 列：认知歪曲标签列
- 最后一列开始：文本内容

如果文本中本身含有制表符，代码会把后续列重新拼接回文本。

## English

This directory does not ship any real data. It only documents the expected layout:

```text
data/
|-- merged_cleaned_data.csv
|-- huilongguan_zisha/
|   `-- <work_order_id>/
|       |-- *.wav
|       `-- segment.csv
`-- renzhiwaiqu/
    |-- cognitive_distortion_train.tsv
    `-- cognitive_distortion_val.tsv
```

### 1. Call-Level Metadata

The default metadata file is `merged_cleaned_data.csv`. It should provide at least:

- one ID column such as `工单号`, `order_id`, `work_order_id`, `case_id`, or `call_id`
- one label column such as `有自杀行为`, `label`, `suicide_label`, or `target`

Recommended example:

```csv
工单号,有自杀行为
201604098828,1
201604155653,0
```

### 2. Raw Long-Form Audio

Each sample under `huilongguan_zisha/` should be stored in its own subdirectory named after the work order ID used in the metadata file. Each directory should contain at least one `.wav` file.

`segment.csv` may exist, but the formal Stage 2 builder ignores it and only collects real audio files recursively.

### 3. Cognitive-Distortion TSV Files

The default Stage 1 files are:

- `cognitive_distortion_train.tsv`
- `cognitive_distortion_val.tsv`

The current loader expects a SocialCD-style TSV:

- the first 12 columns are cognitive-distortion labels
- the remaining trailing field(s) form the text

If the text itself contains tab characters, the loader joins the remaining columns back into the final text field.
