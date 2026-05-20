# 长语音目录格式

## 中文说明

本目录用于放置真实热线长语音，默认结构如下：

```text
huilongguan_zisha/
`-- <工单号>/
    |-- <任意名称>.wav
    |-- <任意名称>.wav
    `-- segment.csv
```

要求：

- 子目录名需要与元数据文件中的 `工单号` 或等价 ID 一致。
- 每个子目录至少包含一个 `.wav` 文件。
- `segment.csv` 不是必须文件，即使存在也会在正式流程中被忽略。

## English

This directory stores the real hotline long-form recordings:

```text
huilongguan_zisha/
`-- <work_order_id>/
    |-- <any_name>.wav
    |-- <any_name>.wav
    `-- segment.csv
```

Requirements:

- each subdirectory name must match the metadata ID
- each subdirectory should contain at least one `.wav` file
- `segment.csv` is optional and ignored by the formal pipeline
