# 认知歪曲 TSV 格式

## 中文说明

本目录用于放置第一阶段训练所需的认知歪曲文本数据，默认文件为：

```text
renzhiwaiqu/
|-- cognitive_distortion_train.tsv
`-- cognitive_distortion_val.tsv
```

当前代码采用 SocialCD 风格 TSV：

- 前 12 列为标签列
- 第 13 列及之后拼接为文本列

推荐示意：

```tsv
0	0	0	0	0	0	0	0	0	0	1	0	我感觉自己什么都做不好
1	0	0	0	0	0	0	1	0	0	0	0	我总觉得未来不会变好
```

如果你有独立测试集，可以额外准备 `cognitive_distortion_test.tsv`，然后在 `configs/stage1_full.yaml` 中修改 `data.test_tsv`。

## English

This directory stores the Stage 1 cognitive-distortion text data:

```text
renzhiwaiqu/
|-- cognitive_distortion_train.tsv
`-- cognitive_distortion_val.tsv
```

The current code expects a SocialCD-style TSV:

- the first 12 columns are label columns
- column 13 onward is joined into the text field

Illustrative example:

```tsv
0	0	0	0	0	0	0	0	0	0	1	0	我感觉自己什么都做不好
1	0	0	0	0	0	0	1	0	0	0	0	我总觉得未来不会变好
```

If you have a dedicated test split, you can additionally prepare `cognitive_distortion_test.tsv` and update `data.test_tsv` in `configs/stage1_full.yaml`.
