# 预训练模型目录说明

## 中文说明

本目录不附带任何模型文件，只说明默认所需的本地模型结构。推荐目录如下：

```text
pretrained_model/
|-- wavlm-large/
|-- roberta-large/
|-- emotion2vec_plus_large/
|-- speaker-diarization-community-1/
|-- SenseVoiceSmall/
`-- Qwen3-0___6B/
```

各目录默认用途：

- `wavlm-large/`：第二阶段通用语音特征
- `roberta-large/`：第一阶段文本基础模型，以及第二阶段通用文本特征
- `emotion2vec_plus_large/`：第二阶段情感特征
- `speaker-diarization-community-1/`：第二阶段说话人切分
- `SenseVoiceSmall/`：第二阶段片段级 ASR
- `Qwen3-0___6B/`：第二阶段自动来电者说话人选择

说明：

- 第一阶段训练输出的 `cd_roberta/` 不放在本目录，而是在 `ACD_SSRNet_Code/cd_roberta/`。
- 如果你使用不同名称或不同位置的本地模型目录，需要同步修改 YAML 配置或命令行参数。

## English

This directory does not include any pretrained weights. It only documents the default expected local model layout:

```text
pretrained_model/
|-- wavlm-large/
|-- roberta-large/
|-- emotion2vec_plus_large/
|-- speaker-diarization-community-1/
|-- SenseVoiceSmall/
`-- Qwen3-0___6B/
```

Default roles:

- `wavlm-large/`: Stage 2 general speech features
- `roberta-large/`: Stage 1 text backbone and Stage 2 general text features
- `emotion2vec_plus_large/`: Stage 2 affective features
- `speaker-diarization-community-1/`: Stage 2 speaker diarization
- `SenseVoiceSmall/`: Stage 2 segment-level ASR
- `Qwen3-0___6B/`: Stage 2 automatic caller-speaker selection

Notes:

- the Stage 1 output `cd_roberta/` is expected under `ACD_SSRNet_Code/cd_roberta/`, not here
- if you use different local paths or directory names, update the YAML files or CLI arguments accordingly
