# ACD-SSRNet

## 中文说明

本仓库是论文 **Affective and Cognitive Distortions-Aided Suicide Risk Prediction for Long-form Speech in Psychological Support Hotlines** 的代码整理版，用于公开上传 GitHub。

公开版只保留可复现主流程所需的代码、配置文件和目录格式说明，不包含真实热线数据、认知歪曲训练数据、本地预训练模型、训练得到的权重、实验结果、日志文件以及论文投稿材料。

### 仓库包含内容

- `ACD_SSRNet_Code/`：论文对应的核心实现代码与 YAML 配置
- `data/`：真实数据目录格式说明
- `pretrained_model/`：本地预训练模型目录格式说明
- `.gitignore`：面向 GitHub 上传的忽略规则

### 仓库不包含内容

- 真实长语音及其元数据
- 认知歪曲 TSV 数据
- 本地预训练模型权重
- 第一阶段与第二阶段训练产物
- 效率分析结果与临时验证文件
- 论文稿件、回复信和其他非代码材料

### 目录结构

```text
ACD_SSRNet_GitHub/
|-- README.md
|-- .gitignore
|-- data/
|   |-- README.md
|   |-- huilongguan_zisha/
|   |   `-- README.md
|   `-- renzhiwaiqu/
|       `-- README.md
|-- pretrained_model/
|   `-- README.md
`-- ACD_SSRNet_Code/
    |-- README.md
    |-- requirements.txt
    |-- acd_ssrnet/
    |-- configs/
    |-- build_real_dataset.py
    |-- train_cd_roberta.py
    |-- train.py
    |-- evaluate.py
    |-- predict.py
    |-- predict_audio.py
    |-- run_pipeline.py
    |-- analyze_efficiency.py
    |-- run_efficiency_analysis.sh
    |-- cd_roberta/
    |   `-- README.md
    |-- real_dataset/
    |   `-- README.md
    |-- real_outputs/
    |   `-- README.md
    `-- efficiency_reports/
        `-- README.md
```

### 快速开始

1. 进入代码目录并安装依赖：

```bash
cd ACD_SSRNet_Code
pip install -r requirements.txt
```

2. 按照 [data/README.md](data/README.md) 和 [pretrained_model/README.md](pretrained_model/README.md) 准备本地数据与模型目录。

3. 训练第一阶段认知歪曲模型：

```bash
python train_cd_roberta.py \
  --config configs/stage1_full.yaml \
  --device cuda
```

4. 构建第二阶段真实特征数据集：

```bash
python build_real_dataset.py \
  --audio-dir ../data/huilongguan_zisha \
  --metadata ../data/merged_cleaned_data.csv \
  --pretrained-root ../pretrained_model \
  --diarization-model-dir ../pretrained_model/speaker-diarization-community-1 \
  --asr-model-dir ../pretrained_model/SenseVoiceSmall \
  --qwen-caller-model-dir ../pretrained_model/Qwen3-0___6B \
  --cd-roberta-dir cd_roberta \
  --out-dir real_dataset \
  --device cuda \
  --resume
```

5. 训练第二阶段主模型：

```bash
python train.py \
  --config configs/real_full.yaml \
  --output-dir real_outputs \
  --device cuda
```

### GitHub 上传说明

- 该目录结构保留了原项目的相对路径习惯，因此 `../data` 和 `../pretrained_model` 可以直接复用。
- 数据目录、模型目录和结果目录只保留 Markdown 占位说明，便于公开仓库说明格式但不泄露私有文件。
- 入口脚本已经补充统一的路径校验与更清晰的错误提示，缺失数据或模型时会直接提示查看对应 README。

## English

This repository is the cleaned GitHub upload package for the paper **Affective and Cognitive Distortions-Aided Suicide Risk Prediction for Long-form Speech in Psychological Support Hotlines**.

The public version keeps only the reproducible code, YAML configuration files, and directory placeholders. It does not include real hotline recordings, cognitive-distortion TSV files, local pretrained weights, trained checkpoints, experiment outputs, logs, or manuscript submission materials.

### Included

- `ACD_SSRNet_Code/`: core implementation and YAML configurations for the paper
- `data/`: placeholder documentation for the expected private-data layout
- `pretrained_model/`: placeholder documentation for the expected local model layout
- `.gitignore`: GitHub-oriented ignore rules for private/runtime artifacts

### Excluded

- real long-form audio and metadata
- cognitive-distortion TSV data
- local pretrained model weights
- Stage 1 and Stage 2 training outputs
- efficiency-analysis reports and local verification artifacts
- manuscript files, response letters, and other non-code materials

### Quick Start

1. Install the dependencies inside `ACD_SSRNet_Code`:

```bash
cd ACD_SSRNet_Code
pip install -r requirements.txt
```

2. Prepare local data and model directories by following [data/README.md](data/README.md) and [pretrained_model/README.md](pretrained_model/README.md).

3. Train the Stage 1 cognitive-distortion model:

```bash
python train_cd_roberta.py \
  --config configs/stage1_full.yaml \
  --device cuda
```

4. Build the Stage 2 real feature dataset:

```bash
python build_real_dataset.py \
  --audio-dir ../data/huilongguan_zisha \
  --metadata ../data/merged_cleaned_data.csv \
  --pretrained-root ../pretrained_model \
  --diarization-model-dir ../pretrained_model/speaker-diarization-community-1 \
  --asr-model-dir ../pretrained_model/SenseVoiceSmall \
  --qwen-caller-model-dir ../pretrained_model/Qwen3-0___6B \
  --cd-roberta-dir cd_roberta \
  --out-dir real_dataset \
  --device cuda \
  --resume
```

5. Train the Stage 2 main model:

```bash
python train.py \
  --config configs/real_full.yaml \
  --output-dir real_outputs \
  --device cuda
```

### GitHub Upload Notes

- The layout intentionally preserves the original relative-path assumptions, so `../data` and `../pretrained_model` remain valid.
- The data, model, and output directories contain Markdown placeholders only.
- The main entry scripts now provide clearer missing-resource validation and point users to the corresponding placeholder README files.
