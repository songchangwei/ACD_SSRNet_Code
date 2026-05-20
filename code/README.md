# ACD-SSRNet Code

## 中文说明

本目录是论文 **Affective and Cognitive Distortions-Aided Suicide Risk Prediction for Long-form Speech in Psychological Support Hotlines** 的核心代码实现，也是该论文公开 GitHub 仓库中的主要代码部分。

公开版保留了可复现主流程所需的训练、构建、评估和推理脚本，同时移除了真实数据、私有模型权重和本地实验产物。

### 主要模块

- `acd_ssrnet/`：模型结构、损失函数、数据集读取、训练引擎与特征接口
- `configs/`：第一阶段与第二阶段 YAML 配置文件
- `train_cd_roberta.py`：第一阶段认知歪曲模型训练
- `build_real_dataset.py`：第二阶段真实多模态特征数据集构建
- `train.py`：第二阶段主模型训练
- `evaluate.py`：第二阶段 checkpoint 评估
- `predict.py`：单个 `.npz` 特征样本推理
- `predict_audio.py`：原始长语音直接推理
- `run_pipeline.py`：串联两阶段正式流程
- `analyze_efficiency.py` / `run_efficiency_analysis.sh`：效率分析入口

### 常用命令

#### 1. 第一阶段训练

```bash
python train_cd_roberta.py \
  --config configs/stage1_full.yaml \
  --device cuda
```

#### 2. 第二阶段构建真实特征数据集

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

#### 3. 第二阶段训练

```bash
python train.py \
  --config configs/real_full.yaml \
  --output-dir real_outputs \
  --device cuda
```

#### 4. 端到端流程

```bash
python run_pipeline.py \
  --audio-dir ../data/huilongguan_zisha \
  --metadata ../data/merged_cleaned_data.csv \
  --pretrained-root ../pretrained_model \
  --asr-model-dir ../pretrained_model/SenseVoiceSmall \
  --qwen-caller-model-dir ../pretrained_model/Qwen3-0___6B \
  --diarization-model-dir ../pretrained_model/speaker-diarization-community-1 \
  --stage1-config configs/stage1_full.yaml \
  --train-config configs/real_full.yaml \
  --device cuda
```

### 占位目录

- [cd_roberta/README.md](cd_roberta/README.md)：第一阶段模型输出格式
- [real_dataset/README.md](real_dataset/README.md)：第二阶段特征数据格式
- [real_outputs/README.md](real_outputs/README.md)：第二阶段训练输出格式
- [efficiency_reports/README.md](efficiency_reports/README.md)：效率分析结果格式

### 代码整理说明

- 公开版脚本统一补充了更清晰的路径校验，便于在缺少私有数据或模型时快速定位所需目录。
- 默认 YAML 路径已经适配当前公开仓库结构。
- 训练输出目录和数据构建目录保留占位说明，避免把真实结果直接上传到 GitHub。

## English

This directory contains the core implementation for the paper **Affective and Cognitive Distortions-Aided Suicide Risk Prediction for Long-form Speech in Psychological Support Hotlines** and serves as the main code payload for the public GitHub repository.

The public package keeps the training, dataset-building, evaluation, and inference scripts required for reproducibility while removing private data, local pretrained weights, and experiment artifacts.

### Main Modules

- `acd_ssrnet/`: model components, losses, datasets, training engine, and feature interfaces
- `configs/`: YAML configurations for both training phases
- `train_cd_roberta.py`: Stage 1 cognitive-distortion model training
- `build_real_dataset.py`: Stage 2 real multimodal feature-dataset builder
- `train.py`: Stage 2 main-model training
- `evaluate.py`: Stage 2 checkpoint evaluation
- `predict.py`: inference from a single `.npz` feature sample
- `predict_audio.py`: direct inference from raw long-form audio
- `run_pipeline.py`: end-to-end two-stage pipeline launcher
- `analyze_efficiency.py` / `run_efficiency_analysis.sh`: efficiency-analysis entrypoints

### Common Commands

#### 1. Train Stage 1

```bash
python train_cd_roberta.py \
  --config configs/stage1_full.yaml \
  --device cuda
```

#### 2. Build the Stage 2 Real Feature Dataset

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

#### 3. Train Stage 2

```bash
python train.py \
  --config configs/real_full.yaml \
  --output-dir real_outputs \
  --device cuda
```

#### 4. Run the Full Pipeline

```bash
python run_pipeline.py \
  --audio-dir ../data/huilongguan_zisha \
  --metadata ../data/merged_cleaned_data.csv \
  --pretrained-root ../pretrained_model \
  --asr-model-dir ../pretrained_model/SenseVoiceSmall \
  --qwen-caller-model-dir ../pretrained_model/Qwen3-0___6B \
  --diarization-model-dir ../pretrained_model/speaker-diarization-community-1 \
  --stage1-config configs/stage1_full.yaml \
  --train-config configs/real_full.yaml \
  --device cuda
```

### Placeholder Directories

- [cd_roberta/README.md](cd_roberta/README.md): expected Stage 1 model outputs
- [real_dataset/README.md](real_dataset/README.md): expected Stage 2 feature dataset outputs
- [real_outputs/README.md](real_outputs/README.md): expected Stage 2 training outputs
- [efficiency_reports/README.md](efficiency_reports/README.md): expected efficiency-analysis outputs

### Public-Release Notes

- The public scripts now provide clearer path validation so missing private resources are easier to diagnose.
- The default YAML paths are aligned with the current repository layout.
- Output directories are retained as documented placeholders rather than shipping real experiment results.
