# 校园智能语音助手 (Campus Intelligent Voice Assistant)

基于**深度学习**与**大模型 API** 的校园智能语音助手，实现 **「语音输入 → 语音识别 → 智能理解 → 结果反馈」** 完整闭环。

系统不仅能识别校园语音指令（查天气、查课表、播放音乐等），还能将自然语言提问路由到大语言模型（LLM），生成智能问答回复，并支持多轮上下文对话。

---

## 功能总览

| 模块 | 说明 | 对应代码 |
| --- | --- | --- |
| 语音数据集生成 | TTS (espeak-ng) + 数据增强自动生成 10 类、共 400 条语音样本（16kHz wav）；支持混入真人录音 | `src/data/` |
| 语音预处理 | 预加重、静音去除、谱减降噪、幅度归一化、定长切分 | `src/preprocessing/` |
| 特征提取 | MFCC / Mel 频谱图 / Log-Mel / Filter Bank | `src/features/` |
| 深度学习模型 | CNN / LSTM / GRU / CNN-LSTM / Transformer | `src/models/` |
| 训练 | loss/acc 曲线、checkpoint、超参数可配置 | `src/train.py` |
| 大模型交互 | Mock + OpenAI/智谱/通义/文心，多轮上下文记忆 | `src/llm/` |
| 端到端助手 | 语音→意图→本地动作 or LLM 回复→（可选）语音播报 | `src/assistant.py` |
| 评估 | 准确率、混淆矩阵、分类报告、响应时间、模型/特征对比 | `src/evaluate.py`, `scripts/run_experiments.py` |
| 交互界面 | CLI + Flask Web UI | `src/cli.py`, `src/webapp/` |

---

## 快速开始

### 1. 环境准备

```bash
# 系统依赖 (TTS 引擎 + 音频工具)
sudo apt-get install -y espeak-ng sox ffmpeg

# Python 依赖
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 生成并预处理数据集

```bash
# TTS 生成 10 类 × 40 条 = 400 条语音样本 (16kHz wav)
python -m src.data.generate_dataset --per-class 40

# 预处理: raw -> processed (去静音/降噪/归一化/定长)
python -m src.preprocessing.preprocess
```

> 想用**真人录音**？把 wav 放到 `data/raw/<意图名>/` 下（与 TTS 样本混用），重新运行预处理即可。意图名见 `src/data/commands.py`。

### 3. 训练语音识别模型

```bash
python -m src.train --model cnn_lstm --feature mfcc --epochs 30
```

可选 `--model {cnn,lstm,gru,cnn_lstm,transformer}`，`--feature {mfcc,logmel,mel,fbank}`。
训练曲线保存到 `outputs/figures/curves_*.png`，最优模型保存到 `outputs/checkpoints/`。

### 4. 评估

```bash
python -m src.evaluate --model cnn_lstm --feature mfcc
```

输出测试准确率、macro-F1、平均响应时间，混淆矩阵图保存到 `outputs/figures/confusion_*.png`。

### 5. 运行语音助手

```bash
# CLI: 识别单个语音并回复
python -m src.cli --wav data/processed/ai_question/ai_question_000.wav

# 交互模式 (随机抽样模拟语音输入)
python -m src.cli --interactive

# Web UI
python -m src.webapp.app   # 浏览器访问 http://127.0.0.1:5000
```

---

## 配置大模型 API

默认使用**本地 Mock**（离线、无需 Key）。配置真实大模型只需设置环境变量：

```bash
# OpenAI
export LLM_PROVIDER=openai   && export OPENAI_API_KEY=sk-xxx
# 智谱 AI (GLM)
export LLM_PROVIDER=zhipu    && export ZHIPU_API_KEY=xxx
# 阿里云通义千问
export LLM_PROVIDER=dashscope && export DASHSCOPE_API_KEY=xxx
# 百度文心
export LLM_PROVIDER=qianfan  && export QIANFAN_API_KEY=xxx
```

四家均走 OpenAI 兼容的 Chat Completions 协议，调用失败时自动回退到本地 Mock，保证系统始终可用。

---

## 一键对比实验

```bash
python scripts/run_experiments.py --epochs 20     # 完整
python scripts/run_experiments.py --quick          # 快速冒烟
python scripts/visualize_preprocessing.py          # 预处理前后 & 特征对比图
```

对比矩阵默认覆盖 `CNN / LSTM / CNN-LSTM / Transformer × MFCC` 以及 `CNN-LSTM × {MFCC, Log-Mel, Mel}`，结果汇总到 `outputs/experiments_summary.json` 与 `outputs/figures/comparison.png`。

---

## 项目结构

```
campus-voice-assistant/
├── src/
│   ├── config.py              # 全局配置 (音频/特征/模型/训练超参)
│   ├── data/
│   │   ├── commands.py        # 10 类意图 + 说法 + 路由定义
│   │   └── generate_dataset.py# TTS + 增强 数据生成
│   ├── preprocessing/preprocess.py  # 预处理流水线
│   ├── features/extract.py    # MFCC/Mel/Log-Mel/FBank
│   ├── models/networks.py     # CNN/LSTM/GRU/CNN-LSTM/Transformer
│   ├── dataset.py             # torch Dataset + 分层划分
│   ├── train.py               # 训练 + 曲线
│   ├── evaluate.py            # 评估 + 混淆矩阵
│   ├── llm/client.py          # 大模型客户端 (Mock + 多 provider)
│   ├── assistant.py           # 端到端助手
│   ├── cli.py                 # 命令行入口
│   └── webapp/                # Flask Web UI
├── scripts/
│   ├── run_experiments.py     # 模型×特征对比实验
│   └── visualize_preprocessing.py
├── tests/test_pipeline.py     # 冒烟测试
├── report/REPORT_TEMPLATE.md  # 实验报告模板
└── requirements.txt
```

---

## 测试

```bash
python tests/test_pipeline.py        # 或 python -m pytest tests/ -v
```

---

## 说明

- TTS 生成的数据用于让系统**立即可端到端跑通**并演示完整流程；课程要求的"不同语速/音量/说话风格/录音环境"通过改变 espeak-ng 参数 + 时间拉伸/移调/加噪/增益等增强手段模拟。建议后续补充真人录音以贴近真实场景。
- 实验报告模板见 [`report/REPORT_TEMPLATE.md`](report/REPORT_TEMPLATE.md)，按其中结构填入你的实验数据与图表即可。
