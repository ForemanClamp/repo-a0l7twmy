"""全局配置：路径、音频参数、特征参数、模型与训练超参数。

集中管理所有可调参数，便于实验对比（不同特征/模型/超参数）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")          # TTS / 真人录音原始 wav
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")  # 预处理后 wav
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

for _d in (RAW_DIR, PROCESSED_DIR, CKPT_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# 音频参数
# ---------------------------------------------------------------------------
@dataclass
class AudioConfig:
    sample_rate: int = 16000      # 课程要求统一采样率 16kHz
    duration: float = 2.0          # 统一裁剪/补零到固定时长 (秒)
    top_db: int = 30               # 静音去除阈值 (dB)
    preemphasis: float = 0.97      # 预加重系数

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.duration)


# ---------------------------------------------------------------------------
# 特征参数
# ---------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    # 可选: "mfcc" | "logmel" | "mel" | "fbank"
    feature_type: str = "mfcc"
    n_fft: int = 512
    hop_length: int = 160          # 10ms @16kHz
    win_length: int = 400          # 25ms @16kHz
    n_mels: int = 40
    n_mfcc: int = 40
    fmin: int = 20
    fmax: int = 8000
    # 是否对 MFCC 追加一阶/二阶差分
    use_delta: bool = True


# ---------------------------------------------------------------------------
# 模型与训练参数
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    model: str = "cnn_lstm"        # "cnn_lstm" | "cnn" | "lstm" | "transformer"
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"        # "adam" | "sgd"
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    num_workers: int = 0
    device: str = "cpu"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


DEFAULT_CONFIG = Config()
