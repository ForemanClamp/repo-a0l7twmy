"""语音特征提取: MFCC / Mel 频谱图 / Log-Mel / Filter Bank。

各特征原理简述 (详见实验报告):
  - Mel 频谱图 (mel): 短时傅里叶 -> Mel 滤波器组, 模拟人耳对频率的非线性感知。
  - Log-Mel (logmel): 对 Mel 频谱取对数, 压缩动态范围, 更接近人耳响度感知。
  - Filter Bank (fbank): 与 Log-Mel 类似, 是语音识别常用的滤波器组能量特征。
  - MFCC (mfcc): 对 Log-Mel 做 DCT 去相关, 得到倒谱系数, 维度低、判别性强;
                 可追加一阶/二阶差分 (delta) 描述动态信息。

所有特征统一返回形状 (n_feat, n_frames) 的二维数组, 便于送入 CNN/LSTM。
"""
from __future__ import annotations

import librosa
import numpy as np

try:
    from ..config import DEFAULT_CONFIG, AudioConfig, FeatureConfig
except ImportError:
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.config import DEFAULT_CONFIG, AudioConfig, FeatureConfig


def _mel_spectrogram(y: np.ndarray, ac: AudioConfig, fc: FeatureConfig) -> np.ndarray:
    return librosa.feature.melspectrogram(
        y=y,
        sr=ac.sample_rate,
        n_fft=fc.n_fft,
        hop_length=fc.hop_length,
        win_length=fc.win_length,
        n_mels=fc.n_mels,
        fmin=fc.fmin,
        fmax=fc.fmax,
        power=2.0,
    )


def extract_features(
    y: np.ndarray,
    ac: AudioConfig = DEFAULT_CONFIG.audio,
    fc: FeatureConfig = DEFAULT_CONFIG.feature,
    feature_type: str | None = None,
) -> np.ndarray:
    """从定长波形提取指定类型特征, 返回 (n_feat, n_frames)。"""
    ftype = feature_type or fc.feature_type

    if ftype == "mel":
        feat = _mel_spectrogram(y, ac, fc)

    elif ftype in ("logmel", "fbank"):
        mel = _mel_spectrogram(y, ac, fc)
        feat = librosa.power_to_db(mel, ref=np.max)

    elif ftype == "mfcc":
        mel = _mel_spectrogram(y, ac, fc)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        feat = librosa.feature.mfcc(S=log_mel, n_mfcc=fc.n_mfcc)
        if fc.use_delta:
            d1 = librosa.feature.delta(feat)
            d2 = librosa.feature.delta(feat, order=2)
            feat = np.concatenate([feat, d1, d2], axis=0)
    else:
        raise ValueError(f"未知特征类型: {ftype}")

    # 实例归一化 (零均值单位方差), 稳定训练
    feat = (feat - feat.mean()) / (feat.std() + 1e-9)
    return feat.astype(np.float32)


def feature_dim(
    fc: FeatureConfig = DEFAULT_CONFIG.feature, feature_type: str | None = None
) -> int:
    """返回特征维度 (频率轴大小), 供模型构建使用。"""
    ftype = feature_type or fc.feature_type
    if ftype == "mfcc":
        return fc.n_mfcc * (3 if fc.use_delta else 1)
    return fc.n_mels
