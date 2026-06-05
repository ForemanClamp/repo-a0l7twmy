"""可视化预处理前后的波形与频谱变化, 以及各类特征对比图。

生成图片到 outputs/figures/:
  - preprocess_<intent>.png : 原始 vs 预处理后 波形+频谱
  - features_<intent>.png   : MFCC / Log-Mel / Mel 频谱图对比

用法:
    python scripts/visualize_preprocessing.py
"""
from __future__ import annotations

import glob
import os
import sys

import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DEFAULT_CONFIG, FIG_DIR, RAW_DIR
from src.features.extract import extract_features
from src.preprocessing.preprocess import load_and_preprocess, load_raw

SR = DEFAULT_CONFIG.audio.sample_rate


def viz_preprocess(raw_path: str, intent: str) -> str:
    y_raw = load_raw(raw_path, SR)
    y_proc = load_and_preprocess(raw_path, DEFAULT_CONFIG.audio)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (y, title) in enumerate([(y_raw, "原始 raw"), (y_proc, "预处理后 processed")]):
        axes[0, col].plot(np.linspace(0, len(y) / SR, len(y)), y, lw=0.6)
        axes[0, col].set_title(f"波形 - {title}")
        axes[0, col].set_xlabel("time (s)")
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512)), ref=np.max)
        img = librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="hz", ax=axes[1, col])
        axes[1, col].set_title(f"频谱 - {title}")
        fig.colorbar(img, ax=axes[1, col], format="%+2.0f dB")
    fig.suptitle(f"预处理前后对比: {intent}")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"preprocess_{intent}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def viz_features(raw_path: str, intent: str) -> str:
    y = load_and_preprocess(raw_path, DEFAULT_CONFIG.audio)
    types = ["mfcc", "logmel", "mel"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, ft in zip(axes, types):
        feat = extract_features(y, DEFAULT_CONFIG.audio, DEFAULT_CONFIG.feature, feature_type=ft)
        img = librosa.display.specshow(feat, sr=SR, x_axis="time", ax=ax)
        ax.set_title(f"{ft}  shape={feat.shape}")
        fig.colorbar(img, ax=ax)
    fig.suptitle(f"特征对比: {intent}")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"features_{intent}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def main() -> None:
    intents = sorted(os.listdir(RAW_DIR))[:3]   # 取前 3 类做示例
    for intent in intents:
        wavs = sorted(glob.glob(os.path.join(RAW_DIR, intent, "*.wav")))
        if not wavs:
            continue
        p1 = viz_preprocess(wavs[0], intent)
        p2 = viz_features(wavs[0], intent)
        print(f"[{intent}] {p1} | {p2}")


if __name__ == "__main__":
    main()
