"""语音预处理: 加载 -> 预加重 -> 静音段去除 -> 幅度归一化 -> 基础降噪 -> 定长切分/补零。

提供单文件处理函数, 以及把 data/raw 批量处理到 data/processed 的入口。
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

try:
    from ..config import DEFAULT_CONFIG, PROCESSED_DIR, RAW_DIR, AudioConfig
except ImportError:
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.config import DEFAULT_CONFIG, PROCESSED_DIR, RAW_DIR, AudioConfig


def pre_emphasis(y: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """预加重: 提升高频分量, 平衡频谱。"""
    return np.append(y[0], y[1:] - coeff * y[:-1])


def remove_silence(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    """去除首尾及中间的静音段 (基于能量阈值)。"""
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        return y
    return np.concatenate([y[s:e] for s, e in intervals])


def spectral_gate_denoise(y: np.ndarray, sr: int, n_fft: int = 512) -> np.ndarray:
    """基础谱减法降噪: 用前若干帧估计噪声谱, 再做谱门限。"""
    stft = librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 4)
    mag, phase = np.abs(stft), np.angle(stft)
    # 用最低能量的 10% 帧估计噪声底
    frame_energy = mag.sum(axis=0)
    k = max(1, int(0.1 * mag.shape[1]))
    noise_idx = np.argsort(frame_energy)[:k]
    noise_profile = np.mean(mag[:, noise_idx], axis=1, keepdims=True)
    # 谱减 + 门限
    mag_clean = np.maximum(mag - 1.0 * noise_profile, 0.0)
    stft_clean = mag_clean * np.exp(1j * phase)
    y_clean = librosa.istft(stft_clean, hop_length=n_fft // 4, length=len(y))
    return y_clean.astype(np.float32)


def normalize(y: np.ndarray) -> np.ndarray:
    """峰值归一化到 [-1, 1]。"""
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak).astype(np.float32)


def fix_length(y: np.ndarray, num_samples: int) -> np.ndarray:
    """定长: 过长截断 (取中间), 过短补零 (居中)。"""
    if len(y) > num_samples:
        start = (len(y) - num_samples) // 2
        return y[start:start + num_samples]
    if len(y) < num_samples:
        pad = num_samples - len(y)
        left = pad // 2
        return np.pad(y, (left, pad - left))
    return y


def preprocess_signal(
    y: np.ndarray, cfg: AudioConfig, denoise: bool = True
) -> np.ndarray:
    """完整信号级预处理流水线 (不含加载)。"""
    y = pre_emphasis(y, cfg.preemphasis)
    if denoise:
        y = spectral_gate_denoise(y, cfg.sample_rate, n_fft=512)
    y = remove_silence(y, cfg.top_db)
    if y.size == 0:
        y = np.zeros(cfg.num_samples, dtype=np.float32)
    y = normalize(y)
    y = fix_length(y, cfg.num_samples)
    return y


def load_and_preprocess(
    path: str, cfg: AudioConfig = DEFAULT_CONFIG.audio, denoise: bool = True
) -> np.ndarray:
    """从文件加载并预处理, 返回定长波形。"""
    y, _ = librosa.load(path, sr=cfg.sample_rate, mono=True)
    return preprocess_signal(y, cfg, denoise=denoise)


def load_raw(path: str, sr: int) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def run_batch(denoise: bool = True) -> Tuple[int, int]:
    """把 data/raw 下所有 wav 预处理后写入 data/processed (保持类别子目录)。"""
    cfg = DEFAULT_CONFIG.audio
    wavs = glob.glob(os.path.join(RAW_DIR, "*", "*.wav"))
    ok = 0
    for path in wavs:
        cls = os.path.basename(os.path.dirname(path))
        out_dir = os.path.join(PROCESSED_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        y = load_and_preprocess(path, cfg, denoise=denoise)
        sf.write(os.path.join(out_dir, os.path.basename(path)), y, cfg.sample_rate)
        ok += 1
    print(f"预处理完成: {ok}/{len(wavs)} 个文件 -> {PROCESSED_DIR}")
    return ok, len(wavs)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量语音预处理 raw -> processed")
    parser.add_argument("--no-denoise", action="store_true", help="关闭降噪")
    args = parser.parse_args()
    run_batch(denoise=not args.no_denoise)


if __name__ == "__main__":
    main()
