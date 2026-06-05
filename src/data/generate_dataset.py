"""使用 TTS (espeak-ng) + 数据增强自动生成校园语音指令数据集。

由于无法组织真人录音, 这里用 espeak-ng 的普通话 (cmn) 发音合成基础语音,
再通过改变语速、音调、音量并叠加噪声/时间拉伸/移调等增强手段, 模拟
"不同语速、不同音量、不同说话风格、不同录音环境" 的真实场景, 从而为每个
类别生成 >= 40 条样本, 总量 >= 320 条。

生成的所有 wav 统一为单声道、16kHz。真人录音可直接放入对应类别目录下混用。

用法:
    python -m src.data.generate_dataset --per-class 40
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

try:  # 包内运行
    from ..config import DEFAULT_CONFIG, RAW_DIR
    from .commands import INTENTS
except ImportError:  # 脚本直接运行
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.config import DEFAULT_CONFIG, RAW_DIR
    from src.data.commands import INTENTS

import librosa

SR = DEFAULT_CONFIG.audio.sample_rate

# espeak-ng 语音参数组合, 模拟不同说话人风格
SPEEDS = [110, 135, 160, 185]   # words per minute -> 语速
PITCHES = [20, 45, 70]          # 0-99 -> 音调高低
AMPLITUDES = [120, 160, 200]    # 0-200 -> 音量


def _check_espeak() -> None:
    if shutil.which("espeak-ng") is None:
        raise RuntimeError(
            "未找到 espeak-ng, 请先安装: sudo apt-get install -y espeak-ng"
        )


def _tts(text: str, speed: int, pitch: int, amp: int, out_wav: str) -> None:
    """调用 espeak-ng 合成普通话语音到 out_wav。"""
    subprocess.run(
        [
            "espeak-ng", "-v", "cmn",
            "-s", str(speed), "-p", str(pitch), "-a", str(amp),
            "-w", out_wav, text,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _augment(y: np.ndarray, rng: np.random.Generator, variant: int) -> np.ndarray:
    """对基础语音施加随机增强 (模拟不同录音环境)。"""
    # 1. 轻微时间拉伸 (语速扰动)
    rate = rng.uniform(0.92, 1.08)
    if abs(rate - 1.0) > 1e-3:
        y = librosa.effects.time_stretch(y, rate=rate)

    # 2. 轻微移调 (音色扰动)
    if variant % 2 == 0:
        steps = rng.uniform(-1.5, 1.5)
        y = librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)

    # 3. 叠加高斯白噪声 (不同录音环境/底噪)
    snr_db = rng.uniform(15, 35)
    sig_power = np.mean(y ** 2) + 1e-9
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), size=y.shape)
    y = y + noise

    # 4. 随机增益 (不同音量)
    y = y * rng.uniform(0.6, 1.0)

    # 防止削波
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def generate(per_class: int = 40, seed: int = 42) -> int:
    _check_espeak()
    rng = np.random.default_rng(seed)
    total = 0

    combos = [(s, p, a) for s in SPEEDS for p in PITCHES for a in AMPLITUDES]

    with tempfile.TemporaryDirectory() as tmp:
        for intent in INTENTS:
            out_dir = os.path.join(RAW_DIR, intent.name)
            os.makedirs(out_dir, exist_ok=True)
            for i in range(per_class):
                phrase = intent.phrases[i % len(intent.phrases)]
                speed, pitch, amp = combos[i % len(combos)]
                base_wav = os.path.join(tmp, "base.wav")
                _tts(phrase, speed, pitch, amp, base_wav)

                y, _ = librosa.load(base_wav, sr=SR, mono=True)
                if y.size == 0:
                    continue
                y = _augment(y, rng, variant=i)

                out_path = os.path.join(out_dir, f"{intent.name}_{i:03d}.wav")
                sf.write(out_path, y, SR)
                total += 1
            print(f"[{intent.name:18s}] 生成 {per_class} 条 -> {out_dir}")

    print(f"\n完成! 共生成 {total} 条语音样本, 保存在 {RAW_DIR}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="TTS 生成校园语音指令数据集")
    parser.add_argument("--per-class", type=int, default=40, help="每类样本数 (>=40)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(per_class=args.per_class, seed=args.seed)


if __name__ == "__main__":
    main()
