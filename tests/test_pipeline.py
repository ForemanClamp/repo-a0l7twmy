"""轻量级冒烟测试: 验证各模块可独立运行 (不依赖训练好的 checkpoint)。

运行: python -m pytest tests/ -v   (或 python tests/test_pipeline.py)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEFAULT_CONFIG
from src.data.commands import CLASS_NAMES, NUM_CLASSES, INTENTS
from src.features.extract import extract_features, feature_dim
from src.llm.client import LLMClient
from src.models.networks import build_model
from src.preprocessing.preprocess import preprocess_signal


def _dummy_wave(seconds=1.5):
    sr = DEFAULT_CONFIG.audio.sample_rate
    t = np.linspace(0, seconds, int(sr * seconds))
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_commands_at_least_8_classes():
    # 课程要求至少 8 类基础指令
    assert NUM_CLASSES >= 8
    assert len(set(CLASS_NAMES)) == NUM_CLASSES
    # 至少存在 llm 路由场景
    assert any(it.route == "llm" for it in INTENTS)


def test_preprocess_fixes_length():
    y = preprocess_signal(_dummy_wave(), DEFAULT_CONFIG.audio)
    assert len(y) == DEFAULT_CONFIG.audio.num_samples


def test_feature_shapes():
    y = preprocess_signal(_dummy_wave(), DEFAULT_CONFIG.audio)
    for ft in ["mfcc", "logmel", "mel", "fbank"]:
        feat = extract_features(y, DEFAULT_CONFIG.audio, DEFAULT_CONFIG.feature, ft)
        assert feat.ndim == 2
        if ft == "mfcc":
            assert feat.shape[0] == feature_dim(DEFAULT_CONFIG.feature, ft)


def test_all_models_forward():
    n_feat = feature_dim(DEFAULT_CONFIG.feature, "mfcc")
    x = torch.randn(2, 1, n_feat, 100)
    for name in ["cnn", "lstm", "gru", "cnn_lstm", "transformer"]:
        model = build_model(name, n_feat)
        out = model(x)
        assert out.shape == (2, NUM_CLASSES)


def test_llm_mock_and_memory():
    client = LLMClient(provider="mock")
    r1 = client.chat("什么是深度学习")
    assert "深度学习" in r1
    client.chat("再详细一点")
    # 上下文记忆: user+assistant 成对存储
    assert len(client.history) == 4
    client.reset()
    assert client.history == []


if __name__ == "__main__":
    for fn in [test_commands_at_least_8_classes, test_preprocess_fixes_length,
               test_feature_shapes, test_all_models_forward, test_llm_mock_and_memory]:
        fn()
        print(f"PASS {fn.__name__}")
    print("所有冒烟测试通过")
