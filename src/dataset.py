"""PyTorch 数据集: 加载预处理后的 wav, 提取特征, 返回 (feature_tensor, label)。

支持按比例划分 train/val/test (分层抽样, 保证各类别比例一致)。
"""
from __future__ import annotations

import glob
import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DEFAULT_CONFIG, PROCESSED_DIR, Config
from .data.commands import label_to_index
from .features.extract import extract_features
from .preprocessing.preprocess import load_raw, preprocess_signal


class SpeechCommandDataset(Dataset):
    """从文件列表构建。特征在 __getitem__ 中实时提取 (数据量小, 开销可接受)。"""

    def __init__(
        self,
        files: List[str],
        labels: List[int],
        cfg: Config = DEFAULT_CONFIG,
        feature_type: str | None = None,
        preprocess: bool = False,
    ):
        assert len(files) == len(labels)
        self.files = files
        self.labels = labels
        self.cfg = cfg
        self.feature_type = feature_type or cfg.feature.feature_type
        # processed 目录里的音频已预处理; raw 目录需要 preprocess=True
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.files[idx]
        y = load_raw(path, self.cfg.audio.sample_rate)
        if self.preprocess:
            y = preprocess_signal(y, self.cfg.audio)
        feat = extract_features(
            y, self.cfg.audio, self.cfg.feature, feature_type=self.feature_type
        )
        # (n_feat, n_frames) -> 增加通道维 (1, n_feat, n_frames)
        x = torch.from_numpy(feat).unsqueeze(0)
        return x, self.labels[idx]


def _gather(root: str) -> Tuple[List[str], List[int]]:
    files, labels = [], []
    for cls_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(cls_dir):
            continue
        cls = os.path.basename(cls_dir)
        for wav in sorted(glob.glob(os.path.join(cls_dir, "*.wav"))):
            files.append(wav)
            labels.append(label_to_index(cls))
    return files, labels


def stratified_split(
    files: List[str],
    labels: List[int],
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
):
    """分层划分, 保证每个类别在 train/val/test 中比例一致。"""
    rng = np.random.default_rng(seed)
    files = np.array(files)
    labels = np.array(labels)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test:n_test + n_val])
        train_idx.extend(idx[n_test + n_val:])
    rng.shuffle(train_idx)
    return (
        (files[train_idx].tolist(), labels[train_idx].tolist()),
        (files[val_idx].tolist(), labels[val_idx].tolist()),
        (files[test_idx].tolist(), labels[test_idx].tolist()),
    )


def build_datasets(
    cfg: Config = DEFAULT_CONFIG,
    root: str = PROCESSED_DIR,
    feature_type: str | None = None,
    preprocess: bool = False,
):
    """返回 (train_ds, val_ds, test_ds)。"""
    files, labels = _gather(root)
    if not files:
        raise RuntimeError(
            f"在 {root} 未找到任何 wav, 请先运行数据生成与预处理。"
        )
    (tr_f, tr_l), (va_f, va_l), (te_f, te_l) = stratified_split(
        files, labels, cfg.train.val_ratio, cfg.train.test_ratio, cfg.train.seed
    )
    make = lambda f, l: SpeechCommandDataset(f, l, cfg, feature_type, preprocess)
    return make(tr_f, tr_l), make(va_f, va_l), make(te_f, te_l)
