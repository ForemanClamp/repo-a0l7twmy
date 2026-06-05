"""训练脚本: 训练语音识别模型, 记录 loss/acc 曲线, 保存最优 checkpoint。

用法:
    python -m src.train --model cnn_lstm --feature mfcc --epochs 30
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import CKPT_DIR, DEFAULT_CONFIG, FIG_DIR, Config
from .dataset import build_datasets
from .features.extract import feature_dim
from .models.networks import build_model


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    torch.set_grad_enabled(train)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


def plot_curves(history: Dict[str, list], tag: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.suptitle(f"Training curves ({tag})")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"curves_{tag}.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def train(cfg: Config) -> Dict:
    set_seed(cfg.train.seed)
    device = torch.device(cfg.train.device)
    tag = f"{cfg.train.model}_{cfg.feature.feature_type}"

    train_ds, val_ds, test_ds = build_datasets(cfg, feature_type=cfg.feature.feature_type)
    print(f"样本数: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    tl = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                    num_workers=cfg.train.num_workers)
    vl = DataLoader(val_ds, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)

    n_feat = feature_dim(cfg.feature, cfg.feature.feature_type)
    model = build_model(cfg.train.model, n_feat).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型={cfg.train.model} 特征={cfg.feature.feature_type} n_feat={n_feat} 参数量={n_params:,}")

    criterion = nn.CrossEntropyLoss()
    if cfg.train.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                                     weight_decay=cfg.train.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.train.lr,
                                    momentum=0.9, weight_decay=cfg.train.weight_decay)

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_acc, best_path = 0.0, os.path.join(CKPT_DIR, f"{tag}.pth")

    for ep in range(1, cfg.train.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, tl, criterion, optimizer, device, True)
        va_loss, va_acc = run_epoch(model, vl, criterion, optimizer, device, False)
        history["train_loss"].append(tr_loss); history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc); history["val_acc"].append(va_acc)
        print(f"epoch {ep:3d}/{cfg.train.epochs} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.3f}")
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({
                "model_state": model.state_dict(),
                "model": cfg.train.model,
                "feature_type": cfg.feature.feature_type,
                "n_feat": n_feat,
                "val_acc": va_acc,
            }, best_path)

    fig_path = plot_curves(history, tag)
    print(f"最优 val acc={best_acc:.3f} | checkpoint={best_path} | 曲线={fig_path}")

    hist_path = os.path.join(FIG_DIR, f"history_{tag}.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return {"tag": tag, "best_val_acc": best_acc, "checkpoint": best_path,
            "curves": fig_path, "history": hist_path}


def build_cfg_from_args(args) -> Config:
    cfg = Config()
    cfg.train.model = args.model
    cfg.feature.feature_type = args.feature
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.optimizer = args.optimizer
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description="训练语音识别模型")
    p.add_argument("--model", default="cnn_lstm",
                   choices=["cnn", "lstm", "gru", "cnn_lstm", "transformer"])
    p.add_argument("--feature", default="mfcc",
                   choices=["mfcc", "logmel", "mel", "fbank"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    args = p.parse_args()
    train(build_cfg_from_args(args))


if __name__ == "__main__":
    main()
