"""实验评估: 在测试集上计算准确率、混淆矩阵、分类报告、推理响应时间。

用法:
    python -m src.evaluate --model cnn_lstm --feature mfcc
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import matplotlib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .config import CKPT_DIR, DEFAULT_CONFIG, FIG_DIR, OUTPUT_DIR, Config
from .data.commands import CLASS_NAMES
from .dataset import build_datasets
from .features.extract import feature_dim
from .models.networks import build_model


def plot_confusion(cm: np.ndarray, tag: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix ({tag})")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"confusion_{tag}.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def evaluate(cfg: Config, checkpoint: str | None = None) -> Dict:
    device = torch.device(cfg.train.device)
    tag = f"{cfg.train.model}_{cfg.feature.feature_type}"
    ckpt_path = checkpoint or os.path.join(CKPT_DIR, f"{tag}.pth")
    ckpt = torch.load(ckpt_path, map_location=device)

    _, _, test_ds = build_datasets(cfg, feature_type=ckpt["feature_type"])
    loader = DataLoader(test_ds, batch_size=cfg.train.batch_size)

    n_feat = ckpt.get("n_feat", feature_dim(cfg.feature, ckpt["feature_type"]))
    model = build_model(ckpt["model"], n_feat).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    y_true, y_pred, latencies = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            t0 = time.time()
            logits = model(x)
            latencies.append((time.time() - t0) / x.size(0) * 1000.0)
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(y.tolist())

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    cm_path = plot_confusion(cm, tag)

    result = {
        "tag": tag,
        "test_accuracy": acc,
        "avg_latency_ms": float(np.mean(latencies)),
        "n_test": len(y_true),
        "confusion_matrix_png": cm_path,
        "macro_f1": report["macro avg"]["f1-score"],
    }
    print(f"[{tag}] test acc={acc:.3f} macro-F1={result['macro_f1']:.3f} "
          f"avg latency={result['avg_latency_ms']:.2f} ms/样本")

    out_json = os.path.join(OUTPUT_DIR, f"eval_{tag}.json")
    with open(out_json, "w") as f:
        json.dump({"summary": result, "report": report}, f, ensure_ascii=False, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="评估语音识别模型")
    p.add_argument("--model", default="cnn_lstm")
    p.add_argument("--feature", default="mfcc")
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()
    cfg = Config()
    cfg.train.model = args.model
    cfg.feature.feature_type = args.feature
    evaluate(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
