"""一键对比实验: 不同模型 × 不同特征的语音识别性能对比。

依次训练并评估若干 (模型, 特征) 组合, 汇总测试准确率、macro-F1、响应时间,
输出对比柱状图与 CSV/JSON 到 outputs/。

用法:
    python scripts/run_experiments.py --epochs 20
    python scripts/run_experiments.py --quick      # 快速冒烟 (少量 epoch)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import FIG_DIR, OUTPUT_DIR, Config
from src.evaluate import evaluate
from src.train import train

# 默认对比矩阵
MODEL_FEATURE_GRID = [
    ("cnn", "mfcc"),
    ("lstm", "mfcc"),
    ("cnn_lstm", "mfcc"),
    ("transformer", "mfcc"),
    ("cnn_lstm", "logmel"),
    ("cnn_lstm", "mel"),
]


def make_cfg(model: str, feature: str, epochs: int) -> Config:
    cfg = Config()
    cfg.train.model = model
    cfg.feature.feature_type = feature
    cfg.train.epochs = epochs
    return cfg


def plot_comparison(rows: list[dict]) -> str:
    tags = [r["tag"] for r in rows]
    accs = [r["test_accuracy"] for r in rows]
    f1s = [r["macro_f1"] for r in rows]
    x = range(len(tags))
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.38
    ax.bar([i - w / 2 for i in x], accs, w, label="test acc")
    ax.bar([i + w / 2 for i in x], f1s, w, label="macro-F1")
    ax.set_xticks(list(x)); ax.set_xticklabels(tags, rotation=30, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.legend()
    ax.set_title("模型 × 特征 性能对比")
    for i, v in enumerate(accs):
        ax.text(i - w / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "comparison.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--quick", action="store_true", help="快速冒烟测试")
    args = p.parse_args()
    epochs = 3 if args.quick else args.epochs

    rows = []
    for model, feature in MODEL_FEATURE_GRID:
        print(f"\n===== 训练 {model} + {feature} (epochs={epochs}) =====")
        cfg = make_cfg(model, feature, epochs)
        train(cfg)
        res = evaluate(cfg)
        rows.append(res)

    rows.sort(key=lambda r: r["test_accuracy"], reverse=True)
    fig = plot_comparison(rows)

    out_json = os.path.join(OUTPUT_DIR, "experiments_summary.json")
    with open(out_json, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n===== 实验汇总 (按准确率排序) =====")
    print(f"{'tag':28s} {'acc':>6s} {'macroF1':>8s} {'latency(ms)':>12s}")
    for r in rows:
        print(f"{r['tag']:28s} {r['test_accuracy']:.3f} {r['macro_f1']:>8.3f} "
              f"{r['avg_latency_ms']:>12.2f}")
    print(f"\n对比图: {fig}\n汇总: {out_json}")


if __name__ == "__main__":
    main()
