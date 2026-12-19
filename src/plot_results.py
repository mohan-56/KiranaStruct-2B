"""Generate publication-ready benchmark dispersion charts from results/report.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("results/report.json"))
    parser.add_argument("--out", type=Path, default=Path("results/benchmark_dispersion.png"))
    args = parser.parse_args()

    summaries = json.loads(args.report.read_text(encoding="utf-8"))
    models = [s["model"] for s in summaries]

    metrics = [
        ("strict_schema", "Strict JSON\nSchema"),
        ("tx_type", "Tx Type\nAcc"),
        ("items_norm", "Items &\nFractions"),
        ("arithmetic", "Ledger\nMath"),
        ("exact_match", "End-to-End\nExact Match"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    colors = ["#94a3b8", "#64748b", "#10b981", "#2563eb"][: len(models)]
    if len(models) == 2:
        colors = ["#94a3b8", "#10b981"]

    # Panel 1: 5 Overall Metrics
    ax = axes[0]
    x = np.arange(len(metrics))
    width = 0.72 / max(len(models), 1)
    for idx, s in enumerate(summaries):
        vals = [s["overall"][k] for k, _ in metrics]
        bars = ax.bar(x + (idx - (len(models) - 1) / 2) * width, vals, width, label=s["model"], color=colors[idx])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("KiranaStruct Benchmark: Overall Metrics (N=200 OOD)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel 2: Exact Match by Difficulty Bucket
    ax2 = axes[1]
    buckets = list(summaries[0]["by_bucket"].keys())
    bucket_labels = [b.replace("_", "\n") for b in buckets]
    x2 = np.arange(len(buckets))
    for idx, s in enumerate(summaries):
        vals = [s["by_bucket"][b] for b in buckets]
        bars = ax2.bar(x2 + (idx - (len(models) - 1) / 2) * width, vals, width, label=s["model"], color=colors[idx])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bucket_labels, fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("End-to-End Exact Match (%)")
    ax2.set_title("Dispersion Across Difficulty Buckets (Hinglish / Tenglish / EN)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight")
    print(f"Saved chart -> {args.out}")


if __name__ == "__main__":
    main()
