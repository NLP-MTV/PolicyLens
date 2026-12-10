"""Stage 9: figures from the experiment CSVs (results/figures/*.png).

    python scripts/plot_results.py --split test
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["P@5", "R@5", "MRR@5", "nDCG@5"]


def parse_ci(s):
    nums = re.findall(r"-?\d+\.?\d*", str(s))
    return (float(nums[0]), float(nums[1])) if len(nums) >= 2 else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    res = Path(a.results)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(res / f"{a.split}_summary.csv")
    cfgs = s["config"].tolist()
    x = np.arange(len(cfgs))

    # 1. all four metrics per configuration, with 95% bootstrap CIs
    fig, ax = plt.subplots(figsize=(max(8, len(cfgs) * 1.4), 4.5))
    w = 0.8 / len(METRICS)
    for i, m in enumerate(METRICS):
        ci = np.array([parse_ci(c) for c in s[f"{m} CI"]])
        err = np.vstack([s[m] - ci[:, 0], ci[:, 1] - s[m]]).clip(min=0)
        ax.bar(x + (i - 1.5) * w, s[m], w, yerr=err, capsize=2, label=m)
    ax.set_xticks(x, cfgs, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(f"Retrieval performance by configuration ({a.split}, 95% CI)")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{a.split}_retrieval_by_config.png", dpi=200)
    plt.close(fig)

    # 2. chunking comparison: structure-aware vs fixed-size, per retrieval method
    parsed = s["config"].str.extract(r"^(E[1-6]):(\w+)/(\w+)$")
    base = s[parsed[0].notna()].assign(method=parsed[1], strategy=parsed[2])
    if not base.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, m in zip(axes, ["MRR@5", "R@5"]):
            piv = base.pivot(index="method", columns="strategy", values=m).reindex(
                [k for k in ("bm25", "dense", "hybrid") if k in set(base["method"])])
            piv.plot.bar(ax=ax, rot=0)
            ax.set_ylim(0, 1.05)
            ax.set_title(m)
            ax.set_xlabel("")
        fig.suptitle(f"Chunking strategy comparison ({a.split})")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{a.split}_chunking.png", dpi=200)
        plt.close(fig)

    # 3. latency (retrieval + reranking)
    fig, ax = plt.subplots(figsize=(max(7, len(cfgs) * 1.2), 3.8))
    ax.bar(x, s["retrieve_ms"], label="retrieval")
    ax.bar(x, s["rerank_ms"], bottom=s["retrieve_ms"], label="reranking")
    ax.set_xticks(x, cfgs, rotation=30, ha="right")
    ax.set_ylabel("mean ms / query")
    ax.set_title("Latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"{a.split}_latency.png", dpi=200)
    plt.close(fig)

    # 4. MRR@5 by question category
    cat_path = res / f"{a.split}_by_category.csv"
    if cat_path.exists():
        c = pd.read_csv(cat_path)
        piv = c.pivot(index="config", columns="category", values="MRR@5")
        fig, ax = plt.subplots(figsize=(1.2 * len(piv.columns) + 3, 0.5 * len(piv) + 2))
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(piv.index)), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if v == v:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white" if v < 0.6 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, label="MRR@5")
        ax.set_title("MRR@5 by question category")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{a.split}_by_category.png", dpi=200)
        plt.close(fig)
    print(f"Figures saved to {fig_dir}")


if __name__ == "__main__":
    main()