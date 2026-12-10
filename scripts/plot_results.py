"""Stage 9: figures for the report (Matplotlib).

    python scripts/plot_results.py --split test
Saves PNGs to results/figures/: metrics_by_config, mrr_by_category, latency, wording (if available).
Error bars are 95% bootstrap CIs (10,000 resamples) over per-question values.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config

METRICS = ["P@5", "R@5", "MRR@5", "nDCG@5"]


def boot_ci(x, n=10000, seed=13):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--results", default=str(config.RESULTS))
    a = ap.parse_args()
    res = Path(a.results)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pq = pd.read_csv(res / f"{a.split}_per_question.csv")
    cfgs = list(dict.fromkeys(pq.config))
    short = [c.split(":")[0] for c in cfgs]

    # 1. metrics by configuration with bootstrap CIs
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / len(METRICS)
    for i, m in enumerate(METRICS):
        means, lo, hi = [], [], []
        for c in cfgs:
            v = pq.loc[pq.config == c, m].values
            l, h = boot_ci(v)
            means.append(v.mean()); lo.append(v.mean() - l); hi.append(h - v.mean())
        ax.bar(np.arange(len(cfgs)) + i * w, means, w, yerr=[lo, hi], capsize=2, label=m)
    ax.set_xticks(np.arange(len(cfgs)) + 0.4 - w / 2, short)
    ax.set_ylabel("score"); ax.set_ylim(0, 1.05); ax.legend(ncol=4, frameon=False)
    ax.set_title(f"Retrieval metrics by configuration ({a.split}, n={pq.question_id.nunique()}; 95% bootstrap CI)")
    save(fig, fig_dir / f"{a.split}_metrics_by_config.png")

    # 2. MRR@5 by category
    if "category" in pq:
        piv = pq.pivot_table(index="config", columns="category", values="MRR@5", aggfunc="mean").reindex(cfgs)
        fig, ax = plt.subplots(figsize=(1.4 * len(piv.columns) + 3, 0.5 * len(cfgs) + 2))
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(cfgs)), short)
        for (r, c), v in np.ndenumerate(piv.values):
            if not np.isnan(v):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black")
        fig.colorbar(im, label="MRR@5"); ax.set_title(f"MRR@5 by question category ({a.split})")
        save(fig, fig_dir / f"{a.split}_mrr_by_category.png")

    # 3. latency
    if {"retrieve_ms", "rerank_ms"} <= set(pq.columns):
        lat = pq.groupby("config")[["retrieve_ms", "rerank_ms"]].mean().reindex(cfgs)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(short, lat.retrieve_ms, label="retrieval")
        ax.bar(short, lat.rerank_ms, bottom=lat.retrieve_ms, label="reranking")
        ax.set_ylabel("mean ms per query"); ax.legend(frameon=False)
        ax.set_title("Per-query latency by stage")
        save(fig, fig_dir / f"{a.split}_latency.png")

    # 4. wording gap
    wf = res / "wording_summary.csv"
    if wf.exists():
        ws = pd.read_csv(wf)
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(ws))
        ax.bar(x - 0.2, ws.MRR_formal, 0.4, label="formal")
        ax.bar(x + 0.2, ws.MRR_plain, 0.4, label="plain-language")
        ax.set_xticks(x, [c.split(":")[0] for c in ws.config]); ax.set_ylim(0, 1.05)
        ax.set_ylabel("MRR@5"); ax.legend(frameon=False); ax.set_title("Formal vs plain-language wording (paired questions)")
        save(fig, fig_dir / "wording_gap.png")


if __name__ == "__main__":
    main()