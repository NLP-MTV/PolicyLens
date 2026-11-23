"""Statistical analysis: bootstrap CIs, paired Wilcoxon, Holm correction, Cohen's kappa."""
from __future__ import annotations
import numpy as np

from . import config


def bootstrap_ci(values, n_resamples=config.BOOTSTRAP_RESAMPLES, alpha=0.05, seed=config.SEED):
    v = np.asarray([x for x in values if x == x], dtype=float)      # drop NaN
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_resamples, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_paired(a, b) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value; 1.0 if all differences are zero."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    d = a[mask] - b[mask]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    try:
        return float(wilcoxon(a[mask], b[mask], zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def cohen_kappa(a: list, b: list, weights: str | None = None) -> float:
    """weights=None for categorical labels; 'quadratic' for ordinal relevance grades."""
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights=weights))