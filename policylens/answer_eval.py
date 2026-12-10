"""Answer-quality and abstention evaluation helpers (Stage 9: human-review rubric)."""
from __future__ import annotations
import pandas as pd

from .stats import cohen_kappa

RUBRIC_COLS = ["reviewer", "factual_correctness_0_2", "completeness_0_2", "claims_total",
               "claims_supported", "citations_total", "citations_correct",
               "abstention_correct_0_1", "comments"]


def abstention_metrics(scores, labels, tau: float) -> dict:
    """Positive class = answerable. Predict answerable when top reranker score >= tau."""
    tp = fp = tn = fn = 0
    for s, y in zip(scores, labels):
        pred = s >= tau
        if pred and y: tp += 1
        elif pred and not y: fp += 1
        elif not pred and not y: tn += 1
        else: fn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tau": tau, "accuracy": (tp + tn) / max(1, len(labels)),
            "precision_answerable": prec, "recall_answerable": rec,
            "f1_answerable": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "unanswerable_abstain_rate": tn / (tn + fp) if tn + fp else float("nan"),
            "false_abstain_rate": fn / (fn + tp) if fn + tp else float("nan"),
            "n": len(labels)}


def best_threshold(scores, labels) -> float:
    """tau maximizing F1 of the 'answerable' class (ties: accuracy, then the lowest tau)."""
    u = sorted(set(scores))
    if not u:
        raise ValueError("no scores")
    cands = [u[0] - 1.0] + [(a + b) / 2 for a, b in zip(u, u[1:])]
    return max(cands, key=lambda t: (abstention_metrics(scores, labels, t)["f1_answerable"],
                                     abstention_metrics(scores, labels, t)["accuracy"], -t))


def summarize_review(df: pd.DataFrame) -> dict:
    """df = review CSV(s) with rubric columns filled in (one row per question per reviewer)."""
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    answered = df[(df["answerable"].astype(str).str.lower().isin(["true", "1"])) &
                  (~df["abstained"].astype(str).str.lower().isin(["true", "1"]))]
    n = lambda c: pd.to_numeric(answered[c], errors="coerce")
    out = {"rows": len(df), "answered_rows": len(answered),
           "factual_correctness_mean": float(n("factual_correctness_0_2").mean()),
           "completeness_mean": float(n("completeness_0_2").mean()),
           "faithfulness": float(n("claims_supported").sum() / n("claims_total").sum())
           if n("claims_total").sum() else float("nan"),
           "citation_correctness": float(n("citations_correct").sum() / n("citations_total").sum())
           if n("citations_total").sum() else float("nan"),
           "auto_flagged_unsupported_citations": float(
               (answered["unsupported_citations"].fillna("").astype(str).str.len() > 0).mean())
           if len(answered) else float("nan")}
    ans = df["answerable"].astype(str).str.lower().isin(["true", "1"])
    abst = df["abstained"].astype(str).str.lower().isin(["true", "1"])
    out["unanswerable_abstain_rate"] = float(abst[~ans].mean()) if (~ans).any() else float("nan")
    out["false_abstain_rate"] = float(abst[ans].mean()) if ans.any() else float("nan")
    out["abstention_correct_reviewed"] = float(num("abstention_correct_0_1").mean())
    return out


def reviewer_agreement(df: pd.DataFrame, col: str):
    """Quadratic-weighted kappa between the first two reviewers on shared questions."""
    revs = [r for r in df["reviewer"].dropna().unique()]
    if len(revs) < 2:
        return None
    a = df[df["reviewer"] == revs[0]].set_index("question_id")[col]
    b = df[df["reviewer"] == revs[1]].set_index("question_id")[col]
    shared = a.index.intersection(b.index)
    pair = pd.concat([pd.to_numeric(a[shared], errors="coerce"),
                      pd.to_numeric(b[shared], errors="coerce")], axis=1).dropna()
    if len(pair) < 2 or pair.iloc[:, 0].nunique() < 2 and pair.iloc[:, 1].nunique() < 2:
        return None
    return cohen_kappa(pair.iloc[:, 0].astype(int).tolist(), pair.iloc[:, 1].astype(int).tolist(),
                       weights="quadratic")