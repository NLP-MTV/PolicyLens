"""Stage 9 helpers: question accessors, abstention-threshold search, review scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------- question accessors
def _get(obj, names, default=None):
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v is not None:
            return v
    return default


def qid(q) -> str:      return str(_get(q, ["question_id", "id", "qid"], ""))
def qtext(q) -> str:    return str(_get(q, ["text", "question", "question_text"], ""))
def qcat(q) -> str:     return str(_get(q, ["category"], ""))
def qsplit(q) -> str:   return str(_get(q, ["split"], ""))
def qgroup(q) -> str:   return str(_get(q, ["paraphrase_group_id", "paraphrase_group", "group_id"], ""))


def to_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s.startswith(("unanswer", "not ", "no", "false", "0")):
        return False
    return s in ("answerable", "yes", "true", "1", "y")


def qanswerable(q) -> bool:
    v = _get(q, ["answerable", "is_answerable", "answerability", "answerability_label"], None)
    if v is None:
        return "unanswer" not in qcat(q).lower()
    return to_bool(v)


# ------------------------------------------------- abstention threshold
def best_threshold(scores, unanswerable) -> dict:
    """Pick tau maximising F1 of 'abstain if top score < tau' (positive class = unanswerable).
    Ties go to the lowest tau (fewest false abstentions)."""
    s = np.asarray(scores, float)
    y = np.asarray(unanswerable, bool)
    if len(s) == 0:
        raise ValueError("no scores")
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    best = None
    for t in cands:
        pred = s < t
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if best is None or f1 > best["f1"] + 1e-12:
            best = {"tau": float(t), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best


# ------------------------------------------------------- review scoring
def weighted_kappa(a, b, labels=(0, 1, 2)) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return float("nan")
    if np.array_equal(a, b) and len(set(a)) == 1:
        return 1.0
    from sklearn.metrics import cohen_kappa_score
    k = cohen_kappa_score(a, b, labels=list(labels), weights="quadratic")
    return float(k)


def _ratio_stats(d, reviewers, num, den):
    pooled, macro = {}, {}
    for r in reviewers:
        n, m = d[f"{r}_{num}"].astype(float), d[f"{r}_{den}"].astype(float)
        pooled[r] = float(n.sum() / m.sum()) if m.sum() else float("nan")
        ok = m > 0
        macro[r] = float((n[ok] / m[ok]).mean()) if ok.any() else float("nan")
    return {"pooled_by_reviewer": pooled, "pooled": float(np.nanmean(list(pooled.values()))),
            "per_answer_mean": float(np.nanmean(list(macro.values())))}


def aggregate_reviews(df: pd.DataFrame, reviewers=("r1", "r2")) -> dict:
    """Score a filled review sheet (see scripts/generate_answers.py for columns).

    Quality criteria use answerable questions where the system produced an answer.
    Abstention uses every row and the system's own abstained flag vs the label.
    """
    d = df.copy()
    d["answerable"] = d["answerable"].map(to_bool)
    d["abstained"] = d["abstained"].map(to_bool)
    reviewers = [r for r in reviewers if f"{r}_correctness" in d.columns]
    ans = d[d.answerable & ~d.abstained]
    out = {"n_rows": int(len(d)), "n_answered_answerable": int(len(ans)), "reviewers": reviewers}

    for crit in ("correctness", "completeness"):
        cols = [f"{r}_{crit}" for r in reviewers]
        sub = ans.dropna(subset=cols)
        means = {r: float(sub[f"{r}_{crit}"].astype(float).mean()) if len(sub) else float("nan") for r in reviewers}
        entry = {"n": int(len(sub)), "mean_by_reviewer": means,
                 "mean": float(np.nanmean(list(means.values()))) if means else float("nan")}
        if len(reviewers) >= 2 and len(sub):
            a, b = sub[cols[0]].astype(int), sub[cols[1]].astype(int)
            entry["exact_agreement"] = float((a == b).mean())
            entry["weighted_kappa"] = weighted_kappa(a, b)
        out[crit] = entry

    for name, num, den in (("faithfulness", "supported", "claims"),
                           ("citation_correctness", "correct_citations", "citations")):
        cols = [f"{r}_{c}" for r in reviewers for c in (num, den)]
        sub = ans.dropna(subset=cols)
        out[name] = {"n": int(len(sub)), **(_ratio_stats(sub, reviewers, num, den) if len(sub) and reviewers else {})}

    un, an = d[~d.answerable], d[d.answerable]
    tp, fn = int(un.abstained.sum()), int((~un.abstained).sum())
    fp, tn = int(an.abstained.sum()), int((~an.abstained).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    out["abstention"] = {
        "accuracy": float((tp + tn) / len(d)) if len(d) else float("nan"),
        "correct_abstentions": tp, "missed_abstentions_(answered_unanswerable)": fn,
        "false_abstentions_(abstained_answerable)": fp, "correct_answers": tn,
        "precision": prec, "recall": rec,
        "f1": float(2 * prec * rec / (prec + rec)) if tp else 0.0 if (tp + fp + fn) else float("nan")}
    return out