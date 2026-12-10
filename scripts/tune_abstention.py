"""Stage 7: choose the abstention threshold tau from the top cross-encoder score.

    python scripts/tune_abstention.py --split dev     # tune tau on dev, save results/abstention.json
    python scripts/tune_abstention.py --split test    # evaluate the frozen tau (no tuning)

Uses the retrieval configuration in results/selection.json. Answerable and unanswerable questions
are both needed; with no unanswerable questions in the split, tau cannot be tuned.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import abstention_metrics, best_threshold
from policylens.pipeline import build_retrievers, load_data, load_selection
from policylens.retrievers import CrossEncoderReranker
from policylens.schemas import load_questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "val", "test"])
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    a = ap.parse_args()

    res = Path(a.results)
    sel = load_selection(res)
    _, all_chunks = load_data(a.processed)
    chunks = all_chunks[sel["strategy"]]
    retr = build_retrievers(chunks, cache_dir=Path(a.processed) / "emb_cache")[sel["method"]]
    reranker = CrossEncoderReranker(chunks)
    qs = [q for q in load_questions(a.questions) if q.split == a.split]
    labels = [int(q.answerable) for q in qs]
    if len(set(labels)) < 2 and a.split == "dev":
        sys.exit("Need both answerable and unanswerable questions in the dev split to tune tau.")

    scores = []
    for q in qs:
        top = reranker.rerank(q.text, retr.search(q.text, config.DEPTH), top_k=1)
        scores.append(top[0].score if top else -1e9)

    if a.split == "dev":
        tau = best_threshold(scores, labels)
        (res / "abstention.json").write_text(json.dumps({"tau": tau, "tuned_on": "dev",
                                                         "config": sel["config"]}, indent=2))
        print(f"tau = {tau:.3f} (saved to {res / 'abstention.json'})")
    else:
        p = res / "abstention.json"
        if not p.exists():
            sys.exit("Run with --split dev first to tune tau.")
        tau = json.loads(p.read_text())["tau"]
    for k, v in abstention_metrics(scores, labels, tau).items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()