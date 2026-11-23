"""Stage 4 tuning on the DEVELOPMENT split only: BM25 (k1, b) and RRF k grids.
Prints the best settings by MRR@5 (Recall@5 breaks ties). Copy them into policylens/config.py."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.evaluate import evaluate
from policylens.pipeline import build_retrievers, load_data
from policylens.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from policylens.schemas import load_questions

K1_GRID, B_GRID, RRF_GRID = [0.9, 1.2, 1.5, 2.0], [0.5, 0.75, 0.9], [10, 30, 60]


def score(df):
    return (df["MRR@5"].mean(), df["R@5"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--strategy", default="structure", choices=["structure", "fixed"])
    a = ap.parse_args()

    by_id, all_chunks = load_data(a.processed)
    chunks = all_chunks[a.strategy]
    dev = [q for q in load_questions(a.questions) if q.split == "dev"]
    if not dev:
        sys.exit("No development questions; run scripts/make_splits.py first.")
    print(f"{len(dev)} dev questions, strategy={a.strategy}")

    results = []
    for k1, b in itertools.product(K1_GRID, B_GRID):
        r = BM25Retriever(chunks, k1=k1, b=b)
        df = evaluate("bm25", lambda q: r.search(q, config.DEPTH), chunks, dev, by_id)
        results.append(((k1, b), score(df)))
    best_bm25 = max(results, key=lambda x: x[1])
    print("\nBM25 grid (k1, b) -> (MRR@5, R@5)")
    for p, s in sorted(results, key=lambda x: x[1], reverse=True):
        print(f"  {p}: {s[0]:.3f}, {s[1]:.3f}")
    print(f"best BM25: k1={best_bm25[0][0]}, b={best_bm25[0][1]}")

    k1, b = best_bm25[0]
    bm25 = BM25Retriever(chunks, k1=k1, b=b)
    dense = DenseRetriever(chunks, cache_dir=config.PROCESSED / "emb_cache")
    res = []
    for k in RRF_GRID:
        h = HybridRetriever(bm25, dense, rrf_k=k)
        df = evaluate("hybrid", lambda q: h.search(q, config.DEPTH), chunks, dev, by_id)
        res.append((k, score(df)))
    print("\nRRF grid k -> (MRR@5, R@5)")
    for k, s in res:
        print(f"  {k}: {s[0]:.3f}, {s[1]:.3f}")
    print(f"best RRF k={max(res, key=lambda x: x[1])[0]}")


if __name__ == "__main__":
    main()