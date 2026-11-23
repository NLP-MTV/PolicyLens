"""Quick prototype: ask a question, see the top provisions with citations.
No annotations needed. Also useful for finding provision_ids while writing questions.

    python scripts/search_demo.py "Can a public employee accept gifts?"
    python scripts/search_demo.py --interactive --method hybrid --rerank
    python scripts/search_demo.py "..." --method bm25        # offline: no model download
"""
import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.pipeline import load_data
from policylens.retrievers import BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRetriever


def show(query, retriever, chunks, reranker, k):
    hits = retriever.search(query, config.DEPTH)
    if reranker:
        hits = reranker.rerank(query, hits, top_k=k)
    print(f"\nQ: {query}\n" + "-" * 78)
    if not hits:
        print("No results.")
    for rank, h in enumerate(hits[:k], 1):
        c = chunks[h.idx]
        page = f", p.{c.page_number}" if c.page_number else ""
        print(f"{rank}. [{h.score:.3f}] {c.label}{page}   (id: {c.chunk_id})")
        snippet = " ".join(c.text.split())[:350] + ("..." if len(c.text) > 350 else "")
        print(textwrap.fill(snippet, 78, initial_indent="   ", subsequent_indent="   "))
        if c.source_url:
            print(f"   source: {c.source_url}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--strategy", default="structure", choices=["structure", "fixed"])
    ap.add_argument("--rerank", action="store_true", help="cross-encoder reranking of the top 20")
    ap.add_argument("-k", type=int, default=config.TOP_K)
    ap.add_argument("--processed", default=str(config.PROCESSED))
    a = ap.parse_args()
    if not a.query and not a.interactive:
        ap.error("give a query or use --interactive")

    _, all_chunks = load_data(a.processed)
    if a.strategy not in all_chunks:
        sys.exit(f"No chunks_{a.strategy}.jsonl in {a.processed}; run scripts/build_chunks.py first.")
    chunks = all_chunks[a.strategy]
    print(f"{len(chunks)} passages loaded ({a.strategy}); method={a.method}"
          f"{' + rerank' if a.rerank else ''}")

    bm25 = BM25Retriever(chunks)
    if a.method == "bm25":
        retriever = bm25
    else:
        dense = DenseRetriever(chunks, cache_dir=Path(a.processed) / "emb_cache")
        retriever = dense if a.method == "dense" else HybridRetriever(bm25, dense)
    reranker = CrossEncoderReranker(chunks) if a.rerank else None

    if a.query:
        show(a.query, retriever, chunks, reranker, a.k)
    while a.interactive:
        try:
            q = input("question (blank to quit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        show(q, retriever, chunks, reranker, a.k)


if __name__ == "__main__":
    main()