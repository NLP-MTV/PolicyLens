"""Diagnostic: show what your chunks and retriever hits look like and how PolicyLens maps them.

    python scripts/inspect_chunks.py
    python scripts/inspect_chunks.py --question "What does Section 7(d) of RA 6713 prohibit?"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.pipeline import build_retrievers, load_data
from policylens.service import _fields, chunk_to_passage, hits_to_passages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="Can a government employee accept gifts from someone doing business with their office?")
    ap.add_argument("--processed", default=str(config.PROCESSED))
    a = ap.parse_args()

    _, all_chunks = load_data(a.processed)
    for strat, chunks in all_chunks.items():
        print(f"\n=== strategy '{strat}': {len(chunks)} chunks, type {type(chunks[0]).__name__} ===")
        for k, v in _fields(chunks[0]).items():
            print(f"  {k:<22} {type(v).__name__:<8} {str(v)[:80]!r}")

    strat = "structure" if "structure" in all_chunks else next(iter(all_chunks))
    chunks = all_chunks[strat]
    ret = build_retrievers(chunks, cache_dir=Path(a.processed) / "emb_cache")
    hits = ret["bm25"].search(a.question, config.DEPTH)
    print(f"\n=== raw search() output ({strat}/bm25): {type(hits).__name__} of {len(hits)} ===")
    for h in hits[:3]:
        print("  ", type(h).__name__, str(h)[:120])
    print("\n=== mapped passages (top 3) ===")
    for p in hits_to_passages(hits[:3], chunks):
        print(f"  [{p.rank}] citation={p.citation!r} provision_id={p.provision_id!r} chunk_id={p.chunk_id!r}")
        print(f"      document_title={p.document_title!r} section_label={p.section_label!r}")
        print(f"      label={p.label!r}")
        print(f"      text={p.text[:90]!r}")


if __name__ == "__main__":
    main()