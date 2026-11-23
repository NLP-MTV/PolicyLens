"""Stage 5: build both chunk sets from the processed corpus."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.chunking import fixed_chunks, get_tokenizer, structure_chunks
from policylens.schemas import load_documents, load_provisions, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--whitespace-tokens", action="store_true",
                    help="use whitespace tokens instead of the MiniLM tokenizer (offline)")
    a = ap.parse_args()
    d = Path(a.processed)

    tok = None if a.whitespace_tokens else get_tokenizer()
    docs = load_documents(d / "documents.jsonl")
    provs = load_provisions(d / "provisions.jsonl")
    fulltexts = {doc.document_id: (d / "fulltext" / f"{doc.document_id}.txt").read_text(encoding="utf-8")
                 for doc in docs}

    s = structure_chunks(provs, tok)
    f = fixed_chunks(docs, fulltexts, tok)
    write_jsonl(d / "chunks_structure.jsonl", s)
    write_jsonl(d / "chunks_fixed.jsonl", f)
    split = sum(1 for c in s if "#" in c.chunk_id)
    print(f"structure: {len(s)} chunks ({split} sub-chunks from over-long provisions)")
    print(f"fixed:     {len(f)} chunks ({config.CHUNK_TOKENS} tokens, overlap {config.CHUNK_OVERLAP})")


if __name__ == "__main__":
    main()