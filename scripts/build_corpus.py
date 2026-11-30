"""Stages 1-2: documents.csv + raw files -> documents.jsonl, fulltext/*.txt, provisions.jsonl,
and a review CSV for the manual verification step.

documents.csv columns: document_id,title,document_number,issuing_agency,document_type,
publication_date,source_url,retrieval_date,version_status,filename
"""
import argparse
import csv
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.ingest import build_fulltext, extract, remove_repeated_lines
from policylens.schemas import Document, write_jsonl
from policylens.segment import segment_document

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(config.DATA / "documents.csv"))
    ap.add_argument("--raw", default=str(config.RAW))
    ap.add_argument("--out", default=str(config.PROCESSED))
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    raw = Path(a.raw)
    docs, provisions, review = [], [], []
    fulltexts = {} # Keep each document's text until the provision ID check passes.

    with open(a.meta, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("The corpus manifest contains no documents.")

    # Check every selected source before writing any output.
    missing = []
    for row in rows:
        path = raw / row["filename"]
        if not path.is_file():
            missing.append(f"{row['document_id']}: {path}")

    if missing:
        raise FileNotFoundError(
            "Missing corpus source files:\n" + "\n".join(missing)
        )

    for row in rows:
        doc = Document(**{k: row.get(k, "") for k in Document.__dataclass_fields__})
        path = raw / row["filename"] # builds the path to the source file for the document the loop is currently processing
        pages, ocr_pages, has_pages = extract(path, ocr=not a.no_ocr)
        pages = remove_repeated_lines(pages)
        text, offsets = build_fulltext(pages, has_pages)
        fulltexts[doc.document_id] = text
        provs = segment_document(doc, text, offsets)
                
        # Every document selected for this build must contribute evidence.
        if not provs:
            raise ValueError(
                f"{doc.document_id}: extracted zero provisions from {path.name}. "
                "Check the source text, OCR, and section headings before rebuilding."
            )
        docs.append(doc)
        provisions.extend(provs)
        ocr_note = f", OCR pages: {ocr_pages}" if ocr_pages else ""
        print(f"{doc.document_id}: {len(text):,} chars, {len(provs)} provisions{ocr_note}")
        for p in provs:
            review.append({"provision_id": p.provision_id, "document_id": p.document_id,
                           "section": p.section, "subsection": p.subsection or "",
                           "heading": p.heading, "page": p.page_number or "",
                           "text_start": p.text[:160].replace("\n", " "),
                           "verified": "", "corrections": ""})

    # Count IDs across every document in the corpus.
    id_counts = Counter(p.provision_id for p in provisions)

    # Collect IDs that occur more than once.
    duplicates = {
        provision_id: count
        for provision_id, count in id_counts.items()
        if count > 1
    }

    # Stop instead of saving a corpus with ambiguous provision references.
    if duplicates:
        details = "\n".join(
            f"  {provision_id}: {count} records"
            for provision_id, count in sorted(duplicates.items())
        )
        raise ValueError(
            "Duplicate provision IDs found. Fix the ID generation before saving "
            "the corpus:\n" + details
        )

    # All provision IDs passed validation. Save the matching source text.
    (out / "fulltext").mkdir(parents=True, exist_ok=True)
    for document_id, text in fulltexts.items():
        (out / "fulltext" / f"{document_id}.txt").write_text(text, encoding="utf-8")

    write_jsonl(out / "documents.jsonl", docs)
    write_jsonl(out / "provisions.jsonl", provisions)
    with open(out / "provisions_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(review[0]) if review else ["provision_id"])
        w.writeheader()
        w.writerows(review)
    print(f"\n{len(docs)} documents, {len(provisions)} provisions -> {out}")
    print("Next: open provisions_review.csv, check every row against the official copy, "
          "fix extraction errors, and record exclusions.")


if __name__ == "__main__":
    main()