"""Stages 1-2: documents.csv + raw files -> documents.jsonl, fulltext/*.txt, provisions.jsonl,
and a review CSV for the manual verification step.

documents.csv columns: document_id,title,document_number,issuing_agency,document_type,
publication_date,source_url,retrieval_date,version_status,filename
"""
import argparse
import csv
import sys
from pathlib import Path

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
    (out / "fulltext").mkdir(parents=True, exist_ok=True)
    docs, provisions, review = [], [], []

    with open(a.meta, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        doc = Document(**{k: row.get(k, "") for k in Document.__dataclass_fields__})
        path = Path(a.raw) / row["filename"]
        if not path.exists():
            print(f"[skip] {doc.document_id}: file not found: {path}")
            continue
        pages, ocr_pages, has_pages = extract(path, ocr=not a.no_ocr)
        pages = remove_repeated_lines(pages)
        text, offsets = build_fulltext(pages, has_pages)
        (out / "fulltext" / f"{doc.document_id}.txt").write_text(text, encoding="utf-8")
        provs = segment_document(doc, text, offsets)
        docs.append(doc)
        provisions.extend(provs)
        flag = "" if provs else "  <-- NO PROVISIONS FOUND: check headings / OCR"
        ocr_note = f", OCR pages: {ocr_pages}" if ocr_pages else ""
        print(f"{doc.document_id}: {len(text):,} chars, {len(provs)} provisions{ocr_note}{flag}")
        for p in provs:
            review.append({"provision_id": p.provision_id, "document_id": p.document_id,
                           "section": p.section, "subsection": p.subsection or "",
                           "heading": p.heading, "page": p.page_number or "",
                           "text_start": p.text[:160].replace("\n", " "),
                           "verified": "", "corrections": ""})

    ids = [p.provision_id for p in provisions]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        print(f"[warning] duplicate provision ids (check numbering/versions): {sorted(dupes)[:10]}")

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