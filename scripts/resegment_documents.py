"""
re-segment selected documents in place
every other document is left alone

Use if segment.py/ingest.py and some
documents need to be re-parsed or when some raw source files are not available.

changes:
  - provisions.jsonl:        records of the selected documents are replaced
  - provisions_review.csv:   rows of the selected documents are replaced; `verified` and
                             `corrections` are carried over for provisions whose ID and
                             text start are unchanged

fulltext/<id>.txt is only written if it does not exist yet (or with --update-fulltext).
Backups of provisions.jsonl and provisions_review.csv are written next to the originals.

Run from the repo root, for example:
    python -m scripts.resegment_documents --doc OMB_AO1_2026 --dry-run
    python -m scripts.resegment_documents --doc OMB_AO1_2026 COA2024_002
"""
import argparse
import csv
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policylens import config
from policylens.ingest import build_fulltext, extract, remove_repeated_lines
from policylens.schemas import Document, load_provisions, write_jsonl
from policylens.segment import segment_document
import hashlib
import pickle

from policylens import ingest

EXTRACT_CACHE = config.ROOT / "corpus" / ".extract_cache"


def cached_extract(src, ocr: bool):
    """extract() with an on-disk cache. Key = PDF bytes + ingest.py bytes + OCR setting,
    so the cache is reused only when neither the file nor the extraction code has changed."""
    key = hashlib.sha1()
    key.update(Path(src).read_bytes())
    key.update(Path(ingest.__file__).read_bytes())
    key.update(str(ocr).encode())
    path = EXTRACT_CACHE / f"{key.hexdigest()}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = ingest.extract(src, ocr=ocr)
    EXTRACT_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result

REVIEW_FIELDS = [
    "provision_id", "document_id", "section", "subsection", "heading", "page",
    "text_start", "verified", "corrections",
]


def backup(path: Path, stamp: str) -> None:
    if path.exists():
        dest = path.with_name(f"{path.stem}.backup-{stamp}{path.suffix}")
        shutil.copy2(path, dest)
        print(f"Backup: {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", nargs="+", required=True, help="document_id(s) to re-segment")
    ap.add_argument("--meta", default=str(config.DATA / "documents.csv"))
    ap.add_argument("--raw", default=str(config.RAW))
    ap.add_argument("--processed", default=str(config.ROOT / "corpus"))
    ap.add_argument("--use-fulltext", action="store_true",
                    help="segment the saved fulltext even if the raw file exists (page numbers will be empty)")
    ap.add_argument("--update-fulltext", action="store_true",
                    help="overwrite fulltext/<id>.txt when the text was rebuilt from the raw file")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="show what would change; write nothing")
    ap.add_argument("--verbose", action="store_true", help="list sample IDs that were removed/added")
    ap.add_argument("--dump", help="write the NEW provisions of the selected documents to this JSONL file "
                                   "(works with --dry-run; used for comparing old and new parses)")
    a = ap.parse_args()

    raw, processed = Path(a.raw), Path(a.processed)
    prov_path = processed / "provisions.jsonl"
    review_path = processed / "provisions_review.csv"
    fulltext_dir = processed / "fulltext"

    with open(a.meta, newline="", encoding="utf-8") as f:
        by_id = {r["document_id"]: r for r in csv.DictReader(f)}
    unknown = [d for d in a.doc if d not in by_id]
    if unknown:
        raise SystemExit(f"Not in the manifest: {', '.join(unknown)}")

    existing = load_provisions(prov_path)
    new_by_doc: dict[str, list] = {}
    texts: dict[str, tuple[str, str]] = {}

    for doc_id in a.doc:
        row = by_id[doc_id]
        document = Document(**{k: row.get(k, "") for k in Document.__dataclass_fields__})
        src = raw / row["filename"]
        ft = fulltext_dir / f"{doc_id}.txt"

        if src.is_file() and not a.use_fulltext:
            pages, _ocr_pages, has_pages = cached_extract(src, ocr=not a.no_ocr)
            text, offsets = build_fulltext(remove_repeated_lines(pages), has_pages)
            origin = "raw"
        elif ft.is_file():
            text, offsets, origin = ft.read_text(encoding="utf-8"), [(0, None)], "fulltext"
            print(f"[note] {doc_id}: using saved fulltext; page numbers will be empty.")
        else:
            print(f"[skip] {doc_id}: no raw file ({src}) and no fulltext ({ft})")
            continue

        provs = segment_document(document, text, offsets)
        if not provs:
            print(f"[skip] {doc_id}: zero provisions extracted")
            continue
        dups = sorted(i for i, c in Counter(p.provision_id for p in provs).items() if c > 1)
        if dups:
            print(f"[skip] {doc_id}: duplicate provision IDs: {', '.join(dups)}")
            continue

        old_ids = {p.provision_id for p in existing if p.document_id == doc_id}
        new_ids = {p.provision_id for p in provs}
        print(f"[{doc_id}] source={origin}: {len(old_ids)} -> {len(provs)} provisions; "
              f"{len(old_ids - new_ids)} IDs removed, {len(new_ids - old_ids)} IDs added")
        if a.verbose:
            for label, ids in (("removed", sorted(old_ids - new_ids)), ("added", sorted(new_ids - old_ids))):
                print(f"    {label}: " + ", ".join(ids[:15]) + (" ..." if len(ids) > 15 else ""))
        new_by_doc[doc_id] = provs
        texts[doc_id] = (text, origin)

    if not new_by_doc:
        raise SystemExit("Nothing to update.")

    # New IDs must not collide with IDs of documents that stay unchanged.
    other_ids = {p.provision_id for p in existing if p.document_id not in new_by_doc}
    for doc_id, provs in new_by_doc.items():
        clash = sorted({p.provision_id for p in provs} & other_ids)
        if clash:
            raise SystemExit(f"{doc_id}: IDs collide with other documents: {', '.join(clash[:10])}")

    if a.dump:
        write_jsonl(Path(a.dump), [p for provs in new_by_doc.values() for p in provs])
        print(f"New provisions written to {a.dump} (for comparison only)")

    if a.dry_run:
        print("\nDry run complete. No files changed.")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup(prov_path, stamp)
    backup(review_path, stamp)

    # provisions.jsonl: replace each selected document's block in place
    merged, inserted = [], set()
    for p in existing:
        if p.document_id in new_by_doc:
            if p.document_id not in inserted:
                merged.extend(new_by_doc[p.document_id])
                inserted.add(p.document_id)
        else:
            merged.append(p)
    for doc_id, provs in new_by_doc.items():
        if doc_id not in inserted:
            merged.extend(provs)
    write_jsonl(prov_path, merged)

    # provisions_review.csv: replace rows, carry over verified/corrections when unchanged
    fields, rows = REVIEW_FIELDS, []
    if review_path.exists():
        with open(review_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or REVIEW_FIELDS
            rows = list(reader)
    old = {(r["document_id"], r["provision_id"]): r for r in rows if r["document_id"] in new_by_doc}
    kept = [r for r in rows if r["document_id"] not in new_by_doc]

    new_rows, carried = [], 0
    for provs in new_by_doc.values():
        for p in provs:
            r = {k: "" for k in fields}
            r.update({
                "provision_id": p.provision_id, "document_id": p.document_id,
                "section": p.section, "subsection": p.subsection or "",
                "heading": p.heading, "page": p.page_number or "",
                "text_start": p.text[:160].replace("\n", " "),
            })
            prev = old.get((p.document_id, p.provision_id))
            if prev and prev.get("text_start") == r["text_start"]:
                r["verified"] = prev.get("verified", "")
                r["corrections"] = prev.get("corrections", "")
                carried += 1
            new_rows.append(r)

    with open(review_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept + new_rows)

    # fulltext: never overwrite unless asked
    fulltext_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, (text, origin) in texts.items():
        ft = fulltext_dir / f"{doc_id}.txt"
        if origin == "raw" and (a.update_fulltext or not ft.exists()):
            ft.write_text(text, encoding="utf-8")

    print(f"\nUpdated {len(new_by_doc)} document(s); {len(new_rows)} review rows written, "
          f"{carried} kept their verified/corrections.")
    print("Chunk files were not touched. Rerun scripts/build_review_queue.py --overwrite next.")


if __name__ == "__main__":
    main()