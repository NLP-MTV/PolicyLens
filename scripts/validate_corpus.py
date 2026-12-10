"""create a targeted provision review queue without changing corpus records.

Reads the provisions, full text, and review CSV.
Writes two new CSV reports under corpus/validation_reports
No rewrites for the source corpus or provisions_review.csv.

provisions are reviewed and frozen first
then chunks are generated afterwards from the frozen provisions.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from policylens import config

REVIEW_FIELDS = [
    "provision_id", "document_id", "section", "subsection", "heading", "page",
    "text_start", "verified", "corrections",
]
OCR_PATTERN = re.compile(
    r"\uFFFD|\u00EF\u00BF\u00BD|\u00C3[\u0080-\u00BF]|\u00C2(?=\w)|"
    r"\b(?:govenrment|govenrnment|govenment|goverrunment|commision)\b",
    re.IGNORECASE,
)
RULE_HEADING_PATTERN = re.compile(r"(?im)^\s*RULE\s+[IVXLCDM]+\s*$")
SECTION_HEADING_PATTERN = re.compile(r"(?im)^\s*(?:SECTION|SEC\.)\s+\d+[A-Z]?\s*[.:]")
CSC_TOC_MARKER_PATTERN = re.compile(
    r"(?im)^\s*(?:RULE\s+[IVXLCDM]+|SECTION\s+\d+[A-Z]?)\b"
)
# Matches plain numeric section values such as "4", "4A", "Section 4", "Sec. 4."
SECTION_NUMBER_PATTERN = re.compile(
    r"^\s*(?:SECTION|SEC\.?)?\s*(\d+)\s*[A-Z]?\s*[.:]?\s*$", re.IGNORECASE
)

PRIORITY = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
HIGH_FLAGS = {
    "MISSING_REVIEW_ROW", "DUPLICATE_REVIEW_ROW", "MISSING_PROVISION_ID",
    "DUPLICATE_PROVISION_ID", "EMPTY_TEXT", "SUSPICIOUS_OCR",
    "PDF_PAGE_MISSING", "CSC_TOC_OR_MERGED_CONTENT_SUSPECT",
    "POSSIBLE_MERGED_BOUNDARY", "SECTION_GAP",
}
MEDIUM_FLAGS = {
    "VERY_SHORT_TEXT", "DUPLICATE_TEXT", "VERY_LONG_TEXT",
    "SECTION_NUMBER_RESET", "START_NOT_AT_1",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
    return records


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    if not path.exists():
        return [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def page_sort_key(value) -> tuple[int, int, str]:
    """Sort numeric pages numerically (2 before 10); blank or non-numeric pages last."""
    text = str(value).strip() if value is not None else ""
    if text.isdigit():
        return (0, int(text), "")
    return (1, 0, text)


def section_number(value) -> int | None:
    match = SECTION_NUMBER_PATTERN.match(str(value or ""))
    return int(match.group(1)) if match else None


def find_section_issues(provisions: list[dict]) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Check top-level section numbering per document, assuming provisions.jsonl
    lists provisions in document order.

    Only plain numeric section values are checked (for example "4", "4A", "Section 4").
    Values such as "Rule I" are skipped. Repeated numbers (subsections or split
    provisions) are ignored.

    - SECTION_GAP:          numbering jumps forward (4 -> 6), so a section may be missing
    - SECTION_NUMBER_RESET: numbering goes backward (often legitimate in IRRs with
                            Rules or Articles that restart numbering)
    - START_NOT_AT_1:       first numbered section in the document is not 1
    """
    issues: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    last_number: dict[str, int] = {}
    last_container: dict[str, str] = {}
    for provision in provisions:
        document_id = str(provision.get("document_id", ""))
        number = section_number(provision.get("section"))
        if number is None:
            continue
        key = (document_id, str(provision.get("provision_id", "")))
        # Rule/Article part of the ID: DOC_ART2_RULE3_SEC4_A -> DOC_ART2_RULE3
        container = key[1].split("_SEC")[0]
        previous = last_number.get(document_id)
        if previous is None:
            if number != 1:
                issues[key].append(("START_NOT_AT_1", f"first numbered section is {number}"))
        elif number == previous:
            continue
        elif number > previous + 1:
            issues[key].append(("SECTION_GAP", f"section {previous} -> {number}"))
        elif number < previous:
            # Numbering restarting in a new Rule/Article is normal; only flag it inside one.
            if container == last_container.get(document_id):
                issues[key].append(("SECTION_NUMBER_RESET", f"section {previous} -> {number}"))
        last_number[document_id] = number
        last_container[document_id] = container
    return issues


def write_csv(path: Path, fields: list[str], rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Report already exists: {path}. Pass --overwrite to replace reports.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=config.ROOT / "corpus")
    parser.add_argument("--meta", type=Path, default=config.DATA / "documents.csv")
    parser.add_argument("--raw", type=Path, default=config.RAW)
    parser.add_argument("--review", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--short-chars", type=int, default=50,
                        help="flag provision text shorter than this many characters")
    parser.add_argument("--long-words", type=int, default=1500,
                        help="flag provision text longer than this many whitespace-delimited words")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the two generated report files if they already exist")
    args = parser.parse_args()

    processed = args.processed
    raw_dir = args.raw
    review_path = args.review or processed / "provisions_review.csv"
    out_dir = args.out_dir or processed / "validation_reports"

    with args.meta.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    manifest_by_id = {row["document_id"]: row for row in manifest_rows}

    documents = read_jsonl(processed / "documents.jsonl")
    provisions = read_jsonl(processed / "provisions.jsonl")
    review_fields, review_rows = read_csv(review_path)
    review_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in review_rows:
        review_by_key[(row.get("document_id", ""), row.get("provision_id", ""))].append(row)

    document_id_counts = Counter(record.get("document_id", "") for record in documents)
    provision_id_counts = Counter(record.get("provision_id", "") for record in provisions)
    normalized_text_counts = Counter(
        normalized_text(str(record.get("text", "")))
        for record in provisions
        if normalized_text(str(record.get("text", "")))
    )
    section_issues = find_section_issues(provisions)

    queue: list[dict] = []
    flags_by_doc: dict[str, Counter] = defaultdict(Counter)
    flagged_by_doc: Counter = Counter()
    provision_rows_by_doc: Counter = Counter()
    pending_by_doc: Counter = Counter()

    for provision in provisions:
        document_id = str(provision.get("document_id", ""))
        provision_id = str(provision.get("provision_id", ""))
        text = str(provision.get("text", "") or "")
        clean_text = normalized_text(text)
        word_count = len(text.split())
        flags: set[str] = set()
        details: list[str] = []
        priority = "LOW"
        review_matches = review_by_key.get((document_id, provision_id), [])

        provision_rows_by_doc[document_id] += 1
        if not review_matches:
            flags.add("MISSING_REVIEW_ROW")
        elif len(review_matches) > 1:
            flags.add("DUPLICATE_REVIEW_ROW")
        else:
            verified = str(review_matches[0].get("verified", "")).strip().casefold()
            if verified not in {"yes", "pass", "verified"}:
                pending_by_doc[document_id] += 1

        if not provision_id:
            flags.add("MISSING_PROVISION_ID")
        elif provision_id_counts[provision_id] > 1:
            flags.add("DUPLICATE_PROVISION_ID")
        if not text.strip():
            flags.add("EMPTY_TEXT")
        elif (len(text.strip()) < args.short_chars
              and provision.get("level") not in {"subsection", "paragraph"}):
            flags.add("VERY_SHORT_TEXT")
        if word_count > args.long_words:
            flags.add("VERY_LONG_TEXT")
        if OCR_PATTERN.search(text):
            flags.add("SUSPICIOUS_OCR")
        if clean_text and normalized_text_counts[clean_text] > 1:
            flags.add("DUPLICATE_TEXT")

        manifest = manifest_by_id.get(document_id, {})
        filename = str(manifest.get("filename", ""))
        if Path(filename).suffix.casefold() == ".pdf" and provision.get("page_number") is None:
            flags.add("PDF_PAGE_MISSING")

        if document_id == "CSC2025_RACCS":
            toc_markers = len(CSC_TOC_MARKER_PATTERN.findall(text))
            if toc_markers >= 8:
                flags.add("CSC_TOC_OR_MERGED_CONTENT_SUSPECT")

        if RULE_HEADING_PATTERN.search(text) or len(SECTION_HEADING_PATTERN.findall(text)) >= 3:
            flags.add("POSSIBLE_MERGED_BOUNDARY")

        for flag, detail in section_issues.get((document_id, provision_id), []):
            flags.add(flag)
            details.append(f"{flag}: {detail}")

        if not flags:
            continue

        if flags & HIGH_FLAGS:
            priority = "HIGH"
        elif flags & MEDIUM_FLAGS:
            priority = "MEDIUM"

        base = dict(review_matches[0]) if review_matches else {
            field: "" for field in (review_fields or REVIEW_FIELDS)
        }
        base.update({
            "provision_id": provision_id,
            "document_id": document_id,
            "section": provision.get("section", ""),
            "subsection": provision.get("subsection") or "",
            "heading": provision.get("heading", ""),
            "page": provision.get("page_number") or "",
            "text_start": text[:240].replace("\n", " "),
            "review_priority": priority,
            "review_flags": ";".join(sorted(flags)),
            "flag_details": " | ".join(details),
            "word_count": word_count,
            "char_count": len(text),
        })
        queue.append(base)
        flagged_by_doc[document_id] += 1
        for flag in flags:
            flags_by_doc[document_id][flag] += 1

    queue_fields = list(dict.fromkeys(
        (review_fields or REVIEW_FIELDS) +
        ["review_priority", "review_flags", "flag_details", "word_count", "char_count"]
    ))
    queue.sort(key=lambda row: (
        PRIORITY.get(row.get("review_priority", "LOW"), 9),
        row.get("document_id", ""),
        page_sort_key(row.get("page")),
        row.get("provision_id", ""),
    ))

    document_report: list[dict] = []
    for document_id in sorted(set(document_id_counts) | set(manifest_by_id)):
        manifest = manifest_by_id.get(document_id, {})
        fulltext_path = processed / "fulltext" / f"{document_id}.txt"
        raw_path = raw_dir / str(manifest.get("filename", "")) if manifest.get("filename") else None
        warnings = []
        if document_id not in document_id_counts:
            warnings.append("MISSING_DOCUMENT_RECORD")
        if not fulltext_path.is_file():
            warnings.append("MISSING_FULLTEXT")
        if raw_path and not raw_path.is_file():
            warnings.append("MISSING_RAW_SOURCE")
        if provision_rows_by_doc[document_id] == 0:
            warnings.append("NO_PROVISIONS")
        if document_id_counts[document_id] > 1:
            warnings.append("DUPLICATE_DOCUMENT_ID")

        document_report.append({
            "document_id": document_id,
            "title": manifest.get("title", ""),
            "source_filename": manifest.get("filename", ""),
            "document_records": document_id_counts[document_id],
            "provisions": provision_rows_by_doc[document_id],
            "fulltext_chars": len(fulltext_path.read_text(encoding="utf-8")) if fulltext_path.is_file() else 0,
            "pending_review_rows": pending_by_doc[document_id],
            "flagged_provisions": flagged_by_doc[document_id],
            "flag_counts": ";".join(f"{flag}:{count}" for flag, count in sorted(flags_by_doc[document_id].items())),
            "document_warnings": ";".join(warnings),
        })

    queue_path = out_dir / "provision_review_queue.csv"
    summary_path = out_dir / "document_validation_summary.csv"
    write_csv(queue_path, queue_fields, queue, args.overwrite)
    write_csv(summary_path, [
        "document_id", "title", "source_filename", "document_records", "provisions",
        "fulltext_chars", "pending_review_rows", "flagged_provisions",
        "flag_counts", "document_warnings",
    ], document_report, args.overwrite)

    print(f"Flagged provisions: {len(queue)}")
    print(f"Document summary rows: {len(document_report)}")
    print(f"Review queue: {queue_path}")
    print(f"Document summary: {summary_path}")


if __name__ == "__main__":
    main()