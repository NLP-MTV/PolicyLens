"""Download the raw source files listed in data/documents.csv (only the DOWNLOAD step).

For every row with a source_url whose file is not yet in data/raw/, fetch it politely and save it.
Extraction and segmentation are done afterwards by scripts/build_corpus.py (not here).

Usage:
    python scripts/download_sources.py            # download missing files
    python scripts/download_sources.py --dry-run  # show what would be downloaded
    python scripts/download_sources.py --force    # re-download everything

Notes
- Prefer official sources (SC E-Library, Official Gazette, GPPB, COA, DBM). Check each site's terms.
- If a site blocks scripts or the download fails, save the file manually from your browser into
  data/raw/ using the filename given in documents.csv. That is fine.
- A downloaded file is NOT verified. Check it against the official copy (see provisions_review.csv).
"""
import argparse
import csv
import sys
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config

HEADERS = {"User-Agent": "PolicyLens-academic-project (UP Visayas; contact: your-email@up.edu.ph)"}
MIN_BYTES = 2_000


def allowed_by_robots(url: str, cache: dict) -> bool:
    root = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    if root not in cache:
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(root + "/robots.txt")
        try:
            rp.read()
        except Exception:
            rp = None                      # robots.txt unreachable: do not block
        cache[root] = rp
    rp = cache[root]
    return True if rp is None else rp.can_fetch(HEADERS["User-Agent"], url)


def guess_ext(url: str, content_type: str) -> str:
    ct = content_type.lower()
    if "pdf" in ct or urlparse(url).path.lower().endswith(".pdf"):
        return ".pdf"
    return ".html"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(config.DATA / "documents.csv"))
    ap.add_argument("--raw", default=str(config.RAW))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    a = ap.parse_args()

    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    with open(a.meta, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    todo = []
    for r in rows:
        url = (r.get("source_url") or "").strip()
        fn = (r.get("filename") or "").strip()
        if not url:
            print(f"[skip] {r['document_id']}: no source_url (add the file manually)")
            continue
        if fn and (raw / fn).exists() and not a.force:
            print(f"[have] {r['document_id']}: {fn}")
            continue
        todo.append(r)

    if a.dry_run:
        for r in todo:
            print(f"[would download] {r['document_id']}  {r['source_url']}")
        return
    if not todo:
        print("Nothing to download.")
        return

    import requests
    robots, failures, changed = {}, [], False
    for r in todo:
        doc_id, url = r["document_id"], r["source_url"].strip()
        try:
            if not allowed_by_robots(url, robots):
                raise RuntimeError("disallowed by robots.txt: download it manually in your browser")
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            if "html" not in ctype.lower() and "pdf" not in ctype.lower():
                raise RuntimeError(f"unexpected content type: {ctype or 'unknown'}")
            if len(resp.content) < MIN_BYTES:
                raise RuntimeError(f"file too small ({len(resp.content)} bytes): likely an error page")
            fn = (r.get("filename") or "").strip() or f"{doc_id}{guess_ext(url, ctype)}"
            if not (r.get("filename") or "").strip():
                r["filename"], changed = fn, True
            (raw / fn).write_bytes(resp.content)
            print(f"[ok]   {doc_id}: {fn} ({len(resp.content):,} bytes)")
        except Exception as e:
            failures.append((doc_id, str(e)))
            print(f"[FAIL] {doc_id}: {e}")
        time.sleep(a.delay)

    if changed:
        with open(a.meta, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print("Filled missing filenames in documents.csv")
    print(f"\n{len(todo) - len(failures)} downloaded, {len(failures)} failed.")
    if failures:
        print("For failures: save the file manually into data/raw/ with the filename in documents.csv.")
    print("Next: python scripts/build_corpus.py, then verify provisions_review.csv against the official copy.")


if __name__ == "__main__":
    main()