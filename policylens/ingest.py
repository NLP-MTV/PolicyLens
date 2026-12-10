"""Stage 2a: text extraction (HTML / PDF / TXT), OCR fallback, cleaning."""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path


PAGE_FOOTER = re.compile(r"(?im)^[ \t]*page\s+\d{1,4}\s+of\s+\d{1,4}\b[ \t]*")

HTML_CORRECTIONS = {
    "PD1445.html": [
        # printed "SEC. 18." between 12 and 14, and "SEC. 78." between 72 and 74
        (r"(SEC\.\s*)18(\.\s*The\s+National\s+Government\s+Audit\s+Office\b)", r"\g<1>13\2"),
        (r"(SEC\.\s*)78(\.\s*Credit\s+for\s+loss\s+occurring\s+in\s+transit\b)", r"\g<1>73\2"),
    ],
}

PDF_CORRECTIONS = {
    "RA12009.pdf": [   # printed "Sec. 19 Warehousing..." with no period after the number
        (r"(Sec\.\s*19)(\s+Warehousing\s+and\s+Inventory\s+System\.)", r"\1.\2"),
    ],
    "RA6713_IRR.pdf": [   # printed "Section 4, Every department..." with a comma
        (r"^([ \t]*Section\s+4),(\s+Every\s+department,?\s+office\b)", r"\1.\2"),
    ],
    
}

PAGE_MARKER = re.compile(r"(?im)^[ \t]*page\s+\d{1,4}\s+of\s+\d{1,4}\b[ \t]*")
def for_index(text: str) -> str:
    """Remove printed 'Page N of M' footers from text used for indexing only."""
    return PAGE_FOOTER.sub("", text)


def strip_page_markers(pages):
    """Remove printed 'Page N of M' running footers at the start of a line, keeping the rest of the line."""
    cleaned, removed = [], 0
    for n, text in pages:
        text, count = PAGE_MARKER.subn("", text)
        removed += count
        cleaned.append((n, text))
    if removed:
        print(f"[ingest] removed {removed} 'Page N of M' marker(s)")
    return cleaned

def _apply_corrections(name, pages, table):
    rules = table.get(name)
    if not rules:
        return pages
    pages = list(pages)
    for pattern, replacement in rules:
        total = 0
        for i, (n, text) in enumerate(pages):
            text, count = re.subn(pattern, replacement, text, flags=re.M)
            pages[i] = (n, text)
            total += count
        if total != 1:
            raise ValueError(f"{name}: correction {pattern!r} matched {total} times in total, expected 1")
    return pages

def extract_html(path) -> list[tuple[int, str]]:
    from bs4 import BeautifulSoup
    html = Path(path).read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    
    # Make decimal and lowercase-letter list labels visible in the extracted text.
    for ordered_list in soup.find_all("ol"):
        style = ordered_list.get("type", "1")
        if style not in {"1", "a"} or ordered_list.has_attr("reversed"):
            continue

        number = int(ordered_list.get("start", 1))

        # Count only this list's own items. Each nested list starts its own count.
        for item in ordered_list.find_all("li", recursive=False):
            number = int(item.get("value", number))

            if style == "1":
                label = str(number)
            else:
                # HTML letter numbering continues as z, aa, ab, ...
                label = ""
                value = number
                while value > 0:
                    value, remainder = divmod(value - 1, 26)
                    label = chr(ord("a") + remainder) + label

            number += 1
            if not label:
                continue

            # Put the label on the same line as the item's first words.
            # A separate text node would make get_text("\n") insert a newline.
            first_text = next(
                (s for s in item.stripped_strings), None
            )
            if first_text is None or first_text.startswith(f"({label})"):
                continue

            for node in item.find_all(string=True):
                if node.find_parent("li") is item and node.strip():
                    node.replace_with(f"({label}) {node.lstrip()}")
                    break
    return [(1, soup.get_text("\n"))]      # HTML has no pages; page numbers stay None downstream


def _ocr_page(page) -> str:
    import pytesseract
    from PIL import Image
    pix = page.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    text = pytesseract.image_to_string(img)

    # A stack of decimal numbers on separate lines can mean OCR read the
    # number column separately from its titles. Retry that page as one block.
    stacked = re.search(
        r"(?m)^[ \t]*(\d+(?:\.\d+)+)\.?[ \t]*\n[ \t\n]*"
        r"^[ \t]*(\d+(?:\.\d+)+)\.?[ \t]*$",
        text,
    )

    if stacked:
        candidate = pytesseract.image_to_string(img, config="--psm 6")

        # Keep the existing check for detached numbers that OCR read correctly.
        if all(
            re.search(rf"(?m)^[ \t]*{re.escape(n)}\.?[ \t]+[A-Za-z]", candidate)
            for n in stacked.groups()
        ):
            return candidate

        # A detached number can itself be misread. Accept the retry if it
        # reconnects at least two distinct standalone titles to decimal numbers.
        original_lines = {line.strip() for line in text.splitlines()}
        numbered_titles = re.findall(
            r"(?m)^[ \t]*\d+(?:\.\d+)+\.?[ \t]+([A-Za-z][^\n]*)$",
            candidate,
        )
        rejoined_titles = {
            title.strip() for title in numbered_titles
            if title.strip() in original_lines
        }
        if len(rejoined_titles) >= 2:
            return candidate
    
    # OCR can also detach a single number and put it at the top of the page.
    leading = re.match(r"\s*(\d+(?:\.\d+)+)\.?[ \t]*\r?\n", text)
    if leading and not stacked:
        candidate = pytesseract.image_to_string(img, config="--psm 6")

        # Accept the retry only if it reconnects that number to title text
        # that was already present as a standalone line in the original OCR.
        number = re.escape(leading.group(1))
        heading = re.search(
            rf"(?m)^[ \t]*{number}\.?[ \t]+([A-Za-z][^\n]*)$",
            candidate,
        )
        if heading:
            title = heading.group(1).strip()
            original_lines = {line.strip() for line in text.splitlines()}
            if title in original_lines:
                return candidate

    # Some circulars have whole-number headings such as "2. SCOPE".
    # Retry when OCR leaves multiple uppercase titles without their numbers.
    standalone_titles = {
        line.strip()
        for line in text.splitlines()
        if re.fullmatch(r"[A-Z][A-Z /&(),-]{3,}", line.strip())
    }
    if len(standalone_titles) >= 2:
        candidate = pytesseract.image_to_string(img, config="--psm 6")
        numbered_titles = re.findall(
            r"(?m)^[ \t]*\d+\.[ \t]+([A-Z][A-Z /&(),-]*)[ \t]*$",
            candidate,
        )

        # Require two distinct titles to reappear with numbers before
        # switching the page to the alternative OCR result.
        if len(standalone_titles.intersection(numbered_titles)) >= 2:
            return candidate

    return text


def extract_pdf(path, ocr: bool = True, min_chars: int = 50):
    """Return ([(page_no, text)], ocr_pages). A page with almost no text layer is treated as scanned."""
    import pymupdf
    pages, ocr_pages = [], []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")

            # Some PDF text layers store section numbers separately from their titles.
            # Use visual reading order when it reconnects a detached main section number.
            detached = re.findall(r"(?m)^[ \t]*(\d+\.0)[ \t]*$", text)
            if detached:
                ordered = page.get_text("text", sort=True)
                if any(
                    re.search(rf"(?m)^[ \t]*{re.escape(number)}[ \t]+\S", ordered)
                    for number in detached
                ):
                    text = ordered
            if len(text.strip()) < min_chars and ocr:
                text = _ocr_page(page)
                ocr_pages.append(i)
            pages.append((i, text))
    return pages, ocr_pages


def extract_txt(path) -> list[tuple[int, str]]:
    return [(1, Path(path).read_text(encoding="utf-8", errors="ignore"))]


def extract(path, ocr: bool = True):
    """Return (pages, ocr_pages, has_pages)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        pages, ocr_pages = extract_pdf(p, ocr=ocr)
        # pages = strip_page_markers(pages)

        # Corrections verified against the printed headings in this source.
        if p.name == "COA2012_003.pdf":
            corrections = {
                2: (r"^([ \t]*2\.0[ \t]+)DECLARATION OF J>OLICIES[ \t]*$",
                    r"\g<1>DECLARATION OF POLICIES"),
                7: (r"^([ \t]*11\.0[ \t]+)Al\)PLICABILITY CLAUSE[ \t]*$",
                    r"\g<1>APPLICABILITY CLAUSE"),
            }
            for index, (page_number, text) in enumerate(pages):
                if page_number in corrections:
                    pattern, replacement = corrections[page_number]
                    pages[index] = (
                        page_number,
                        re.sub(pattern, replacement, text, flags=re.MULTILINE),
                    )
        pages = _apply_corrections(p.name, pages, PDF_CORRECTIONS)
        return pages, ocr_pages, True
    if suffix in {".html", ".htm"}:
        return _apply_corrections(p.name, extract_html(p), HTML_CORRECTIONS), [], False
    if suffix == ".txt":
        return extract_txt(p), [], False
    raise ValueError(f"Unsupported file type: {p}")


def remove_repeated_lines(pages, min_ratio: float = 0.4):
    """Drop running headers/footers (lines on >= min_ratio of pages) and bare page numbers."""
    if len(pages) < 3:
        cleaned = pages
    else:
        counts = Counter()
        for _, t in pages:
            counts.update({ln.strip() for ln in t.splitlines() if ln.strip()})
        repeated = {ln for ln, c in counts.items() if c / len(pages) >= min_ratio and len(ln) < 120}
        cleaned = [(n, "\n".join(ln for ln in t.splitlines() if ln.strip() not in repeated))
                   for n, t in pages]
    page_no = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?\s*$", re.I)
    return [(n, "\n".join(ln for ln in t.splitlines() if not page_no.match(ln))) for n, t in cleaned]


def normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    text = (text.replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2018", "'").replace("\u2019", "'"))
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"\b(of|the|and|for)(?=[A-Z][a-z])", r"\1 ", text)   # theHoPE" -> "the HoPE"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_fulltext(pages, has_pages: bool = True):
    """Join pages; return (text, offsets) where offsets = [(char_start, page_no)] for page lookup."""
    parts, offsets, pos = [], [], 0
    for n, t in pages:
        t = normalize_text(t)
        offsets.append((pos, n if has_pages else None))
        parts.append(t)
        pos += len(t) + 1
    return "\n".join(parts), offsets


def page_at(offsets, char_pos: int):
    page = offsets[0][1] if offsets else None
    for start, n in offsets:
        if start <= char_pos:
            page = n
        else:
            break
    return page