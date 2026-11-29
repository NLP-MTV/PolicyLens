"""Stage 2a: text extraction (HTML / PDF / TXT), OCR fallback, cleaning."""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path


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
    return pytesseract.image_to_string(img)


def extract_pdf(path, ocr: bool = True, min_chars: int = 50):
    """Return ([(page_no, text)], ocr_pages). A page with almost no text layer is treated as scanned."""
    import fitz  # PyMuPDF
    pages, ocr_pages = [], []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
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
        return pages, ocr_pages, True
    if suffix in {".html", ".htm"}:
        return extract_html(p), [], False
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