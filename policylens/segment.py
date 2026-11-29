"""Stage 2b: legal-structure extraction (Article > Section > subsection) -> Provision records.

Handles the usual Philippine statute layout:
    SECTION 7. Prohibited Acts and Transactions. - In addition to ... :
    (a) Financial and material interest. - ...
    (d) Solicitation or acceptance of gifts. - ...
Cross-references such as "Section 7(d) of this Act" at the start of a line are NOT treated as
headings (a heading needs a period/colon right after the number, and numbers must increase).
Subsection markers are accepted only in alphabetical sequence (a), (b), (c), ... so inline
references like "(d)" inside a sentence do not create false subsections.
Always manually verify the output against the official copy (see scripts/build_corpus.py review file).
"""
from __future__ import annotations
import re
from dataclasses import replace
from .ingest import page_at
from .schemas import Provision

SECTION_RE = re.compile(
    r"^[ \t]*(?:SECTION|SEC\.|Section|Sec\.)[ \t]*(\d+[A-Za-z]?)[ \t]*[.:](?:[ \t]*[\u2013\u2014-])?[ \t]*",
    re.M)
ARTICLE_RE = re.compile(r"^[ \t]*ARTICLE[ \t]+([IVXLC]+|\d+)\b", re.M)
HEADING_RE = re.compile(r"^\s*([^\n]{3,150}?)\.\s*[\u2013\u2014-]\s*", re.S)
SUBSEC_RE = re.compile(r"(?:(?<=\s)|^)\(([a-z])\)(?=\s)")


def _num(token: str) -> int:
    m = re.match(r"\d+", token)
    return int(m.group()) if m else 0


def split_heading(body: str, max_words: int = 15):
    """'Solicitation or acceptance of gifts. - Directly ...' -> (heading, rest)."""
    m = HEADING_RE.match(body)
    if m and len(m.group(1).split()) <= max_words:
        return m.group(1).strip(), body[m.end():].strip()
    return "", body.strip()


def split_subsections(body: str):
    """Return (preamble, [(letter, text), ...]); needs at least (a) and (b) in sequence."""
    marks, expected = [], "a"
    for m in SUBSEC_RE.finditer(body):
        if m.group(1) == expected:
            marks.append(m)
            expected = chr(ord(expected) + 1)
    if len(marks) < 2:
        return body.strip(), []
    preamble = body[:marks[0].start()].strip()
    subs = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        subs.append((m.group(1), body[m.end():end].strip()))
    return preamble, subs

_NUMBERED_LINE = re.compile(r"^[ \t]*\(([1-9]\d*)\)[ \t]+(\S[^\n]*)$", re.M)


def expand_numbered(parent, fulltext, start, end, offsets):
    """Split a lettered subsection when it ends with a clear numbered list."""
    text = parent.text
    items = list(_NUMBERED_LINE.finditer(text))
    if len(items) < 2:
        return [parent]

    # Keep the governing introduction. A separate closing sentence may
    # apply to every item, so leave the subsection whole in that case.
    intro = text[:items[0].start()].strip()
    if not intro or text[items[-1].end():].strip():
        return [parent]

    # Require consecutive, single-line items with no intervening prose.
    previous_end = items[0].start()
    for expected, item in enumerate(items, 1):
        if item[1] != str(expected) or text[previous_end:item.start()].strip():
            return [parent]
        if re.search(r"\(\d+\)(?=\s|$)", item[2]):
            return [parent]
        previous_end = item.end()

    # Locate the original wording so each child gets its own start page.
    base = fulltext.find(text, start, end)
    if base < 0 or fulltext.find(text, base + 1, end) >= 0:
        return [parent]

    records = [replace(parent, text=intro, page_number=page_at(offsets, base))]
    for item in items:
        number, wording = item.groups()
        records.append(replace(
            parent,
            provision_id=f"{parent.provision_id}_{number}",
            subsection=f"{parent.subsection}({number})",
            text=wording.strip(),
            page_number=page_at(offsets, base + item.start()),
            level="paragraph",
        ))
    return records

def _pid(doc_id: str, article, num: str, letter: str | None = None) -> str:
    pid = doc_id + (f"_ART{article}" if article else "") + f"_SEC{num.upper().replace('-', '')}"
    return pid + (f"_{letter.upper()}" if letter else "")


def segment_document(doc, fulltext: str, offsets) -> list[Provision]:
    """doc: Document-like with document_id, title, source_url."""
    events = [("article", m.start(), m) for m in ARTICLE_RE.finditer(fulltext)]
    events += [("section", m.start(), m) for m in SECTION_RE.finditer(fulltext)]
    events.sort(key=lambda e: e[1])

    # Walk events, accepting only plausible section headings (increasing numbers within an article)
    accepted, article, last = [], None, 0
    for kind, pos, m in events:
        if kind == "article":
            article, last = m.group(1), 0
            accepted.append(("article", pos, m, article))
        else:
            n = _num(m.group(1))
            if n > last or (n == last and not m.group(1).isdigit()):
                last = n
                accepted.append(("section", pos, m, article))

    provisions: list[Provision] = []
    for i, (kind, pos, m, art) in enumerate(accepted):
        if kind != "section":
            continue
        end = accepted[i + 1][1] if i + 1 < len(accepted) else len(fulltext)
        body_full = fulltext[m.end():end].strip()
        number = m.group(1)
        heading, body = split_heading(body_full)
        page = page_at(offsets, pos)
        section_label = f"Section {number}"
        preamble, subs = split_subsections(body)

        if not subs:
            provisions.append(Provision(
                provision_id=_pid(doc.document_id, art, number), document_id=doc.document_id,
                document_title=doc.title, section=section_label, subsection=None,
                heading=heading, text=body, page_number=page, source_url=doc.source_url,
                article=art, level="section"))
            continue

        if preamble:
            provisions.append(Provision(
                provision_id=_pid(doc.document_id, art, number), document_id=doc.document_id,
                document_title=doc.title, section=section_label, subsection=None,
                heading=heading, text=preamble, page_number=page, source_url=doc.source_url,
                article=art, level="preamble"))
        for letter, sub_text in subs:
            sub_heading, sub_body = split_heading(sub_text)
            parent = Provision(
                provision_id=_pid(doc.document_id, art, number, letter),
                document_id=doc.document_id,
                document_title=doc.title,
                section=section_label,
                subsection=f"{number}({letter})",
                heading=sub_heading or heading,
                text=sub_body or sub_text,
                page_number=page,
                source_url=doc.source_url,
                article=art,
                level="subsection",
            )
            # Children inherit this parent's ID prefix and citation metadata.
            provisions.extend(expand_numbered(parent, fulltext, m.end(), end, offsets))
    return provisions