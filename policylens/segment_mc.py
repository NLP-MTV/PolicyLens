"""Segmenter for Memorandum Circular No. 15, s. 2023 (Inventory of Exceptions to the right to
access information, EO No. 02 s. 2016).

Why a separate segmenter: the circular has no "SECTION N." headings. The generic parser matched a
cross-reference ("Section 10.10, Rule 10 ... BOT Law") inside the legal-bases notes as the first
heading and threw away everything before it (82% of the text).

Layout of the fulltext this module expects (SC E-Library page):
    <site menu, header>                                 -> skipped
    [ MEMORANDUM CIRCULAR NO. 15, March 15, 2023 ]
    WHEREAS ... NOW THEREFORE ... (signature)           -> provision  _CIRCULAR
    Excess to Right to Access of Information            -> provision  _ANNEX_SUMMARY
    For the guidance ... 1. ... 9. (one line each)
    For the implementation of the exceptions ...
    1. Information covered by Executive privilege:      -> provisions _EXC1_A, _EXC1_B ...
       a. ...  b. ...                                      (and _EXC4 etc. when the lead-in is long)
    ...
    9. Other exceptions ...
    ___________________
    legal bases / notes (unlabelled table column)       -> provision  _NOTES
    (c) Supreme Court E-Library                         -> skipped

Provision ids:   MC15_2023_CIRCULAR, MC15_2023_ANNEX_SUMMARY, MC15_2023_EXC4, MC15_2023_EXC4_C,
                 MC15_2023_NOTES
Citation label:  "<document title>, Exception 4(c)"  (Provision.label uses `section` when
                 `subsection` is empty, so no change to schemas.py is needed).

Hook (top of segment_document in policylens/segment.py):
    from .segment_mc import segment_mc15
    ...
    if doc.document_id == "MC15_2023":
        return segment_mc15(doc, fulltext, offsets)
"""
from __future__ import annotations
import re

from .ingest import page_at
from .schemas import Provision

MIN_INTRO_WORDS = 12     # a category lead-in shorter than this is not its own provision; it becomes
                         # the heading of its lettered items instead
INCLUDE_NOTES = True     # the unlabelled legal-bases column, kept as ONE provision (see note below)

_START = re.compile(r"\[\s*MEMORANDUM\s+CIRCULAR\s+NO\.\s*15\b", re.I)
_SUMMARY = re.compile(r"^[ \t]*For the guidance of all government offices and instrumentalities "
                      r"covered by EO No\. ?0?2", re.M | re.I)
_DETAIL = re.compile(r"^[ \t]*For the implementation of the exceptions to the right of access to "
                     r"information", re.M | re.I)
_SEP = re.compile(r"^[ \t]*_{5,}[ \t]*$", re.M)
_FOOT = re.compile(r"^[ \t]*©[ \t]*Supreme Court E-Library", re.M)
_TOP = re.compile(r"^[ \t]*([1-9])\.[ \t]+(\S[^\n]*)$", re.M)
_ITEM = re.compile(r"^[ \t]*([a-z])\.[ \t]+(\S[^\n]*)$", re.M)


def _short_title(lead: str) -> str:
    """'Records of proceedings ... privileged, including but not limited to the following:' ->
    'Records of proceedings ... privileged'."""
    lead = re.split(r",?\s+(?:such as|including)\b|\.\s+These include", lead, maxsplit=1)[0]
    return lead.strip().rstrip(" :.;")


def _line_end(text: str, pos: int) -> int:
    nl = text.find("\n", pos)
    return len(text) if nl < 0 else nl


def segment_mc15(doc, fulltext: str, offsets) -> list[Provision]:
    def prov(suffix, section, heading, text, pos, level):
        return Provision(
            provision_id=f"{doc.document_id}_{suffix}", document_id=doc.document_id,
            document_title=doc.title, section=section, subsection=None, heading=heading,
            text=text.strip(), page_number=page_at(offsets, pos), source_url=doc.source_url,
            article=None, level=level)

    start = _START.search(fulltext)
    summary = _SUMMARY.search(fulltext, start.end()) if start else None
    detail = _DETAIL.search(fulltext, summary.end()) if summary else None
    sep = _SEP.search(fulltext, detail.end()) if detail else None
    if not (start and summary and detail and sep):
        raise ValueError(f"{doc.document_id}: expected landmarks not found "
                         f"(start={bool(start)}, summary={bool(summary)}, detail={bool(detail)}, "
                         f"separator={bool(sep)}); the page layout changed")
    foot = _FOOT.search(fulltext, sep.end())
    notes_end = foot.start() if foot else len(fulltext)

    # the annex title ("Excess to Right to Access of Information") is the short line just before
    before = fulltext[:summary.start()].rstrip()
    line_start = before.rfind("\n") + 1
    title_line = before[line_start:]
    annex_start = line_start if 0 < len(title_line.split()) <= 12 else summary.start()

    records = [
        prov("CIRCULAR", "Circular", "", fulltext[start.start():annex_start], start.start(), "preamble"),
        prov("ANNEX_SUMMARY", "Annex: list of exceptions", "",
             fulltext[annex_start:detail.start()], annex_start, "annex"),
    ]

    region_start = _line_end(fulltext, detail.end())
    region = fulltext[region_start:sep.start()]

    # nine top-level exceptions, numbers must run 1..9 in order (ignores any other "N." line)
    cats, expected = [], 1
    for m in _TOP.finditer(region):
        if int(m.group(1)) == expected:
            cats.append(m)
            expected += 1
    if len(cats) != 9:
        raise ValueError(f"{doc.document_id}: found {len(cats)} top-level exceptions, expected 9")

    for ci, m in enumerate(cats):
        n = ci + 1
        body_end = cats[ci + 1].start() if ci + 1 < len(cats) else len(region)
        body = region[m.start():body_end]
        header_end = _line_end(body, 0)

        # lettered items a., b., c. ... must run in order; roman-numeral lines (i., ii.) and
        # numbered sub-lists stay inside their parent item because they are not the expected letter
        items, exp = [], "a"
        for im in _ITEM.finditer(body, header_end):
            if im.group(1) == exp:
                items.append(im)
                exp = chr(ord(exp) + 1)
        if not items:
            raise ValueError(f"{doc.document_id}: exception {n} has no lettered items")

        lead = (m.group(2) + body[header_end:items[0].start()]).strip()
        heading = _short_title(lead)
        abs_base = region_start + m.start()
        if len(lead.split()) >= MIN_INTRO_WORDS:
            records.append(prov(f"EXC{n}", f"Exception {n}", heading, lead, abs_base, "section"))
        for ii, im in enumerate(items):
            item_end = items[ii + 1].start() if ii + 1 < len(items) else len(body)
            letter = im.group(1)
            text = body[im.start(2):item_end]
            records.append(prov(f"EXC{n}_{letter.upper()}", f"Exception {n}({letter})", heading,
                                text, abs_base + im.start(2), "subsection"))

    if INCLUDE_NOTES:
        notes = fulltext[sep.end():notes_end]
        if notes.strip():
            # The source prints the "legal basis" column without saying which exception each
            # paragraph belongs to, so it cannot be attached to individual items. Do not write
            # annotation questions against this provision; use it as supporting context only.
            records.append(prov("NOTES", "Legal bases and notes",
                                "Legal bases and notes to the Inventory of Exceptions",
                                notes, sep.end(), "annex"))
    return records