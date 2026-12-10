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

from policylens.segment_mc import segment_mc15

# OCR/HTML misreads of Rule III. None of these is a valid Roman numeral, so the mapping is safe.
RULE_OCR_FIXES = {"IL": "III", "ILL": "III", "IIL": "III"}

# HTML can put the period on the next line when only "SECTION 8" is bold.
SECTION_RE = re.compile(
    r"^[ \t]*(?:SECTION|SEC\.?|Section|Sec\.?)[ \t]*(?:\n[ \t]*)?(\d+[A-Za-z]?)"
    r"[ \t]*(?:\n[ \t]*)?[.:](?:[ \t]*[\u2013\u2014-])?[ \t]*",
    re.M,
)
ARTICLE_RE = re.compile(r"^[ \t]*ARTICLE[ \t]+([IVXLC]+|\d+)\b", re.M)
RULE_RE = re.compile(r"^[ \t]*RULE[ \t]+([IVXLCDM]+|\d+)[ \t]*$", re.I | re.M)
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

def _pid(doc_id: str, article, num: str, letter: str | None = None,
         rule: str | None = None) -> str:
    pid = doc_id + (f"_ART{article}" if article else "")
    pid += f"_RULE{rule}" if rule else ""
    pid += f"_SEC{num.upper().replace('-', '')}"
    return pid + (f"_{letter.upper()}" if letter else "")

def _segment_numbered_attachment(doc, fulltext, offsets):
    """Extract a signed circular and the numbered sections of its attachment."""
    if doc.document_type.casefold() != "circular" or not offsets:
        return []

    # The contents and the actual attachment both begin with the attachment
    # title. Match that title across line breaks to find where the body starts.
    toc = re.search(r"(?im)^table of contents[ \t]*$", fulltext)
    if toc is None:
        return []

    toc_page_start = max(start for start, _ in offsets if start <= toc.start())
    title_words = fulltext[toc_page_start:toc.start()].split()
    if not title_words:
        return []

    title_pattern = r"\s+".join(re.escape(word) for word in title_words)
    body_title = re.compile(title_pattern, re.I).search(fulltext, toc.end())
    if body_title is None:
        return []

    # A heading number may be alone on a line or followed by its title.
    # Restrict body matches to numbers actually listed in the contents.
    decimal = re.compile(r"(?m)^[ \t]*(\d+(?:\.\d+)+)\.?(?=[ \t\n]|$)")
    toc_marks = list(decimal.finditer(fulltext, toc.end(), body_title.start()))
    numbers = [mark.group(1) for mark in toc_marks]
    listed = set(numbers)

    # Keep physical text positions so citations still point to the source page.
    positions = {}
    for mark in decimal.finditer(fulltext, body_title.end()):
        number = mark.group(1)
        if number in listed:
            if number in positions:
                raise ValueError(f"{doc.document_id}: ambiguous heading {number}")
            positions[number] = mark.start()

    if not positions:
        return []

    # If OCR lost a number, look for its title between the nearest known
    # headings on either side. Accept only one standalone title match.
    for index, mark in enumerate(toc_marks):
        number = numbers[index]
        if number in positions:
            continue

        entry_end = (
            toc_marks[index + 1].start()
            if index + 1 < len(toc_marks)
            else body_title.start()
        )
        
        # A contents entry can put its printed page number at the end of
        # the first title line, even when the title continues on the next line.
        entry = fulltext[mark.end():entry_end]
        entry = re.sub(r"(?m)[ \t]+\d+[ \t]*$", "", entry, count=1)
        title = " ".join(entry.split())
        
        if not title:
            continue

        left = next(
            (positions[n] for n in reversed(numbers[:index]) if n in positions),
            body_title.end(),
        )
        right = next(
            (positions[n] for n in numbers[index + 1:] if n in positions),
            len(fulltext),
        )
        if left >= right:
            continue

                # Allow optional spacing around slashes: "Field / Activity" or "Field/Activity".
        parts = title.split("/")
        words = r"[ \t]*\/[ \t]*".join(
            r"\s+".join(re.escape(word) for word in part.split())
            for part in parts
        )

        # OCR can omit a dot: 9.1.3.5 becomes 9.13.5. Require the same
        # digits in order; the existing pattern also requires the contents title.
        printed_number = r"\.?".join(re.escape(part) for part in number.split("."))
        damaged_number = rf"(?:(?:[IlL|][0-9]{{1,2}}|{printed_number}\.?)[ \t]+)?"
        
        pattern = re.compile(
            rf"^[ \t]*{damaged_number}{words}(?:[ \t]+\([A-Z]{{2,10}}\))?[ \t]*$",
            re.M | re.I,
        )

        matches = list(pattern.finditer(fulltext, left, right))
        if len(matches) == 1:
            positions[number] = matches[0].start()

    headings = sorted(positions.items(), key=lambda item: item[1])

    def record(suffix, label, start, end, level):
        return Provision(
            provision_id=f"{doc.document_id}_{suffix}",
            document_id=doc.document_id,
            document_title=doc.title,
            section=label,
            subsection=None,
            heading="",
            text=fulltext[start:end].strip(),
            page_number=page_at(offsets, start),
            source_url=doc.source_url,
            level=level,
        )

    # This layout starts with the signed issuance on the first PDF page.
    # Keep its unnumbered operative text, including the effectivity clause.
    records = [
        record("CIRCULAR", "Circular", offsets[0][0], offsets[1][0], "preamble")
    ]

    # The attachment can contain governing principles before its first
    # numbered heading. Preserve those paragraphs as well.
    intro_start = body_title.end()
    if fulltext[intro_start:headings[0][1]].strip():
        records.append(record(
            "ATTACHMENT_INTRO", "Attachment introduction",
            intro_start, headings[0][1], "preamble",
        ))

    for index, (number, start) in enumerate(headings):
        end = headings[index + 1][1] if index + 1 < len(headings) else len(fulltext)
        records.append(record(
            f"ATTACHMENT_{number.replace('.', '_')}",
            f"Attachment {number}",
            start, end, "section",
        ))

    return records

INNER_SECTION_RE = re.compile(r"^[ \t]*Section[ \t]+(\d+)[ \t]*[.:][ \t]*", re.I | re.M)


def _split_inner_sections(parent, fulltext, offsets, search_start, search_end):
    """Split a main decimal section (e.g. 5.0) at its inner 'Section 1.', 'Section 2.' ... headings.

    Inner numbers must run 1, 2, 3, ... in order, so cross-references such as
    'Section 7. of the Act' at the start of a line are ignored.
    """
    marks, last = [], 0
    for m in INNER_SECTION_RE.finditer(parent.text):
        n = int(m.group(1))
        if n == last + 1:
            marks.append((n, m))
            last = n
    if len(marks) < 2:
        return [parent]

    base = fulltext.find(parent.text, search_start, search_end)

    def page_for(offset):
        return page_at(offsets, base + offset) if base >= 0 else parent.page_number

    out = []
    preamble = parent.text[:marks[0][1].start()].strip()
    if preamble:
        out.append(replace(parent, text=preamble, level="preamble"))
    for i, (n, m) in enumerate(marks):
        end = marks[i + 1][1].start() if i + 1 < len(marks) else len(parent.text)
        raw = parent.text[m.end():end]
        heading, body = split_heading(raw)
        if not heading:
            dash = re.match(r"\s*([A-Z][^\n.]{2,100}?)[ \t]+[-\u2013\u2014][ \t]+", raw)
            if dash and len(dash.group(1).split()) <= 12:
                heading, body = dash.group(1).strip(), raw[dash.end():].strip()
        out.append(replace(
            parent,
            provision_id=f"{parent.provision_id}_S{n}",
            subsection=f"Section {n}",
            heading=heading or parent.heading,
            text=body or raw.strip(),
            page_number=page_for(m.start()),
            level="subsection",
        ))
    return out


def _segment_decimal_circular(doc, fulltext, offsets):
    """Split a circular at its main 1.0, 2.0, ... headings."""
    if doc.document_type.casefold() != "circular":
        return []

        # An annex starts on a new PDF page with a standalone label.
    # Accept both ANNEX "A" and ANNEX"G", which occur in the saved source.
    annex_label = re.compile(r'ANNEX[ \t]*"?([A-Z\u0410])"?[ \t]*(?:\n|$)')
    annexes = []
    for start, page in offsets:
        match = annex_label.match(fulltext, start)
        if match:
            # The scanned label can contain Cyrillic А instead of Latin A.
            letter = match[1].replace("\u0410", "A")
            annexes.append((letter, start, match.end(), page))

    main_end = annexes[0][1] if annexes else len(fulltext)

    # Keep the decimal section number as the anchor. OCR may introduce
    # quotation marks, lowercase letters, or punctuation into the title.
    heading_pattern = re.compile(
        r"^[ \t]*(\d+)\.0[.:]?[ \t]+([^\n]+)$",
        re.M,
    )

    # Some circulars use "1. RATIONALE"; others use "1.0 RATIONALE".
    # Select one numbering style for the document so list items in a
    # decimal-numbered circular don't become main sections.
    whole_numbers = heading_pattern.search(fulltext, 0, main_end) is None
    if whole_numbers:
        heading_pattern = re.compile(
            r"^[ \t]*(\d+)\.[ \t]+([A-Z][A-Z /&(),-]*)[ \t]*$",
            re.M,
        )

    headings = []
    for match in heading_pattern.finditer(fulltext, 0, main_end):
        title = match[2].strip()
        letters = [char for char in title if char.isalpha()]
        
        if not letters:
            continue

        # Circular headings can use title case or mostly uppercase OCR text.
        uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
        if not title.istitle() and uppercase_ratio < 0.8:
            continue

        body_start = match.end()
        # A wrapped uppercase title can continue on the immediately following line.
        continuation = re.match(r"\n([A-Z][A-Z /&(),-]+)(?=\n|$)", fulltext[body_start:main_end])
        if continuation:
            title += " " + continuation[1].strip()
            body_start += continuation.end()

        headings.append((int(match[1]), title, match.start(), body_start))
    
    if not headings:
        return []

    # OCR can detach "1.0" from "RATIONALE" on a circular's opening page.
    if not whole_numbers and headings[0][0] == 2:
        opening = fulltext[:headings[0][2]]
        number = re.search(r"^[ \t]*1\.0[ \t]*$", opening, re.M)
        title = re.search(r"^[ \t]*RATIONALE[ \t]*$", opening, re.M)
        if (
            number and title
            and number.start() < title.start()
            and page_at(offsets, number.start()) == page_at(offsets, title.start())
        ):
            headings.insert(0, (1, "RATIONALE", title.start(), title.end()))

    # A gap or repeated main number means the boundaries need review.
    numbers = [number for number, _, _, _ in headings]
    if numbers != list(range(1, len(headings) + 1)):
        raise ValueError(f"{doc.document_id}: incomplete decimal heading sequence: {numbers}")

    records = []
    for index, (number, title, start, body_start) in enumerate(headings):
        end = headings[index + 1][2] if index + 1 < len(headings) else main_end
        body = fulltext[body_start:end].strip()

        section_number = str(number) if whole_numbers else f"{number}.0"
        id_number = section_number.replace(".", "_")
        
        if not body:
            raise ValueError(f"{doc.document_id}: empty section {section_number}")
        
        provision = Provision(
            provision_id=f"{doc.document_id}_SEC{id_number}",
            document_id=doc.document_id,
            document_title=doc.title,
            section=f"Section {section_number}",
            subsection=None,
            heading=title,
            text=body,
            page_number=page_at(offsets, start),
            source_url=doc.source_url,
            article=None,
            level="section",
        )
        records.extend(_split_inner_sections(provision, fulltext, offsets, body_start, end))

    for index, (letter, start, body_start, page) in enumerate(annexes):
        end = annexes[index + 1][1] if index + 1 < len(annexes) else len(fulltext)
        body = fulltext[body_start:end].strip()
        if not body:
            raise ValueError(f"{doc.document_id}: empty Annex {letter}")

        records.append(Provision(
            provision_id=f"{doc.document_id}_ANNEX_{letter}",
            document_id=doc.document_id,
            document_title=doc.title,
            section=f"Annex {letter}",
            subsection=None,
            heading="",
            text=body,
            page_number=page,
            source_url=doc.source_url,
            article=None,
            level="annex",
        ))

    return records

def segment_document(doc, fulltext: str, offsets) -> list[Provision]:
    if doc.document_id == "MC15_2023":
        return segment_mc15(doc, fulltext, offsets)
    """doc: Document-like with document_id, title, source_url."""
    events = [("article", m.start(), m) for m in ARTICLE_RE.finditer(fulltext)]
    events.extend(("rule", m.start(), m) for m in RULE_RE.finditer(fulltext))
    
    for match in SECTION_RE.finditer(fulltext):
        # A circular may reproduce another law's section immediately after
        # citing the same section number and introducing the quotation.
        if doc.document_type.casefold() == "circular":
            preceding = fulltext[max(0, match.start() - 300):match.start()]
            number = re.escape(match.group(1))
            quote_intro = rf"\bSection\s+{number}\s+of\b[^:]*\bwhich\s+states:\s*$"
            if re.search(quote_intro, preceding, re.I):
                continue

        events.append(("section", match.start(), match))

    # A circular can have decimal main headings and "Section 1.", "Section 2.",
    # etc. inside one of them. Use the outer structure when it begins first.
    if doc.document_type.casefold() == "circular":
        first_inner_section = next(
            (pos for kind, pos, _ in events if kind == "section"), None
        )
        if first_inner_section is not None:
            opening = fulltext[:first_inner_section]
            if re.search(r"(?m)^[ \t]*1\.0[ \t]+[A-Z][^\n]+$", opening):
                outer_records = _segment_decimal_circular(doc, fulltext, offsets)
                if outer_records:
                    return outer_records
    
    events.sort(key=lambda e: e[1])

    # Walk events, accepting only plausible section headings (increasing numbers within an article)
    accepted, article, rule, rule_occurrence, last = [], None, None, None, 0
    rule_occurrences = {}
    for kind, pos, m in events:
        if kind == "article":
            article, rule, rule_occurrence, last = m.group(1), None, None, 0
            accepted.append(("article", pos, m, article, rule, rule_occurrence))
        elif kind == "rule":
            rule = m.group(1).upper()
            rule = RULE_OCR_FIXES.get(rule, rule)
            occurrence_key = (article, rule)
            rule_occurrences[occurrence_key] = rule_occurrences.get(occurrence_key, 0) + 1
            rule_occurrence = rule_occurrences[occurrence_key]
            last = 0
            accepted.append(("rule", pos, m, article, rule, rule_occurrence))
        else:
            n = _num(m.group(1))
            if n > last or (n == last and not m.group(1).isdigit()):
                last = n
                accepted.append(("section", pos, m, article, rule, rule_occurrence))

    # Some circulars use decimal attachment headings instead of "SECTION".
    if not any(kind == "section" for kind, *_ in accepted):
        attachment = _segment_numbered_attachment(doc, fulltext, offsets)
        if attachment:
            return attachment
        return _segment_decimal_circular(doc, fulltext, offsets)
    
    provisions: list[Provision] = []
    for i, (kind, pos, m, art, current_rule, current_rule_occurrence) in enumerate(accepted):
        if kind != "section":
            continue
        end = accepted[i + 1][1] if i + 1 < len(accepted) else len(fulltext)
        body_full = fulltext[m.end():end].strip()
        number = m.group(1)
        heading, body = split_heading(body_full)
        page = page_at(offsets, pos)
        section_label = f"Section {number}"
        preamble, subs = split_subsections(body)
        rule_key = current_rule
        if current_rule and current_rule_occurrence and current_rule_occurrence > 1:
            rule_key = f"{current_rule}_{current_rule_occurrence}"
        rule_occurrence = (
            current_rule_occurrence
            if current_rule_occurrence and current_rule_occurrence > 1
            else None
        )

        if not subs:
            provisions.append(Provision(
                provision_id=_pid(doc.document_id, art, number, rule=rule_key), document_id=doc.document_id,
                document_title=doc.title, section=section_label, subsection=None,
                heading=heading, text=body, page_number=page, source_url=doc.source_url,
                article=art, rule=current_rule, rule_occurrence=rule_occurrence, level="section"))
            continue

        if preamble:
            provisions.append(Provision(
                provision_id=_pid(doc.document_id, art, number, rule=rule_key), document_id=doc.document_id,
                document_title=doc.title, section=section_label, subsection=None,
                heading=heading, text=preamble, page_number=page, source_url=doc.source_url,
                article=art, rule=current_rule, rule_occurrence=rule_occurrence, level="preamble"))
        for letter, sub_text in subs:
            sub_heading, sub_body = split_heading(sub_text)
            parent = Provision(
                provision_id=_pid(doc.document_id, art, number, letter, rule_key),
                document_id=doc.document_id,
                document_title=doc.title,
                section=section_label,
                subsection=f"{number}({letter})",
                heading=sub_heading or heading,
                text=sub_body or sub_text,
                page_number=page,
                source_url=doc.source_url,
                article=art,
                rule=current_rule,
                rule_occurrence=rule_occurrence,
                level="subsection",
            )
            # Children inherit this parent's ID prefix and citation metadata.
            provisions.extend(expand_numbered(parent, fulltext, m.end(), end, offsets))
    return provisions