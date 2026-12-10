"""Stage 5: structure-aware vs fixed-size chunking."""
from __future__ import annotations
import re
from .config import CHUNK_OVERLAP, CHUNK_TOKENS, CONTEXT_HEADER, EMBED_MODEL, MAX_SEQ
from .schemas import Chunk, Provision

PAGE_FOOTER = re.compile(r"(?im)^[ \t]*page\s+\d{1,4}\s+of\s+\d{1,4}\b[ \t]*")


def for_index(text: str) -> str:
    """Remove printed 'Page N of M' footers from text used for indexing only."""
    return PAGE_FOOTER.sub("", text)

def get_tokenizer(model_name: str = EMBED_MODEL):
    """HF tokenizer of the embedding model (so chunk sizes match what the model sees).
    Returns None (whitespace tokens) if it cannot be loaded, e.g. offline."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as e:                                    # pragma: no cover
        print(f"[chunking] tokenizer unavailable ({e.__class__.__name__}); using whitespace tokens")
        return None


def token_offsets(text: str, tokenizer=None) -> list[tuple[int, int]]:
    if tokenizer is None:
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    return [tuple(o) for o in enc["offset_mapping"]]


def count_tokens(text: str, tokenizer=None) -> int:
    return len(token_offsets(text, tokenizer))


# ---------------------------------------------------------------- structure-aware
_SENT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"])")

MIN_PIECE_TOKENS = 40


def merge_small(pieces: list[str], budget: int, tokenizer=None,
                min_tokens: int = MIN_PIECE_TOKENS) -> list[str]:
    """Merge any piece shorter than min_tokens into the previous piece, if the result still fits.

    Stops orphaned lead-ins ('... Source Agency:') and short remainders from becoming
    retrieval units of their own.
    """
    merged: list[str] = []
    for piece in pieces:
        if merged and (count_tokens(piece, tokenizer) < min_tokens
                       or count_tokens(merged[-1], tokenizer) < min_tokens):
            joined = f"{merged[-1]} {piece}"
            if count_tokens(joined, tokenizer) <= budget:
                merged[-1] = joined
                continue
        merged.append(piece)
    return merged

def split_to_budget(text: str, budget: int, tokenizer=None, overlap: int = 20) -> list[str]:
    """Pack whole sentences up to `budget` tokens; hard-split any single over-long sentence."""
    pieces, cur, cur_n = [], [], 0
    for sent in _SENT.split(text):
        n = count_tokens(sent, tokenizer)
        if n > budget:                                   # single sentence too long: window it
            if cur:
                pieces.append(" ".join(cur)); cur, cur_n = [], 0
            offs = token_offsets(sent, tokenizer)
            step = max(1, budget - overlap)
            for s in range(0, len(offs), step):
                window = offs[s:s + budget]
                pieces.append(sent[window[0][0]:window[-1][1]])
                if s + budget >= len(offs):
                    break
            continue
        if cur_n + n > budget and cur:
            pieces.append(" ".join(cur)); cur, cur_n = [], 0
        cur.append(sent); cur_n += n
    if cur:
        pieces.append(" ".join(cur))
    return merge_small(pieces, budget, tokenizer)

LEAD_IN_MAX_WORDS = 60
LEAD_IN_ENDINGS = (":", "-", "–", "—")


def lead_in_for(p: Provision, by_id: dict) -> str:
    """Return the lead-in that introduces a lettered subsection, if there is one.

    In segment_1.py a section with lettered items stores its introduction as a 'preamble'
    provision whose ID is the parent ID, e.g. RA6713_SEC3 for RA6713_SEC3_C.
    """
    if p.level != "subsection" or "_" not in p.provision_id:
        return ""
    parent = by_id.get(p.provision_id.rsplit("_", 1)[0])
    if parent is None or parent.level != "preamble":
        return ""
    lead = parent.text.strip()
    if not lead.endswith(LEAD_IN_ENDINGS) or len(lead.split()) > LEAD_IN_MAX_WORDS:
        return ""
    return lead


def structure_chunks(provisions: list[Provision], tokenizer=None, max_tokens: int = CHUNK_TOKENS,
                     context_header: bool = CONTEXT_HEADER) -> list[Chunk]:
    """One chunk per provision. Lettered subsections get their section's lead-in prepended to
    index_text (not text), so citations and quotes stay exact. Long provisions are split into
    sub-chunks that keep the provision_id."""
    by_id = {p.provision_id: p for p in provisions}

    chunks = []
    for p in provisions:
        header = f"{p.label}. {p.heading}.".replace("..", ".") if context_header else ""
        lead = lead_in_for(p, by_id)
        prefix = "\n".join(x for x in (header, lead) if x)

        h_tokens = count_tokens(prefix, tokenizer) if prefix else 0
        budget = max_tokens - 2 - h_tokens
        if budget < 50:
            budget = max_tokens // 2

        parts = [p.text] if count_tokens(p.text, tokenizer) <= budget else \
            split_to_budget(p.text, budget, tokenizer)
        for i, part in enumerate(parts):
            cid = p.provision_id if len(parts) == 1 else f"{p.provision_id}#{i}"
            chunks.append(Chunk(
                chunk_id=cid, strategy="structure", document_id=p.document_id,
                provision_id=p.provision_id, text=part,
                index_text=for_index(f"{prefix}\n{part}") if prefix else for_index(part),
                label=p.label, page_number=p.page_number, source_url=p.source_url))
    return chunks

# ---------------------------------------------------------------- fixed-size
def fixed_chunks(documents, fulltexts: dict[str, str], tokenizer=None,
                 size: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Overlapping token windows over each document's full text, ignoring section boundaries."""
    chunks = []
    step = size - overlap
    for doc in documents:
        text = fulltexts.get(doc.document_id, "")
        offs = token_offsets(text, tokenizer)
        i, start = 0, 0
        while start < len(offs):
            window = offs[start:start + size]
            cs, ce = window[0][0], window[-1][1]
            piece = text[cs:ce]
            chunks.append(Chunk(
                chunk_id=f"{doc.document_id}@{i}", strategy="fixed", document_id=doc.document_id,
                text=piece, index_text=for_index(piece), label=f"{doc.title} (chunk {i})",
                source_url=doc.source_url, char_start=cs, char_end=ce))
            i += 1
            if start + size >= len(offs):
                break
            start += step
    return chunks