"""Query/text preprocessing for BM25 (Stage 4): keeps legal identifiers, negations and modals."""
from __future__ import annotations
import re

# Words that change legal meaning and must NOT be removed as stopwords.
KEEP = {"no", "not", "nor", "never", "shall", "may", "must", "without",
        "any", "all", "against", "under"}

_FALLBACK = set("""a about above after again am an and are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he
her here hers herself him himself his how i if in into is it its itself just me more most my myself of
off on once only or other our ours ourselves out over own same she should so some such than that the
their theirs them themselves then there these they this those through to too up very was we were what
when where which while who whom why will with you your yours yourself yourselves""".split())


def _load_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        words = set(stopwords.words("english"))
    except Exception:       # NLTK data not downloaded / not installed
        words = set(_FALLBACK)
    return words - KEEP


STOPWORDS = _load_stopwords()

# "Republic Act No. 6713", "R.A. 6713", "RA 6713" -> "ra6713"
_RA = re.compile(r"\b(?:republic\s+act|r\.\s?a\.|ra)\s*(?:no\.?\s*)?(\d{3,5})\b")
# "7(d)" stays one token; otherwise words/numbers with inner hyphens or apostrophes
_TOKEN = re.compile(r"\d+\([a-z]\)|[a-z0-9]+(?:[-'][a-z0-9]+)*")


def normalize_ids(text: str) -> str:
    return _RA.sub(lambda m: f"ra{m.group(1)}", text.lower())


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(normalize_ids(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks