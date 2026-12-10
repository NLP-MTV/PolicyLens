"""Stage 7: Retrieval-augmented generation.

Pure, model-agnostic logic (prompt, context construction, citation checking,
abstention).  The only network-bound piece is OllamaGenerator; everything else
can be unit-tested without downloading a model (see tests/test_rag.py).

Design choices that follow the proposal:
  * The prompt text is the fixed prompt from Section 2.7 (verbatim).
  * Temperature 0, 512 new tokens, top-5 context, Qwen2.5-3B-Instruct via Ollama.
  * Abstention happens at two levels: (1) score threshold tau on the top
    reranked score (no LLM call), (2) the prompt tells the model to abstain.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Optional, Sequence

from policylens import config

DEFAULT_MODEL = os.environ.get("POLICYLENS_LLM", config.LLM_MODEL)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_NEW_TOKENS = 512

PROMPT_TEMPLATE = """You are PolicyLens, an assistant for retrieving and explaining
Philippine government accountability policies.
Answer the question using ONLY the supplied policy provisions.
1. Do not invent provisions or requirements.
2. Do not make claims that the context does not support.
3. Cite the document title and section number for every
substantive claim.
4. If several provisions apply, distinguish between them.
5. If the context is insufficient, say that the available corpus
does not contain enough evidence.
6. Do not present your answer as professional legal advice.
Question: {question}
Retrieved Policy Provisions: {context}
Answer:"""

PROMPT_VERSION = hashlib.sha1(PROMPT_TEMPLATE.encode()).hexdigest()[:8]

INSUFFICIENT_NOTICE = (
    "The available corpus does not contain enough evidence to answer this "
    "question. Review the retrieved provisions below or rephrase the question."
)
DISCLAIMER = (
    "PolicyLens is an information-access tool. It is not legal advice and does "
    "not replace professional legal interpretation or official government guidance."
)

_MODEL_ABSTAIN_RE = re.compile(
    r"(does not contain enough evidence|not enough evidence|insufficient (?:evidence|information)"
    r"|cannot (?:be )?answer)", re.I)
# weaker phrasings only count when they open the answer (avoids flagging "Section 7 does not contain X, but ...")
_OPENING_ABSTAIN_RE = re.compile(
    r"((?:do|does) not (?:contain|include|provide|address)|not possible to determine|no (?:relevant )?provisions?)", re.I)

_SECTION_MENTION_RE = re.compile(r"section\s+(\d+[a-z]?(?:\([a-z0-9]+\))*)", re.I)
_BRACKET_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Passage:
    rank: int
    chunk_id: str = ""
    provision_id: str = ""
    document_id: str = ""
    document_title: str = ""
    section: str = ""
    subsection: str = ""
    heading: str = ""
    text: str = ""
    page: Optional[int] = None
    source_url: str = ""
    label: str = ""                      # human-readable citation label stored on the chunk
    score: Optional[float] = None          # first-stage score (BM25 / cosine / RRF)
    rerank_score: Optional[float] = None   # cross-encoder score, if reranked

    @property
    def section_label(self) -> str:
        sec = (self.subsection or self.section or "").strip()
        if sec and not re.match(r"(?i)(section|sec\.|article|art\.)", sec):
            sec = f"Section {sec}"
        return sec

    @property
    def citation(self) -> str:
        if self.label:
            return self.label
        parts = [self.document_title or self.document_id, self.section_label]
        return ", ".join(p for p in parts if p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["section_label"] = self.section_label
        d["citation"] = self.citation
        return d


# ----------------------------------------------------------------- prompt
def build_context(passages: Sequence[Passage]) -> str:
    blocks = []
    for p in passages:
        head = f" - {p.heading}" if p.heading else ""
        lines = [f"[{p.rank}] Document: {p.document_title or p.document_id}"]
        if p.section_label:
            lines.append(f"Section: {p.section_label}{head}")
        if p.source_url:
            lines.append(f"Source: {p.source_url}")
        lines.append(f"Text: {p.text.strip()}")
        blocks.append("\n".join(lines))
    return "\n\n" + "\n\n".join(blocks)


def build_prompt(question: str, passages: Sequence[Passage]) -> str:
    return (PROMPT_TEMPLATE.replace("{question}", question.strip())
            .replace("{context}", build_context(passages)))


# -------------------------------------------------------------- citations
def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s.lower())


def _doc_aliases(p: Passage) -> set[str]:
    aliases = {_norm(p.document_title), _norm(p.document_id),
               _norm(re.sub(r"\s*\(.*?\)", "", p.document_title or ""))}
    aliases |= set(re.findall(r"\d{3,}", p.document_title or ""))
    return {a for a in aliases if a}


def _section_tokens(p: Passage) -> set[str]:
    toks = set()
    for s in (p.section, p.subsection):
        m = re.search(r"(\d+[a-z]?(?:\([a-z0-9]+\))*)", (s or "").lower())
        if m:
            toks.add(m.group(1))
    return toks


def cited_ranks(answer: str, passages: Sequence[Passage]) -> list[int]:
    """Ranks of passages the answer cites, by [n] marker or by title/number + section."""
    a = _norm(answer)
    marked = {int(n) for n in _BRACKET_RE.findall(answer)}
    out = []
    for p in passages:
        toks = _section_tokens(p)
        by_name = any(al in a for al in _doc_aliases(p)) and (
            not toks or any(_norm(t) in a for t in toks))
        if p.rank in marked or by_name:
            out.append(p.rank)
    return out


def unverified_sections(answer: str, passages: Sequence[Passage]) -> list[str]:
    """'Section X' mentions in the answer that match no retrieved provision (possible invention)."""
    known = set().union(*[_section_tokens(p) for p in passages]) if passages else set()
    if not known:
        return []
    bad = []
    for m in _SECTION_MENTION_RE.findall(answer):
        t = m.lower()
        if t not in known and not any(k.startswith(t + "(") for k in known):
            bad.append(m)
    return sorted(set(bad))


# -------------------------------------------------------------- abstention
def should_abstain(top_score: Optional[float], tau: Optional[float]) -> bool:
    return top_score is not None and tau is not None and top_score < tau


def model_abstained(answer: str) -> bool:
    a = answer or ""
    return bool(_MODEL_ABSTAIN_RE.search(a) or _OPENING_ABSTAIN_RE.search(a[:180]))


# --------------------------------------------------------------- generator
class GenerationError(RuntimeError):
    pass


class OllamaGenerator:
    """Local Qwen2.5-3B-Instruct (4-bit) through Ollama: temperature 0, 512 new tokens."""

    def __init__(self, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL,
                 timeout: float = 300.0, num_predict: int = MAX_NEW_TOKENS):
        self.model, self.url, self.timeout, self.num_predict = model, url.rstrip("/"), timeout, num_predict

    def available(self) -> bool:
        try:
            import requests
            r = requests.get(f"{self.url}/api/tags", timeout=2)
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return r.ok and any(n.split(":")[0] == self.model.split(":")[0] and
                                (":" not in self.model or n == self.model) for n in names)
        except Exception:
            return False

    def generate(self, prompt: str) -> str:
        try:
            import requests
            r = requests.post(
                f"{self.url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False,
                      "options": {"temperature": 0, "num_predict": self.num_predict, "seed": 0}},
                timeout=self.timeout)
            r.raise_for_status()
            return r.json()["response"].strip()
        except Exception as e:  # network, model missing, timeout
            raise GenerationError(f"Ollama generation failed: {e}") from e


# ------------------------------------------------------------ orchestration
def answer_from_passages(question: str, passages: Sequence[Passage], generator,
                         tau: Optional[float] = None, rerank_used: bool = False) -> dict:
    """Returns answer text, abstention flags, and citation diagnostics. No retrieval here."""
    base = {"answer": "", "abstained": False, "abstain_reason": None, "cited": [],
            "unverified_sections": [], "generation_ms": 0.0, "generation_error": None,
            "model": getattr(generator, "model", None), "prompt_version": PROMPT_VERSION}
    if not passages:
        return {**base, "answer": INSUFFICIENT_NOTICE, "abstained": True, "abstain_reason": "no_evidence"}

    top = passages[0].rerank_score if rerank_used else None
    if should_abstain(top, tau):           # level 1: threshold, no LLM call
        return {**base, "answer": INSUFFICIENT_NOTICE, "abstained": True, "abstain_reason": "threshold"}
    if generator is None:
        return {**base, "generation_error": "generation disabled"}

    t0 = time.perf_counter()
    try:
        text = generator.generate(build_prompt(question, passages))
    except GenerationError as e:
        return {**base, "generation_error": str(e)}
    ms = (time.perf_counter() - t0) * 1000
    base.update(generation_ms=round(ms, 1), answer=text)
    if model_abstained(text):              # level 2: the model itself abstains
        base.update(abstained=True, abstain_reason="model")
    else:
        base.update(cited=cited_ranks(text, passages),
                    unverified_sections=unverified_sections(text, passages))
    return base