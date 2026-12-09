"""Record types (see Dataset Structure in the proposal) and JSONL helpers."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict, field, fields
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class Document:
    document_id: str
    title: str
    document_number: str = ""
    issuing_agency: str = ""
    document_type: str = ""
    publication_date: str = ""
    source_url: str = ""
    retrieval_date: str = ""
    version_status: str = ""


@dataclass
class Provision:
    provision_id: str
    document_id: str
    document_title: str
    section: str                      # "Section 7"
    subsection: Optional[str]         # "7(d)" or None
    heading: str
    text: str
    page_number: Optional[int] = None
    source_url: str = ""
    article: Optional[str] = None     # "XI" for constitutional articles
    rule: Optional[str] = None        # "I" or "1" for implementing rules
    rule_occurrence: Optional[int] = None
    level: str = "section"            # "section" | "subsection" | "preamble"

    @property
    def label(self) -> str:
        parts = [self.document_title]
        if self.article:
            parts.append(f"Article {self.article}")
        if self.rule:
            rule_label = f"Rule {self.rule}"
            if self.rule_occurrence:
                rule_label += f" (occurrence {self.rule_occurrence})"
            parts.append(rule_label)
        parts.append(f"Section {self.subsection}" if self.subsection else self.section)
        return ", ".join(parts)


@dataclass
class Chunk:
    chunk_id: str
    strategy: str                     # "structure" | "fixed"
    document_id: str
    text: str                         # verbatim text shown to users
    index_text: str                   # text actually indexed/embedded
    label: str = ""                   # citation label
    provision_id: Optional[str] = None
    page_number: Optional[int] = None
    source_url: str = ""
    char_start: Optional[int] = None
    char_end: Optional[int] = None


@dataclass
class Relevance:
    provision_id: str
    grade: int                        # 2 direct, 1 contextual
    span: str = ""                    # supporting text span


@dataclass
class Question:
    question_id: str
    text: str
    category: str                     # formal | plain | conceptual | specific | multi | unanswerable
    answerable: bool = True
    group_id: str = ""                # paraphrases / pairs share a group_id (same split)
    split: str = ""                   # dev | val | test
    relevant: list = field(default_factory=list)   # list[Relevance]
    notes: str = ""


def _from_dict(cls, d):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def write_jsonl(path, records: Iterable) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r,
                               ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_provisions(path) -> list[Provision]:
    return [_from_dict(Provision, d) for d in read_jsonl(path)]


def load_chunks(path) -> list[Chunk]:
    return [_from_dict(Chunk, d) for d in read_jsonl(path)]


def load_documents(path) -> list[Document]:
    return [_from_dict(Document, d) for d in read_jsonl(path)]


def load_questions(path) -> list[Question]:
    out = []
    for d in read_jsonl(path):
        q = _from_dict(Question, d)
        q.relevant = [_from_dict(Relevance, r) if isinstance(r, dict) else r for r in q.relevant]
        out.append(q)
    return out