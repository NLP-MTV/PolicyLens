"""Stage 7: Retrieval-Augmented Generation with citations and abstention.

Flow: retrieve (+ optional cross-encoder rerank) -> abstention gate -> prompt -> LLM -> checks.
The LLM is injected (`generate_fn`) so the pipeline can be tested without a model.
"""
from __future__ import annotations
import json
import re
import time
import urllib.error
import urllib.request

from . import config

PROMPT = """You are PolicyLens, an assistant for retrieving and explaining Philippine government accountability policies.

Answer the user's question using ONLY the supplied policy provisions.

Instructions:
1. Do not invent legal provisions or requirements.
2. Do not introduce claims unsupported by the context.
3. Cite the document title and section number for every substantive policy claim.
4. If multiple provisions are relevant, distinguish them.
5. If the context does not contain sufficient evidence, reply with exactly this sentence and nothing else: "{abstain}"
6. Do not present your response as professional legal advice.

Question:
{question}

Retrieved Policy Provisions:
{context}

Answer:"""


def build_context(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        page = f" (page {s['page']})" if s.get("page") else ""
        blocks.append(f"[{s['rank']}] {s['label']}{page}\n{s['text'].strip()}")
    return "\n\n".join(blocks)


def build_prompt(question: str, sources: list[dict]) -> str:
    return PROMPT.format(abstain=config.ABSTAIN_PHRASE, question=question.strip(),
                         context=build_context(sources))


def ollama_generate(prompt: str, model: str = config.LLM_MODEL, url: str = config.OLLAMA_URL,
                    timeout: int = 300) -> str:
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0, "seed": config.SEED,
                    "num_predict": config.LLM_MAX_TOKENS, "num_ctx": config.LLM_NUM_CTX},
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"].strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama error {e.code}: is the model pulled? run `ollama pull {model}`") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise RuntimeError(f"Cannot reach Ollama at {url} ({e}). Start it with `ollama serve`.") from e


_SECTION = re.compile(r"[Ss]ection\s+(\d+[A-Za-z]?(?:\([a-z]\))?)")


def unsupported_citations(answer: str, sources: list[dict]) -> list[str]:
    """Section numbers the answer cites that are not among the retrieved provisions
    (a cheap hallucinated-citation flag; the human review is still required)."""
    allowed = {m for s in sources for m in _SECTION.findall(s["label"])}
    cited = set(_SECTION.findall(answer))
    return sorted(c for c in cited if c not in allowed)


def is_abstention(text: str) -> bool:
    t = text.lower()
    return config.ABSTAIN_PHRASE.lower().rstrip(".") in t or "does not contain enough evidence" in t


class PolicyLensRAG:
    def __init__(self, chunks, retriever, reranker=None, generate_fn=None, tau=None,
                 k: int = config.TOP_K):
        self.chunks, self.retriever, self.reranker = chunks, retriever, reranker
        self.generate_fn = generate_fn or ollama_generate
        self.tau, self.k = tau, k

    def _source(self, rank: int, hit) -> dict:
        c = self.chunks[hit.idx]
        return {"rank": rank, "chunk_id": c.chunk_id, "provision_id": c.provision_id,
                "label": c.label, "page": c.page_number, "source_url": c.source_url,
                "text": c.text, "score": round(float(hit.score), 4)}

    def answer(self, question: str, generate: bool = True) -> dict:
        timings = {}
        t0 = time.perf_counter()
        cands = self.retriever.search(question, config.DEPTH)
        timings["retrieve_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        reranked = False
        if self.reranker and cands:
            t1 = time.perf_counter()
            top = self.reranker.rerank(question, cands, top_k=self.k)
            timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            reranked = True
        else:
            top = cands[:self.k]

        sources = [self._source(i, h) for i, h in enumerate(top, 1)]
        result = {"question": question, "answer": None, "abstained": False, "abstain_reason": None,
                  "unsupported_citations": [], "sources": sources, "reranked": reranked,
                  "timings_ms": timings, "error": None, "disclaimer": config.DISCLAIMER}

        # Abstention gate 1: nothing retrieved, or best reranker score below tau (tuned on dev)
        if not top or (reranked and self.tau is not None and top[0].score < self.tau):
            result.update(answer=config.ABSTAIN_PHRASE, abstained=True,
                          abstain_reason="no_results" if not top else "score_below_threshold")
            return result
        if not generate:
            return result

        t2 = time.perf_counter()
        try:
            raw = self.generate_fn(build_prompt(question, sources))
        except Exception as e:                                   # keep sources usable if the LLM fails
            result["error"] = str(e)
            timings["generate_ms"] = round((time.perf_counter() - t2) * 1000, 1)
            return result
        timings["generate_ms"] = round((time.perf_counter() - t2) * 1000, 1)

        # Abstention gate 2: the model itself says the evidence is insufficient
        if is_abstention(raw):
            result.update(answer=config.ABSTAIN_PHRASE, abstained=True, abstain_reason="model_abstained")
        else:
            result["answer"] = raw
            result["unsupported_citations"] = unsupported_citations(raw, sources)
        return result