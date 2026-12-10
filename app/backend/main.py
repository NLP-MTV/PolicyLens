"""FastAPI backend for PolicyLens (Stage 8).

Run from the repository root:
    uvicorn app.backend.main:app --reload --port 8000

Endpoints
    GET  /api/health   liveness + whether the LLM is reachable
    GET  /api/config   frozen configuration, available methods, disclaimer
    POST /api/search   retrieval only (works without Ollama)
    POST /api/ask      retrieval + (rerank) + cited answer or insufficient-evidence notice

If the built frontend exists (app/frontend/dist) it is served at "/".
Environment: POLICYLENS_METHOD, POLICYLENS_STRATEGY, POLICYLENS_RERANK=0|1,
             POLICYLENS_LLM, OLLAMA_URL, POLICYLENS_CORS (comma-separated origins).
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from policylens.rag import DISCLAIMER  # noqa: E402


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    method: Optional[Literal["bm25", "dense", "hybrid"]] = None
    rerank: Optional[bool] = None
    k: int = Field(default=5, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from policylens.service import PolicyLensService   # loads corpus, indexes, models once
    app.state.service = PolicyLensService()
    yield


app = FastAPI(title="PolicyLens API", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("POLICYLENS_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST"], allow_headers=["*"])


def svc(request: Request):
    return request.app.state.service


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "generator_available": svc(request).info()["generator_available"]}


@app.get("/api/config")
def get_config(request: Request):
    return svc(request).info()


@app.post("/api/search")
def search(body: QueryIn, request: Request):
    try:
        r = svc(request).retrieve(body.question, method=body.method, rerank=body.rerank, k=body.k)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"question": body.question, "method": r["method"], "rerank": r["rerank"],
            "passages": [p.to_dict() for p in r["passages"]], "timings": r["timings"],
            "disclaimer": DISCLAIMER}


@app.post("/api/ask")
def ask(body: QueryIn, request: Request):
    try:
        return svc(request).ask(body.question, method=body.method, rerank=body.rerank, k=body.k)
    except ValueError as e:
        raise HTTPException(400, str(e))


_dist = ROOT / "app" / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")