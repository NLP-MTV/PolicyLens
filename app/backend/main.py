"""PolicyLens API (Stage 8).

Run from the repo root:
    uvicorn app.backend.main:app --reload --port 8000
Environment variables (optional):
    POLICYLENS_STRATEGY=structure|fixed   POLICYLENS_METHOD=bm25|dense|hybrid
    POLICYLENS_RERANK=1|0                 (defaults come from results/selection.json)
    LLM_MODEL=qwen2.5:3b-instruct         OLLAMA_URL=http://localhost:11434
If app/frontend/dist exists (npm run build), it is served at "/" so one process serves everything.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from policylens import config
from policylens.service import PolicyLensService

if os.getenv("LLM_MODEL"):
    config.LLM_MODEL = os.environ["LLM_MODEL"]
if os.getenv("OLLAMA_URL"):
    config.OLLAMA_URL = os.environ["OLLAMA_URL"]

state: dict = {}


def _env_bool(name):
    v = os.getenv(name)
    return None if v is None else v.lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from policylens import rag
    # make the LLM settings above take effect for the default generator
    gen = lambda prompt: rag.ollama_generate(prompt, model=config.LLM_MODEL, url=config.OLLAMA_URL)
    state["svc"] = PolicyLensService(
        strategy=os.getenv("POLICYLENS_STRATEGY"), method=os.getenv("POLICYLENS_METHOD"),
        rerank=_env_bool("POLICYLENS_RERANK"), generate_fn=gen)
    yield
    state.clear()


app = FastAPI(title="PolicyLens", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    method: Optional[Literal["bm25", "dense", "hybrid"]] = None
    rerank: Optional[bool] = None
    generate: bool = True


@app.get("/api/health")
def health():
    return {"status": "ok", "ready": "svc" in state}


@app.get("/api/info")
def info():
    return state["svc"].info()


@app.post("/api/ask")
def ask(req: AskRequest):
    try:
        return state["svc"].ask(req.question, method=req.method, rerank=req.rerank,
                                generate=req.generate)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")