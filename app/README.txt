# PolicyLens web app (Stage 8)

FastAPI backend (`app/backend`) + React/Vite frontend (`app/frontend`). The backend uses the
configuration frozen by your experiments (`results/selection.json`) and the abstention threshold
from `results/abstention.json`, so the app runs the same pipeline you evaluated.

## One-time setup
```bash
pip install -r requirements-app.txt
ollama pull qwen2.5:3b-instruct          # 4-bit by default; skip if you only demo retrieval
python scripts/tune_abstention.py        # dev split only -> results/abstention.json
```

## Run (development, two terminals, from the repo root)
```bash
uvicorn app.backend.main:app --reload --port 8000
cd app/frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
```
Windows PowerShell works the same way. Make sure `ollama serve` is running for answers; without it the
app still shows retrieved provisions and reports that generation is unavailable.

## Single-process demo
```bash
cd app/frontend && npm run build && cd ../..
uvicorn app.backend.main:app --port 8000     # serves the built UI at http://localhost:8000
```

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `POLICYLENS_METHOD` / `POLICYLENS_STRATEGY` | from `selection.json` | default retriever and chunking |
| `POLICYLENS_RERANK` | `1` | `0` disables the cross-encoder (abstention then relies on the prompt only) |
| `POLICYLENS_LLM` | `qwen2.5:3b-instruct` | Ollama model tag |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `VITE_API_BASE` (frontend) | empty | backend URL if not proxied |

## Hosting note
Free tiers usually cannot run the LLM. Deploy the backend with `POLICYLENS_RERANK` as you decide and
point `OLLAMA_URL` at a machine that can run the model, or demo locally. Record latency and memory for Section 2.9.7.