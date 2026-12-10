import { useEffect, useState } from "react";

const METHODS = [
  { id: "bm25", label: "Keyword (BM25)" },
  { id: "dense", label: "Semantic (Sentence-BERT)" },
  { id: "hybrid", label: "Hybrid (RRF)" },
];

const EXAMPLES = [
  "Can a public employee accept a gift from a business their office regulates?",
  "What must public officials file every year?",
  "Which law penalizes plunder?",
];

function SourceCard({ s }) {
  const [open, setOpen] = useState(false);
  const long = s.text.length > 450;
  const text = open || !long ? s.text : s.text.slice(0, 450) + "…";
  return (
    <article className="source">
      <header>
        <span className="rank">{s.rank}</span>
        <div>
          <h4>{s.label}</h4>
          <small>
            {s.page ? `page ${s.page} · ` : ""}score {s.score}
            {s.provision_id ? ` · ${s.provision_id}` : ""}
          </small>
        </div>
      </header>
      <p>{text}</p>
      <footer>
        {long && (
          <button className="link" onClick={() => setOpen(!open)}>
            {open ? "Show less" : "Show full provision"}
          </button>
        )}
        {s.source_url && (
          <a href={s.source_url} target="_blank" rel="noreferrer">
            Open official source ↗
          </a>
        )}
      </footer>
    </article>
  );
}

export default function App() {
  const [info, setInfo] = useState(null);
  const [question, setQuestion] = useState("");
  const [method, setMethod] = useState("hybrid");
  const [rerank, setRerank] = useState(false);
  const [generate, setGenerate] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetch("/api/info")
      .then((r) => r.json())
      .then((d) => {
        setInfo(d);
        setMethod(d.default_method);
        setRerank(d.default_rerank);
      })
      .catch(() => setError("Cannot reach the PolicyLens API. Is the backend running?"));
  }, []);

  async function ask(q = question) {
    if (q.trim().length < 3) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, method, rerank, generate }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || `Request failed (${r.status})`);
      setResult(await r.json());
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  }

  const t = result?.timings_ms || {};
  return (
    <div className="page">
      <header className="top">
        <h1>PolicyLens</h1>
        <p>Evidence-grounded answers from Philippine government accountability policies</p>
      </header>

      <div className="disclaimer">
        {info?.disclaimer || "PolicyLens is an information-access tool, not legal advice."}
      </div>

      <section className="ask">
        <textarea
          value={question}
          placeholder="Ask a question about a policy, e.g. gifts, asset declarations, procurement…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              ask();
            }
          }}
          rows={3}
        />
        <div className="examples">
          {EXAMPLES.map((ex) => (
            <button key={ex} className="chip" onClick={() => { setQuestion(ex); ask(ex); }}>
              {ex}
            </button>
          ))}
        </div>

        <div className="options">
          <label>
            Retrieval method
            <select value={method} onChange={(e) => setMethod(e.target.value)}>
              {METHODS.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
            Cross-encoder reranking
          </label>
          <label className="check">
            <input type="checkbox" checked={generate} onChange={(e) => setGenerate(e.target.checked)} />
            Generate answer
          </label>
          <button className="primary" disabled={loading || question.trim().length < 3} onClick={() => ask()}>
            {loading ? "Searching…" : "Ask"}
          </button>
        </div>
      </section>

      {error && <div className="error">{error}</div>}

      {result && (
        <section className="result">
          {result.abstained ? (
            <div className="notice">
              <strong>Insufficient evidence.</strong> {result.answer}
              <br />
              <small>
                The closest provisions found are listed below, but they may not answer your question.
              </small>
            </div>
          ) : result.answer ? (
            <div className="answer">
              <h3>Answer</h3>
              <p>{result.answer}</p>
              {result.unsupported_citations.length > 0 && (
                <p className="warn">
                  ⚠ The answer mentions Section {result.unsupported_citations.join(", ")}, which is
                  not among the retrieved provisions. Verify before relying on it.
                </p>
              )}
            </div>
          ) : result.error ? (
            <div className="warn-box">
              Answer generation is unavailable ({result.error}). Retrieved provisions are shown below.
            </div>
          ) : null}

          <h3>Supporting provisions</h3>
          <div className="meta">
            {result.method} · {result.strategy}
            {result.reranked ? " · reranked" : ""} · retrieval {t.retrieve_ms ?? "–"} ms
            {t.rerank_ms != null ? ` · rerank ${t.rerank_ms} ms` : ""}
            {t.generate_ms != null ? ` · generation ${t.generate_ms} ms` : ""}
          </div>
          {result.sources.map((s) => (
            <SourceCard key={s.chunk_id} s={s} />
          ))}
        </section>
      )}

      <footer className="foot">
        {info && `${info.passages} passages · ${info.strategy} chunks · model ${info.llm_model}`}
      </footer>
    </div>
  );
}