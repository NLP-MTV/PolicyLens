import { useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_BASE || "";
const METHODS = [
  { id: "hybrid", label: "Hybrid" },
  { id: "bm25", label: "Keyword (BM25)" },
  { id: "dense", label: "Semantic" },
];
const EXAMPLES = [
  "Can a government employee take a present from a business their office regulates?",
  "What does Section 7(d) of RA 6713 prohibit?",
  "Which policies establish the accountability of public officials?",
];

async function post(path, body) {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

function Provision({ p, cited, active, innerRef }) {
  const [open, setOpen] = useState(false);
  const long = p.text.length > 520;
  const shown = open || !long ? p.text : p.text.slice(0, 520).trimEnd() + "…";
  return (
    <li ref={innerRef} className={`prov${cited ? " cited" : ""}${active ? " active" : ""}`} id={`prov-${p.rank}`}>
      <div className="gutter">
        <span className="sec">{p.section_label || `Passage ${p.rank}`}</span>
        <span className="rank">Result {p.rank}</span>
      </div>
      <div className="body">
        <h3>{p.document_title || p.document_id}</h3>
        {p.heading && <p className="heading">{p.heading}</p>}
        <p className="text">{shown}</p>
        {long && (
          <button className="link" onClick={() => setOpen(!open)}>
            {open ? "Show less" : "Show full text"}
          </button>
        )}
        <p className="meta">
          {cited && <span className="tag">Cited in answer</span>}
          {p.page != null && <span>Page {p.page}</span>}
          {p.rerank_score != null && <span>Rerank score {p.rerank_score.toFixed(2)}</span>}
          {p.source_url && (
            <a href={p.source_url} target="_blank" rel="noreferrer">
              Open official source
            </a>
          )}
        </p>
      </div>
    </li>
  );
}

export default function App() {
  const [cfg, setCfg] = useState(null);
  const [question, setQuestion] = useState("");
  const [method, setMethod] = useState("hybrid");
  const [rerank, setRerank] = useState(true);
  const [answerMode, setAnswerMode] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [active, setActive] = useState(null);
  const refs = useRef({});

  useEffect(() => {
    fetch(`${API}/api/config`)
      .then((r) => r.json())
      .then((c) => {
        setCfg(c);
        setMethod(c.method);
        setRerank(c.rerank_default);
        setAnswerMode(c.generator_available);
      })
      .catch(() => setError("Cannot reach the PolicyLens backend. Start it with: uvicorn app.backend.main:app"));
  }, []);

  async function submit(e, q = question) {
    e?.preventDefault();
    if (q.trim().length < 3) return;
    setBusy(true);
    setError("");
    setActive(null);
    try {
      const body = { question: q, method, rerank };
      setResult(await post(answerMode ? "/api/ask" : "/api/search", body));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  function jump(rank) {
    setActive(rank);
    refs.current[rank]?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  const cited = new Set(result?.cited || []);
  const t = result?.timings;

  return (
    <div className="page">
      <header>
        <h1>PolicyLens</h1>
        <p>Find the provision behind a question about Philippine government accountability policies.</p>
      </header>

      <form onSubmit={submit} className="ask">
        <label htmlFor="q">Your question</label>
        <textarea
          id="q" rows={3} value={question} maxLength={1000}
          placeholder="e.g. Can a public employee accept gifts from someone doing business with their office?"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(e); }}
        />
        <div className="controls">
          <fieldset>
            <legend>Retrieval method</legend>
            {METHODS.map((m) => (
              <label key={m.id} className="radio">
                <input type="radio" name="method" checked={method === m.id} onChange={() => setMethod(m.id)} />
                {m.label}
              </label>
            ))}
          </fieldset>
          <label className="check">
            <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
            Rerank with cross-encoder
          </label>
          <label className="check">
            <input type="checkbox" checked={answerMode} onChange={(e) => setAnswerMode(e.target.checked)} />
            Write a cited answer
          </label>
          <button type="submit" className="primary" disabled={busy || question.trim().length < 3}>
            {busy ? "Searching…" : "Search provisions"}
          </button>
        </div>
        {answerMode && cfg && !cfg.generator_available && (
          <p className="hint">The language model is not running, so only provisions will be shown. Start Ollama to enable answers.</p>
        )}
        <div className="examples">
          {EXAMPLES.map((ex) => (
            <button type="button" key={ex} className="chip" onClick={() => { setQuestion(ex); submit(null, ex); }}>
              {ex}
            </button>
          ))}
        </div>
      </form>

      {error && <div role="alert" className="error">{error}</div>}

      {result && (
        <main aria-live="polite">
          {(result.answer || result.generation_error) && (
            <section className={`answer${result.abstained ? " abstain" : ""}`}>
              {result.abstained ? (
                <>
                  <h2>Not enough evidence</h2>
                  <p>{result.answer}</p>
                </>
              ) : result.generation_error ? (
                <>
                  <h2>Answer unavailable</h2>
                  <p>The answer could not be generated ({result.generation_error}). The retrieved provisions are listed below.</p>
                </>
              ) : (
                <>
                  <h2>Answer</h2>
                  {result.answer.split(/\n{2,}/).map((para, i) => <p key={i}>{para}</p>)}
                  {result.cited.length > 0 && (
                    <p className="cites">
                      Cited:{" "}
                      {result.cited.map((r) => {
                        const p = result.passages.find((x) => x.rank === r);
                        return (
                          <button key={r} className="chip small" onClick={() => jump(r)}>
                            {p?.citation || `Result ${r}`}
                          </button>
                        );
                      })}
                    </p>
                  )}
                  {result.unverified_sections?.length > 0 && (
                    <p className="warn">
                      The answer mentions Section {result.unverified_sections.join(", ")}, which is not among the retrieved
                      provisions. Check it against the source.
                    </p>
                  )}
                </>
              )}
            </section>
          )}

          <section>
            <h2>Retrieved provisions</h2>
            <ol className="provs">
              {result.passages.map((p) => (
                <Provision key={p.rank} p={p} cited={cited.has(p.rank)} active={active === p.rank}
                           innerRef={(el) => (refs.current[p.rank] = el)} />
              ))}
            </ol>
            {result.passages.length === 0 && <p>No provisions were found for this question.</p>}
          </section>

          {t && (
            <p className="timing">
              {result.method} · retrieval {t.retrieve_ms} ms
              {result.rerank ? ` · rerank ${t.rerank_ms} ms` : ""}
              {t.generate_ms ? ` · generation ${(t.generate_ms / 1000).toFixed(1)} s` : ""}
            </p>
          )}
        </main>
      )}

      <footer>{result?.disclaimer || cfg?.disclaimer || "PolicyLens is not legal advice and does not replace professional legal interpretation."}</footer>
    </div>
  );
}