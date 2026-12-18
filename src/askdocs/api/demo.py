"""Minimal zero-dependency demo HTML page served at GET / (M7)."""

from __future__ import annotations

_DEMO_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Ask My Docs — Cited RAG Demo</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #162032;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.55;
    }
    main {
      max-width: 860px;
      margin: 0 auto;
      padding: 2rem 1.25rem 3.5rem;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      margin-bottom: 1.5rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid var(--border);
    }
    h1 {
      margin: 0 0 0.25rem;
      font-size: 1.65rem;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
    }
    .header-meta {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      font-size: 0.85rem;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel);
      font-family: var(--mono);
      font-size: 0.78rem;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
    }
    .dot.ok { background: var(--ok); }
    .dot.degraded { background: var(--warn); }
    .dot.err { background: var(--err); }
    a {
      color: var(--accent);
      text-decoration: none;
    }
    a:hover { text-decoration: underline; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 1rem;
    }
    .sample-btn {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.35rem 0.75rem;
      font-size: 0.8rem;
      cursor: pointer;
      transition: border-color 0.15s ease;
    }
    .sample-btn:hover:not(:disabled) { border-color: var(--accent); }
    .sample-btn:disabled { opacity: 0.5; cursor: wait; }
    label {
      display: block;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 0.35rem;
    }
    textarea {
      width: 100%;
      min-height: 84px;
      resize: vertical;
      padding: 0.75rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      font-family: var(--sans);
      font-size: 0.96rem;
    }
    textarea:focus, input[type="number"]:focus {
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-top: 0.85rem;
    }
    .topk-wrap {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      font-size: 0.85rem;
      color: var(--muted);
    }
    input[type="number"] {
      width: 72px;
      padding: 0.4rem 0.5rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      font-family: var(--mono);
    }
    button.primary {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 0.55rem 1.25rem;
      font-weight: 600;
      font-size: 0.92rem;
      cursor: pointer;
    }
    button.primary:hover:not(:disabled) { background: var(--accent-hover); }
    button.primary:disabled { opacity: 0.55; cursor: wait; }
    .hidden { display: none; }
    .status-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      margin-bottom: 0.75rem;
    }
    .badge {
      display: inline-block;
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .badge.ok { background: rgba(34, 197, 94, 0.16); color: #86efac; }
    .badge.refused { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
    .answer-text {
      white-space: pre-wrap;
      font-size: 0.98rem;
      margin: 0 0 1.15rem;
    }
    .citations-title {
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin: 0 0 0.6rem;
    }
    .citation {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 8px;
      padding: 0.7rem 0.85rem;
      margin-bottom: 0.65rem;
    }
    .citation-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.5rem;
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--accent);
      margin-bottom: 0.4rem;
    }
    .citation-id { color: var(--muted); }
    .citation-quote {
      margin: 0;
      font-size: 0.88rem;
      color: var(--text);
      white-space: pre-wrap;
    }
    .telemetry {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.75rem 1.25rem;
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--border);
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--muted);
    }
    .copy-btn {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 6px;
      padding: 0.15rem 0.45rem;
      font-family: var(--mono);
      font-size: 0.74rem;
      cursor: pointer;
    }
    .copy-btn:hover { border-color: var(--accent); }
    .error-box {
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fecaca;
      border-radius: 10px;
      padding: 0.85rem 1rem;
      margin-bottom: 1.25rem;
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Ask My Docs</h1>
        <p class="subtitle">
          Langfuse &amp; Ragas documentation &middot; Hybrid retrieval,
          cross-encoder reranking &amp; enforced citations
        </p>
      </div>
      <div class="header-meta">
        <span class="pill" id="health-pill">
          <span class="dot" id="health-dot"></span>
          <span id="health-text">checking /health...</span>
        </span>
        <a href="/docs">OpenAPI /docs</a>
      </div>
    </header>

    <section class="card">
      <div class="samples" aria-label="Example questions">
        <button
          type="button"
          class="sample-btn"
          data-q="What is the default prompt cache TTL in Langfuse SDKs?"
        >Langfuse cache TTL</button>
        <button
          type="button"
          class="sample-btn"
          data-q="How does Ragas compute SemanticSimilarity without an LLM judge?"
        >Ragas SemanticSimilarity</button>
        <button
          type="button"
          class="sample-btn"
          data-q="Does Ragas have an official Rust SDK?"
        >Unanswerable (refusal test)</button>
      </div>

      <form id="ask-form">
        <label for="question">Question (Ctrl/Cmd + Enter to submit)</label>
        <textarea
          id="question"
          name="question"
          placeholder="Ask about Langfuse or Ragas docs..."
          required
        ></textarea>
        <div class="controls">
          <span class="topk-wrap">
            <label for="top-k" style="margin:0;">top_k</label>
            <input
              id="top-k"
              name="top_k"
              type="number"
              min="1"
              max="20"
              value="__DEFAULT_TOP_K__"
            />
          </span>
          <button type="submit" class="primary" id="submit-btn">Ask</button>
        </div>
      </form>
    </section>

    <div id="error-box" class="error-box hidden" role="alert"></div>

    <section id="result-card" class="card hidden" aria-live="polite">
      <div class="status-row">
        <span id="status-badge" class="badge ok">Cited answer</span>
        <span id="citation-count" class="subtitle"></span>
      </div>
      <p id="answer-text" class="answer-text"></p>
      <div id="citations-wrap">
        <h2 class="citations-title">Verified Citations</h2>
        <div id="citations-list"></div>
      </div>
      <div class="telemetry">
        <span id="meta-latency"></span>
        <span id="meta-tokens"></span>
        <span id="meta-cost"></span>
        <span>
          trace_id: <code id="meta-trace"></code>
          <button type="button" class="copy-btn" id="copy-trace-btn">copy</button>
        </span>
      </div>
    </section>
  </main>

  <script>
    const form = document.getElementById("ask-form");
    const questionEl = document.getElementById("question");
    const topKEl = document.getElementById("top-k");
    const submitBtn = document.getElementById("submit-btn");
    const errorBox = document.getElementById("error-box");
    const resultCard = document.getElementById("result-card");
    const statusBadge = document.getElementById("status-badge");
    const citationCount = document.getElementById("citation-count");
    const answerText = document.getElementById("answer-text");
    const citationsWrap = document.getElementById("citations-wrap");
    const citationsList = document.getElementById("citations-list");
    const metaLatency = document.getElementById("meta-latency");
    const metaTokens = document.getElementById("meta-tokens");
    const metaCost = document.getElementById("meta-cost");
    const metaTrace = document.getElementById("meta-trace");
    const copyTraceBtn = document.getElementById("copy-trace-btn");

    async function loadHealth() {
      const dot = document.getElementById("health-dot");
      const text = document.getElementById("health-text");
      try {
        const res = await fetch("/health");
        const data = await res.json();
        dot.className = "dot " + (data.status === "ok" ? "ok" : "degraded");
        text.textContent = "health: " + data.status;
      } catch (_err) {
        dot.className = "dot err";
        text.textContent = "health: unreachable";
      }
    }

    function showError(message) {
      errorBox.textContent = message;
      errorBox.classList.remove("hidden");
    }

    function clearError() {
      errorBox.textContent = "";
      errorBox.classList.add("hidden");
    }

    function renderResult(data) {
      resultCard.classList.remove("hidden");
      if (data.refused) {
        statusBadge.textContent = "Refused";
        statusBadge.className = "badge refused";
      } else {
        statusBadge.textContent = "Cited answer";
        statusBadge.className = "badge ok";
      }
      const count = Array.isArray(data.citations) ? data.citations.length : 0;
      citationCount.textContent = count + (count === 1 ? " citation" : " citations");
      answerText.textContent = data.answer || "";

      citationsList.textContent = "";
      if (count > 0) {
        citationsWrap.classList.remove("hidden");
        for (const item of data.citations) {
          const box = document.createElement("article");
          box.className = "citation";

          const head = document.createElement("div");
          head.className = "citation-head";
          const docSpan = document.createElement("span");
          docSpan.textContent = item.doc;
          const idSpan = document.createElement("span");
          idSpan.className = "citation-id";
          idSpan.textContent = "#" + item.chunk_id;
          head.appendChild(docSpan);
          head.appendChild(idSpan);

          const quote = document.createElement("blockquote");
          quote.className = "citation-quote";
          quote.textContent = item.quote;

          box.appendChild(head);
          box.appendChild(quote);
          citationsList.appendChild(box);
        }
      } else {
        citationsWrap.classList.add("hidden");
      }

      const usage = data.usage || {};
      metaLatency.textContent = "latency: " + data.latency_ms + " ms";
      metaTokens.textContent =
        "tokens: " + (usage.prompt_tokens || 0) + " in / "
        + (usage.completion_tokens || 0) + " out";
      const cost = typeof usage.cost_usd === "number" ? usage.cost_usd.toFixed(5) : "0.00000";
      metaCost.textContent = "cost: $" + cost;
      metaTrace.textContent = data.trace_id || "";
    }

    const sampleBtns = Array.from(document.querySelectorAll(".sample-btn"));

    function setLoading(loading) {
      submitBtn.disabled = loading;
      submitBtn.textContent = loading ? "Retrieving & generating..." : "Ask";
      for (const btn of sampleBtns) {
        btn.disabled = loading;
      }
    }

    async function submitQuestion() {
      if (submitBtn.disabled) return;
      const question = questionEl.value.trim();
      if (!question) {
        showError("Please enter a question.");
        return;
      }
      clearError();
      setLoading(true);
      try {
        const topK = Number.parseInt(topKEl.value, 10);
        const payload = { question };
        if (Number.isInteger(topK) && topK >= 1 && topK <= 20) {
          payload.top_k = topK;
        }
        const res = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const body = await res.json();
        if (!res.ok) {
          const detail = typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail || body);
          showError("Request failed (" + res.status + "): " + detail);
          return;
        }
        renderResult(body);
      } catch (err) {
        showError("Network error: " + String(err));
      } finally {
        setLoading(false);
      }
    }

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      submitQuestion();
    });

    questionEl.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        submitQuestion();
      }
    });

    for (const btn of sampleBtns) {
      btn.addEventListener("click", () => {
        if (submitBtn.disabled) return;
        questionEl.value = btn.dataset.q || "";
        submitQuestion();
      });
    }

    copyTraceBtn.addEventListener("click", async () => {
      const traceId = metaTrace.textContent || "";
      if (!traceId || !navigator.clipboard) return;
      await navigator.clipboard.writeText(traceId);
      copyTraceBtn.textContent = "copied";
      setTimeout(() => { copyTraceBtn.textContent = "copy"; }, 1200);
    });

    loadHealth();
  </script>
</body>
</html>
"""


def render_demo_html(*, default_top_k: int) -> str:
    """Render the self-contained minimal demo page HTML with the configured default top_k."""
    clamped_top_k = max(1, min(20, default_top_k))
    return _DEMO_HTML_TEMPLATE.replace("__DEFAULT_TOP_K__", str(clamped_top_k))
