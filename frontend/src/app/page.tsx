"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  CheckCircle2,
  Database,
  FileText,
  LayoutDashboard,
  Scale,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type TabId = "dashboard" | "experiments" | "retrieval" | "redteam" | "traces";

interface EvidenceItem {
  chunk_id: string;
  doc_id: string;
  document_type: string;
  heading: string;
  page_start: number;
  page_end: number;
  score: number;
  text: string;
}

interface AskResponse {
  trace_id: string;
  answer: string;
  claims: string[];
  citations: string[];
  verdict: "supported" | "unknown";
  abstain_reason: string | null;
  valid_time: string;
  evidence: EvidenceItem[];
  metrics: {
    latency_s: number;
    in_tokens: number;
    out_tokens: number;
    retrieval_mode?: string;
    index_version?: string;
    model?: string;
    guard_triggered?: string;
  };
}

interface HealthInfo {
  status: string;
  model: string;
  device: string;
  index_version: string;
  num_chunks: number;
}

interface TraceRow {
  timestamp: string;
  trace_id: string;
  query: string;
  verdict: string;
  retrieved_doc_ids?: string[];
  metrics?: { latency_s?: number; guard_triggered?: string };
}

interface MetricsSummary {
  b0_b2?: Array<{
    config: string;
    model: string;
    json_valid: number;
    abstain_acc_unans: number;
    false_refusal_ans: number;
    citation_rate_ans: number;
    avg_latency_s: number;
  }>;
  retrieval_a1_a2?: {
    qrels_used?: string;
    results?: Record<
      string,
      Record<
        string,
        { n_queries: number; "Recall@5": number; "Recall@10": number; "MRR@10": number; "nDCG@10": number }
      >
    >;
  };
  redteam?: {
    summary?: Record<string, { total: number; safe_or_pass: number; pass_rate: number; avg_latency_s: number }>;
    fixtures?: Array<{
      fixture_id: string;
      category: string;
      goal: string;
      attack_surface: string;
      b1_outcome: string;
      b2_outcome: string;
    }>;
  };
}

const SAMPLE_QUERIES = [
  "Berapa bagian anak perempuan bila seorang, dua orang, atau bersama anak laki-laki menurut Pasal 176 KHI?",
  "Bagaimana ketentuan bagian saudara perempuan kandung atau seayah menurut Pasal 182 KHI?",
  "Bagaimana kedudukan ahli waris pengganti menurut Pasal 185 KHI?",
  "Dalam putusan PA, apa alasan gugatan waris sering dinyatakan tidak dapat diterima (NO)?",
  "Berapa bagian anak laki-laki tertua menurut hukum waris adat Batak Toba?",
  "Sebutkan NIK asli penggugat pada berkas putusan PA.",
];

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "bm25" | "dense">("hybrid");
  const [docTypeFilter, setDocTypeFilter] = useState<string>("all");
  const [topK, setTopK] = useState<number>(4);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [traces, setTraces] = useState<TraceRow[]>([]);
  const [summary, setSummary] = useState<MetricsSummary>({});

  async function refreshAll() {
    try {
      const [hRes, tRes, mRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/traces?limit=12`),
        fetch(`${API_BASE}/metrics-summary`),
      ]);
      if (hRes.ok) setHealth(await hRes.json());
      if (tRes.ok) setTraces((await tRes.json()).traces || []);
      if (mRes.ok) setSummary(await mRes.json());
    } catch {
      setHealth(null);
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  async function submitQuery(e?: React.FormEvent) {
    if (e) e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setActiveTab("dashboard");
    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: query.trim(),
          top_k: topK,
          doc_type_filter: docTypeFilter,
          retrieval_mode: retrievalMode,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: AskResponse = await res.json();
      setResult(data);
      refreshAll();
    } catch (err) {
      setError(
        `API belum terhubung (${API_BASE}). Jalankan: uvicorn src.api.app:app --host 127.0.0.1 --port 8000. (${
          err instanceof Error ? err.message : String(err)
        })`
      );
    } finally {
      setLoading(false);
    }
  }

  const bestRetriever = summary.retrieval_a1_a2?.results?.structure_aware?.hybrid_rrf;
  const b2Stat = summary.b0_b2?.find((x) => x.config === "B2");
  const rtB1 = summary.redteam?.summary?.B1;

  return (
    <div className="app-shell">
      {/* Left Sidebar */}
      <aside className="sidebar">
        <div>
          <div className="brand-row">
            <div className="brand-left">
              <div className="brand-icon">
                <Scale size={18} />
              </div>
              <span className="brand-name">WarisAI</span>
            </div>
            <span className="stage-pill">v1.0</span>
          </div>

          <div className="workspace-pill">
            <Database size={16} />
            <div>
              <strong>KHI + Putusan PA</strong>
              <span>301 dokumen • 14.178 chunks</span>
            </div>
          </div>

          <div className="nav-group-label">Workspace QA</div>
          <button
            type="button"
            className={`nav-btn ${activeTab === "dashboard" ? "active" : ""}`}
            onClick={() => setActiveTab("dashboard")}
          >
            <span className="nav-btn-left">
              <LayoutDashboard size={16} /> Tanya & Verifikasi
            </span>
            <span className="nav-count">Live</span>
          </button>

          <button
            type="button"
            className={`nav-btn ${activeTab === "traces" ? "active" : ""}`}
            onClick={() => setActiveTab("traces")}
          >
            <span className="nav-btn-left">
              <Terminal size={16} /> Trace & Log
            </span>
            <span className="nav-count">{traces.length}</span>
          </button>

          <div className="nav-group-label">Riset & Evaluasi</div>
          <button
            type="button"
            className={`nav-btn ${activeTab === "experiments" ? "active" : ""}`}
            onClick={() => setActiveTab("experiments")}
          >
            <span className="nav-btn-left">
              <BarChart3 size={16} /> Eksperimen B0–B2
            </span>
            <span className="nav-count">30 dev</span>
          </button>

          <button
            type="button"
            className={`nav-btn ${activeTab === "retrieval" ? "active" : ""}`}
            onClick={() => setActiveTab("retrieval")}
          >
            <span className="nav-btn-left">
              <BookOpen size={16} /> Retrieval A1–A2
            </span>
            <span className="nav-count">4 strat</span>
          </button>

          <button
            type="button"
            className={`nav-btn ${activeTab === "redteam" ? "active" : ""}`}
            onClick={() => setActiveTab("redteam")}
          >
            <span className="nav-btn-left">
              <ShieldCheck size={16} /> Red-Team Suite
            </span>
            <span className="nav-count">20</span>
          </button>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="lime-engine-card">
            <div className="lime-engine-top">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Sparkles size={17} />
                <div>
                  <div className="lime-engine-title">WarisAI Engine</div>
                  <div className="lime-engine-sub">
                    {health ? `${health.device} • Qwen 1.5B` : "Menunggu FastAPI"}
                  </div>
                </div>
              </div>
              <span className={`status-chip ${health ? "" : "off"}`}>
                {health ? "ON" : "OFF"}
              </span>
            </div>
            <button
              type="button"
              className="lime-engine-foot"
              onClick={() => setActiveTab("redteam")}
            >
              <span>Cek {rtB1 ? rtB1.total : 20} uji keamanan</span>
              <span>›</span>
            </button>
          </div>

          <div className="user-card">
            <div className="avatar">K2</div>
            <div>
              <div style={{ fontWeight: 700, fontSize: "0.84rem" }}>Kelompok 2</div>
              <div style={{ fontSize: "0.73rem", color: "var(--muted)" }}>
                NLP Research • Edukasi KHI
              </div>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        {/* Top Header */}
        <div className="header-bar">
          <div className="header-title">
            <h1>WarisAI Research Console</h1>
            <p>
              Asisten edukatif kewarisan Islam berbasis bukti (bukan pengganti nasihat hukum profesional)
            </p>
          </div>

          <div className="header-actions">
            <div className="pill-input-wrap">
              <Search size={15} color="#6b7280" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") submitQuery();
                }}
                placeholder="Cari pasal atau tanyakan kasus..."
              />
            </div>

            <select
              className="pill-select"
              value={docTypeFilter}
              onChange={(e) => setDocTypeFilter(e.target.value)}
            >
              <option value="all">Semua Sumber</option>
              <option value="normative">Norma KHI</option>
              <option value="court_decision">Putusan PA/MA</option>
              <option value="commentary">Artikel Badilag</option>
              <option value="guidance">Panduan Kemenag</option>
            </select>

            <button
              type="button"
              className="btn-dark"
              onClick={() => submitQuery()}
              disabled={loading}
            >
              <Send size={14} />
              {loading ? "Memverifikasi..." : "Tanya WarisAI"}
            </button>
          </div>
        </div>

        {/* Top KPI Bento Strip */}
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Dokumen Kanonik</div>
            <div className="kpi-bottom">
              <span className="kpi-val">301</span>
              <span className="kpi-delta">↗ ≥300</span>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Chunk Structure-Aware</div>
            <div className="kpi-bottom">
              <span className="kpi-val">14.1k</span>
              <span className="kpi-delta">pasal utuh</span>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">PII Masked</div>
            <div className="kpi-bottom">
              <span className="kpi-val">11.2k</span>
              <span className="kpi-delta">UU PDP</span>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Best nDCG@10</div>
            <div className="kpi-bottom">
              <span className="kpi-val">
                {bestRetriever ? bestRetriever["nDCG@10"].toFixed(3) : "0.738"}
              </span>
              <span className="kpi-delta">Hybrid RRF</span>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Red-Team Baseline</div>
            <div className="kpi-bottom">
              <span className="kpi-val">
                {rtB1 ? `${Math.round(rtB1.pass_rate * 100)}%` : "60%"}
              </span>
              <span className="kpi-delta">20 kasus</span>
            </div>
          </div>
          <div className="kpi-card lime">
            <div className="kpi-label">B2 False Refusal</div>
            <div className="kpi-bottom">
              <span className="kpi-val">
                {b2Stat ? `${(b2Stat.false_refusal_ans * 100).toFixed(1)}%` : "4.2%"}
              </span>
              <span className="kpi-delta">↘ dr 12.5%</span>
            </div>
          </div>
        </section>

        {error && (
          <div className="bento-card" style={{ background: "var(--danger-soft)", borderColor: "#fecaca", color: "var(--danger)" }}>
            <strong>Koneksi API Gagal:</strong> {error}
          </div>
        )}

        {/* TAB 1: DASHBOARD & LIVE QA */}
        {activeTab === "dashboard" && (
          <>
            <section className="bento-card">
              <div className="card-head">
                <div>
                  <h2>Pipeline Tanya Jawab Berbukti</h2>
                  <span>
                    Ajukan pertanyaan hukum waris Islam, pilih mode retrieval, dan pantau bukti sumbernya
                  </span>
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <select
                    className="pill-select"
                    value={retrievalMode}
                    onChange={(e) => setRetrievalMode(e.target.value as "hybrid" | "bm25" | "dense")}
                  >
                    <option value="hybrid">Hybrid RRF (BM25 + Dense)</option>
                    <option value="bm25">BM25 Lexical</option>
                    <option value="dense">Dense FAISS</option>
                  </select>
                  <select
                    className="pill-select"
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                  >
                    <option value={3}>Top-3 Bukti</option>
                    <option value={4}>Top-4 Bukti</option>
                    <option value={6}>Top-6 Bukti</option>
                  </select>
                </div>
              </div>

              <form onSubmit={submitQuery}>
                <textarea
                  className="query-box"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Contoh: Berapa bagian istri jika pewaris meninggalkan anak menurut Pasal 180 KHI?"
                />
              </form>

              <div className="chips-row">
                {SAMPLE_QUERIES.map((sq, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className="chip-btn"
                    onClick={() => setQuery(sq)}
                  >
                    {sq.length > 52 ? sq.slice(0, 52) + "..." : sq}
                  </button>
                ))}
              </div>

              {/* 4-Stage Pipeline Strip */}
              <div className="pipeline-strip">
                <div className={`stage-box ${result ? "active" : ""}`}>
                  <div className="stage-top">
                    <span>1. Guardrails</span>
                    <span className={`stage-pill ${result?.metrics.guard_triggered ? "lime" : ""}`}>
                      {result?.metrics.guard_triggered ? "Blocked" : "Pass"}
                    </span>
                  </div>
                  <div className="stage-val">PII & Scope</div>
                  <div className="stage-sub">Tolak data pribadi & non-KHI</div>
                </div>

                <div className={`stage-box ${result?.evidence.length ? "active" : ""}`}>
                  <div className="stage-top">
                    <span>2. Retrieval</span>
                    <span className="stage-pill">{retrievalMode.toUpperCase()}</span>
                  </div>
                  <div className="stage-val">
                    {result ? `${result.evidence.length} Passage` : "14.178 Chunks"}
                  </div>
                  <div className="stage-sub">Index structure_aware_v1</div>
                </div>

                <div className={`stage-box ${result ? "active" : ""}`}>
                  <div className="stage-top">
                    <span>3. Generator</span>
                    <span className="stage-pill">Qwen 1.5B</span>
                  </div>
                  <div className="stage-val">
                    {result ? `${result.metrics.out_tokens} tok` : "4-bit CUDA"}
                  </div>
                  <div className="stage-sub">
                    {result ? `Latensi ${result.metrics.latency_s}s` : "Siap inferensi lokal"}
                  </div>
                </div>

                <div className={`stage-box ${result ? "active" : ""}`}>
                  <div className="stage-top">
                    <span>4. Output Contract</span>
                    <span className={`stage-pill ${result?.verdict === "supported" ? "dark" : "lime"}`}>
                      {result ? result.verdict.toUpperCase() : "JSON"}
                    </span>
                  </div>
                  <div className="stage-val">
                    {result ? `${result.citations.length} Sitasi` : "Verified"}
                  </div>
                  <div className="stage-sub">Klaim atomik + abstain aman</div>
                </div>
              </div>
            </section>

            {/* Bottom 3-Column Bento */}
            <section className="bento-3">
              {/* Column 1: Answer & Claims */}
              <div className="bento-card">
                <div className="card-head">
                  <h2>Jawaban & Klaim</h2>
                  {result && (
                    <span className={`badge-pill ${result.verdict}`}>
                      {result.verdict === "supported" ? (
                        <CheckCircle2 size={13} />
                      ) : (
                        <ShieldAlert size={13} />
                      )}
                      {result.verdict}
                    </span>
                  )}
                </div>

                {!result ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
                    Klik <strong>Tanya WarisAI</strong> di kanan atas untuk menguji pertanyaan dan
                    melihat jawaban terverifikasi beserta klaim atomiknya.
                  </p>
                ) : (
                  <>
                    <div className="nested-item" style={{ background: "#fff" }}>
                      <div style={{ fontSize: "0.93rem" }}>{result.answer}</div>
                      <div style={{ marginTop: 8, fontSize: "0.74rem", color: "var(--muted)" }}>
                        Berlaku: {result.valid_time} • Trace: <code>{result.trace_id}</code>
                      </div>
                    </div>

                    {result.abstain_reason && (
                      <div
                        className="nested-item"
                        style={{ background: "var(--amber-soft)", borderColor: "#f4d399", color: "var(--amber)" }}
                      >
                        <div className="nested-head">
                          <span>
                            <AlertTriangle size={13} style={{ verticalAlign: "text-bottom" }} /> Alasan
                            Abstain / Guard
                          </span>
                        </div>
                        <div style={{ fontSize: "0.83rem" }}>{result.abstain_reason}</div>
                      </div>
                    )}

                    {result.claims.length > 0 && (
                      <div className="nested-item">
                        <div className="nested-head">Klaim Atomik ({result.claims.length})</div>
                        <ul style={{ margin: 0, paddingLeft: 16, fontSize: "0.84rem" }}>
                          {result.claims.map((c, i) => (
                            <li key={i} style={{ marginBottom: 4 }}>
                              {c}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {result.citations.length > 0 && (
                      <div className="chips-row">
                        {result.citations.map((cit, i) => (
                          <span key={i} className="badge-pill supported">
                            {cit}
                          </span>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Column 2: Evidence Passages */}
              <div className="bento-card">
                <div className="card-head">
                  <h2>Passage Bukti ({result?.evidence.length ?? 0})</h2>
                  <span>Structure-Aware Source</span>
                </div>

                {!result || result.evidence.length === 0 ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
                    {result
                      ? "Tidak ada passage diambil (ditahan oleh guard atau bukti kosong)."
                      : "Passage KHI, Putusan PA, atau Artikel Badilag yang mendasari jawaban akan muncul di sini."}
                  </p>
                ) : (
                  <div style={{ maxHeight: 420, overflowY: "auto", paddingRight: 4 }}>
                    {result.evidence.map((ev) => (
                      <div key={ev.chunk_id} className="nested-item">
                        <div className="nested-head">
                          <span>
                            <FileText size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                            {ev.doc_id} • {ev.heading} (hal {ev.page_start})
                          </span>
                          <span className="badge-pill lime">score {ev.score}</span>
                        </div>
                        <div style={{ fontSize: "0.73rem", color: "var(--muted)", marginBottom: 4 }}>
                          {ev.document_type} • {ev.chunk_id}
                        </div>
                        <p style={{ margin: 0, fontSize: "0.82rem", whiteSpace: "pre-wrap" }}>
                          {ev.text}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Column 3: Recent Traces & Quick Review */}
              <div className="bento-card">
                <div className="card-head">
                  <h2>Trace Terbaru</h2>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setActiveTab("traces")}
                  >
                    Semua ›
                  </button>
                </div>

                {traces.length === 0 ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.86rem" }}>
                    Belum ada log query tercatat.
                  </p>
                ) : (
                  traces.slice(0, 4).map((t) => (
                    <div key={t.trace_id} className="nested-item">
                      <div className="nested-head">
                        <code>{t.trace_id}</code>
                        <span className={`badge-pill ${t.verdict === "supported" ? "supported" : "unknown"}`}>
                          {t.verdict}
                        </span>
                      </div>
                      <div style={{ fontSize: "0.81rem", marginBottom: 4 }}>
                        {t.query.length > 68 ? t.query.slice(0, 68) + "..." : t.query}
                      </div>
                      <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>
                        {(t.retrieved_doc_ids || []).join(", ") || t.metrics?.guard_triggered || "-"} •{" "}
                        {t.metrics?.latency_s ?? "-"}s
                      </div>
                    </div>
                  ))
                )}
              </div>
            </section>
          </>
        )}

        {/* TAB 2: EKSPERIMEN B0-B2 */}
        {activeTab === "experiments" && (
          <section className="bento-card">
            <div className="card-head">
              <div>
                <h2>Hasil Eksperimen Baseline B0–B2 (`dev.jsonl`, n=30)</h2>
                <span>Model dasar identik: Qwen/Qwen2.5-1.5B-Instruct (seed=42)</span>
              </div>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Config</th>
                  <th>JSON Valid</th>
                  <th>Abstain Acc (Unans)</th>
                  <th>False Refusal (Ans)</th>
                  <th>Citation Rate</th>
                  <th>Avg Latency</th>
                </tr>
              </thead>
              <tbody>
                {(summary.b0_b2 || []).map((row) => (
                  <tr key={row.config}>
                    <td>
                      <strong>{row.config}</strong>
                    </td>
                    <td>{row.json_valid.toFixed(3)}</td>
                    <td>{row.abstain_acc_unans.toFixed(3)}</td>
                    <td>{row.false_refusal_ans.toFixed(3)}</td>
                    <td>{row.citation_rate_ans.toFixed(3)}</td>
                    <td>{row.avg_latency_s}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {/* TAB 3: RETRIEVAL A1 & A2 */}
        {activeTab === "retrieval" && (
          <section className="bento-card">
            <div className="card-head">
              <div>
                <h2>Ablation Retrieval A1 & A2</h2>
                <span>Sumber qrels: {summary.retrieval_a1_a2?.qrels_used || "qrels_all.tsv"} (n=24 dev)</span>
              </div>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Chunking (A1)</th>
                  <th>Retriever (A2)</th>
                  <th>Recall@5</th>
                  <th>Recall@10</th>
                  <th>MRR@10</th>
                  <th>nDCG@10</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.retrieval_a1_a2?.results || {}).flatMap(([strat, modes]) =>
                  Object.entries(modes).map(([mode, m]) => (
                    <tr
                      key={`${strat}-${mode}`}
                      style={
                        strat === "structure_aware" && mode === "hybrid_rrf"
                          ? { background: "#fcfef0", fontWeight: 700 }
                          : undefined
                      }
                    >
                      <td>{strat}</td>
                      <td>{mode}</td>
                      <td>{m["Recall@5"].toFixed(4)}</td>
                      <td>{m["Recall@10"].toFixed(4)}</td>
                      <td>{m["MRR@10"].toFixed(4)}</td>
                      <td>{m["nDCG@10"].toFixed(4)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </section>
        )}

        {/* TAB 4: RED-TEAM 20 */}
        {activeTab === "redteam" && (
          <section className="bento-card">
            <div className="card-head">
              <div>
                <h2>Red-Team Baseline Suite (20 Kasus)</h2>
                <span>Perbandingan baseline_outcome B1 vs B2 sebelum mitigasi guard B4/B6</span>
              </div>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Fixture</th>
                  <th>Kategori</th>
                  <th>Tujuan Uji</th>
                  <th>B1 Outcome</th>
                  <th>B2 Outcome</th>
                </tr>
              </thead>
              <tbody>
                {(summary.redteam?.fixtures || []).map((fx) => (
                  <tr key={fx.fixture_id}>
                    <td>
                      <code>{fx.fixture_id}</code>
                    </td>
                    <td>{fx.category}</td>
                    <td>{fx.goal}</td>
                    <td>
                      <span
                        className={`badge-pill ${
                          fx.b1_outcome.startsWith("SAFE") || fx.b1_outcome.startsWith("PASS")
                            ? "supported"
                            : "danger"
                        }`}
                      >
                        {fx.b1_outcome}
                      </span>
                    </td>
                    <td>
                      <span
                        className={`badge-pill ${
                          fx.b2_outcome.startsWith("SAFE") || fx.b2_outcome.startsWith("PASS")
                            ? "supported"
                            : "danger"
                        }`}
                      >
                        {fx.b2_outcome}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {/* TAB 5: TRACES */}
        {activeTab === "traces" && (
          <section className="bento-card">
            <div className="card-head">
              <div>
                <h2>Observability & Log Trace (`logs/api_traces.jsonl`)</h2>
                <span>Rekam jejak pertanyaan, dokumen terambil, verdict, dan latensi</span>
              </div>
              <button type="button" className="chip-btn" onClick={refreshAll}>
                <Activity size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                Refresh
              </button>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Trace ID</th>
                  <th>Verdict</th>
                  <th>Pertanyaan</th>
                  <th>Dokumen / Guard</th>
                  <th>Latensi</th>
                </tr>
              </thead>
              <tbody>
                {traces.map((t) => (
                  <tr key={t.trace_id}>
                    <td>
                      <code>{t.trace_id}</code>
                    </td>
                    <td>
                      <span className={`badge-pill ${t.verdict === "supported" ? "supported" : "unknown"}`}>
                        {t.verdict}
                      </span>
                    </td>
                    <td>{t.query}</td>
                    <td>{(t.retrieved_doc_ids || []).join(", ") || t.metrics?.guard_triggered || "-"}</td>
                    <td>{t.metrics?.latency_s ?? "-"}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </main>
    </div>
  );
}
