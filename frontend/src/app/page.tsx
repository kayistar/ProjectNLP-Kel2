"use client";

import { type FormEvent, useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  ChevronDown,
  ChevronRight,
  FileCheck2,
  FileText,
  History,
  Menu,
  MessageCircleQuestion,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  Users,
  X,
  type LucideIcon,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type TabId = "dashboard" | "experiments" | "retrieval" | "redteam" | "traces";
type RetrievalMode = "hybrid" | "bm25" | "dense";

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
        {
          n_queries: number;
          "Recall@5": number;
          "Recall@10": number;
          "MRR@10": number;
          "nDCG@10": number;
        }
      >
    >;
  };
  redteam?: {
    summary?: Record<
      string,
      { total: number; safe_or_pass: number; pass_rate: number; avg_latency_s: number }
    >;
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

const SUGGESTIONS = [
  {
    label: "Bagian anak perempuan",
    query:
      "Berapa bagian anak perempuan bila seorang, dua orang, atau bersama anak laki-laki menurut Pasal 176 KHI?",
  },
  {
    label: "Ahli waris pengganti",
    query: "Bagaimana kedudukan ahli waris pengganti menurut Pasal 185 KHI?",
  },
  {
    label: "Hak suami atau istri",
    query: "Berapa bagian suami atau istri menurut KHI jika pewaris memiliki anak?",
  },
  {
    label: "Pembagian untuk saudara",
    query: "Bagaimana ketentuan bagian saudara perempuan kandung menurut Pasal 182 KHI?",
  },
];

const NAV_ITEMS: { id: TabId; label: string; count?: string; icon: LucideIcon }[] = [
  { id: "dashboard", label: "Tanya WarisAI", count: "QA", icon: MessageCircleQuestion },
  { id: "traces", label: "Riwayat & Trace", icon: History },
  { id: "retrieval", label: "Pustaka & Retrieval", count: "A1–A2", icon: BookOpen },
  { id: "experiments", label: "Eksperimen", count: "B0–B2", icon: BarChart3 },
  { id: "redteam", label: "Batasan & Red-Team", icon: ShieldCheck },
];

const TAB_DETAILS: Record<Exclude<TabId, "dashboard">, { title: string; description: string }> = {
  traces: {
    title: "Riwayat & trace",
    description: "Jejak pertanyaan, dokumen yang ditemukan, status jawaban, dan latensi.",
  },
  retrieval: {
    title: "Pustaka & evaluasi retrieval",
    description: "Bandingkan strategi chunking dan retriever berdasarkan qrels evaluasi.",
  },
  experiments: {
    title: "Eksperimen baseline",
    description: "Ringkasan evaluasi format jawaban, abstain, sitasi, dan waktu respons.",
  },
  redteam: {
    title: "Batasan & red-team",
    description: "Kasus uji untuk memeriksa batasan sistem dan respons terhadap input berisiko.",
  },
};

function documentTypeLabel(value: string) {
  const labels: Record<string, string> = {
    normative: "Norma KHI",
    court_decision: "Putusan PA/MA",
    commentary: "Artikel / komentar",
    guidance: "Panduan",
  };
  return labels[value] || value;
}

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const [query, setQuery] = useState(SUGGESTIONS[0].query);
  const [submittedQuery, setSubmittedQuery] = useState(SUGGESTIONS[0].query);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [docTypeFilter, setDocTypeFilter] = useState("all");
  const [topK, setTopK] = useState(4);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [traces, setTraces] = useState<TraceRow[]>([]);
  const [summary, setSummary] = useState<MetricsSummary>({});
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [sourcesOpen, setSourcesOpen] = useState(true);

  async function refreshAll() {
    try {
      const [healthResponse, tracesResponse, summaryResponse] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/traces?limit=12`),
        fetch(`${API_BASE}/metrics-summary`),
      ]);

      if (healthResponse.ok) setHealth(await healthResponse.json());
      if (tracesResponse.ok) setTraces((await tracesResponse.json()).traces || []);
      if (summaryResponse.ok) setSummary(await summaryResponse.json());
    } catch {
      setHealth(null);
    }
  }

  useEffect(() => {
    void refreshAll();
  }, []);

  async function submitQuery(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    if (!query.trim()) return;

    const submittedQuestion = query.trim();
    setLoading(true);
    setError(null);
    setActiveTab("dashboard");
    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: submittedQuestion,
          top_k: topK,
          doc_type_filter: docTypeFilter,
          retrieval_mode: retrievalMode,
        }),
      });

      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setResult(await response.json());
      setSubmittedQuery(submittedQuestion);
      void refreshAll();
    } catch (requestError) {
      setError(
        `API belum terhubung (${API_BASE}). Jalankan backend WarisAI di port 8000. (${
          requestError instanceof Error ? requestError.message : String(requestError)
        })`,
      );
    } finally {
      setLoading(false);
    }
  }

  const engineDescription = health
    ? health.device === "retrieval_only"
      ? "Mode retrieval-only aktif"
      : `${health.device} · ${health.model.split("/").pop() || health.model}`
    : "Menunggu koneksi API";

  const handleTabChange = (tab: TabId) => {
    setActiveTab(tab);
    setMobileNavOpen(false);
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNavOpen ? "sidebar--open" : ""}`}>
        <div className="sidebar-top">
          <a className="brand" href="/" aria-label="WarisAI beranda">
            <span className="brand-mark">
              <Scale size={21} strokeWidth={2.2} />
            </span>
            <span className="brand-name">WarisAI</span>
            <span className="brand-beta">BETA</span>
          </a>
          <button
            type="button"
            className="mobile-close"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Tutup menu"
          >
            <X size={20} />
          </button>
        </div>

        <div className="corpus-card">
          <div className="corpus-icon">
            <BookOpen size={19} />
          </div>
          <div>
            <p className="eyebrow">Basis pengetahuan</p>
            <strong>KHI & Putusan PA</strong>
            <span>
              301 dokumen
              {health ? ` · ${health.num_chunks.toLocaleString("id-ID")} chunks` : " terverifikasi"}
            </span>
          </div>
          <FileCheck2 className="verified-icon" size={18} />
        </div>

        <nav className="sidebar-nav" aria-label="Navigasi utama">
          <p className="nav-label">Ruang kerja</p>
          {NAV_ITEMS.slice(0, 2).map((item) => {
            const Icon = item.icon;
            return (
              <button
                type="button"
                key={item.id}
                className={`nav-item ${activeTab === item.id ? "nav-item--active" : ""}`}
                onClick={() => handleTabChange(item.id)}
                aria-current={activeTab === item.id ? "page" : undefined}
              >
                <Icon size={19} />
                <span className="nav-item-label">{item.label}</span>
                {item.id === "traces" ? (
                  <span className="nav-item-count">{traces.length}</span>
                ) : (
                  <span className="nav-item-count">{item.count}</span>
                )}
              </button>
            );
          })}

          <p className="nav-label nav-label--second">Riset & evaluasi</p>
          {NAV_ITEMS.slice(2).map((item) => {
            const Icon = item.icon;
            return (
              <button
                type="button"
                key={item.id}
                className={`nav-item ${activeTab === item.id ? "nav-item--active" : ""}`}
                onClick={() => handleTabChange(item.id)}
                aria-current={activeTab === item.id ? "page" : undefined}
              >
                <Icon size={19} />
                <span className="nav-item-label">{item.label}</span>
                {item.count && <span className="nav-item-count">{item.count}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <Sparkles size={18} />
            <p>
              <strong>WarisAI Engine</strong>
              <span>{engineDescription}</span>
            </p>
            <i
              className={health ? "status-dot" : "status-dot status-dot--off"}
              aria-label={health ? "API aktif" : "API belum terhubung"}
            />
          </div>
          <div className="team">
            <span className="team-avatar">K2</span>
            <div>
              <strong>Kelompok 2</strong>
              <span>NLP · Edukasi KHI</span>
            </div>
            <Users size={17} />
          </div>
        </div>
      </aside>

      {mobileNavOpen && (
        <button
          type="button"
          className="nav-scrim"
          onClick={() => setMobileNavOpen(false)}
          aria-label="Tutup menu"
        />
      )}

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="menu-button"
            onClick={() => setMobileNavOpen(true)}
            aria-label="Buka menu"
          >
            <Menu size={21} />
          </button>
          <div className="topbar-context">
            <span className="topbar-kicker">WarisAI · Asisten edukatif</span>
            <span className="topbar-context-title">
              {activeTab === "dashboard" ? "Tanya berdasarkan bukti" : TAB_DETAILS[activeTab].title}
            </span>
          </div>
          <button
            type="button"
            className="history-button"
            onClick={() => handleTabChange("traces")}
          >
            <History size={17} />
            <span>Riwayat</span>
          </button>
          <div className="avatar" aria-label="Kelompok 2">
            K2
          </div>
        </header>

        <div className="content">
          {activeTab === "dashboard" ? (
            <>
              <section className="intro">
                <div>
                  <p className="kicker">
                    <span /> Asisten pembagian waris berbasis bukti
                  </p>
                  <h1>
                    Pahami bagian waris,
                    <br />
                    <em>tanpa tersesat pasal.</em>
                  </h1>
                  <p className="intro-copy">
                    Ajukan pertanyaan tentang kewarisan Islam. WarisAI merangkum jawaban dan
                    menunjukkan passage yang menjadi dasar.
                  </p>
                </div>
                <div className="intro-badge" aria-label="Basis pengetahuan terverifikasi">
                  <ShieldCheck size={21} />
                  <div>
                    <strong>301</strong>
                    <span>sumber terverifikasi</span>
                  </div>
                </div>
              </section>

              {error && (
                <div className="error-banner" role="alert">
                  <ShieldAlert size={18} />
                  <div>
                    <strong>Koneksi API bermasalah</strong>
                    <span>{error}</span>
                  </div>
                </div>
              )}

              <section className="question-card">
                <div className="question-label">
                  <span>
                    <Sparkles size={16} /> Tanyakan kasus Anda
                  </span>
                  <small>Jangan sertakan data pribadi</small>
                </div>

                <form onSubmit={submitQuery}>
                  <textarea
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    onKeyDown={(event) => {
                      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                        void submitQuery();
                      }
                    }}
                    aria-label="Pertanyaan pembagian waris"
                    placeholder="Contoh: Ayah meninggal dan meninggalkan istri, dua anak perempuan, dan satu anak laki-laki..."
                  />

                  <div className="question-options">
                    <label>
                      <span>Sumber</span>
                      <select
                        value={docTypeFilter}
                        onChange={(event) => setDocTypeFilter(event.target.value)}
                      >
                        <option value="all">Semua sumber</option>
                        <option value="normative">Norma KHI</option>
                        <option value="court_decision">Putusan PA/MA</option>
                        <option value="commentary">Artikel / komentar</option>
                        <option value="guidance">Panduan</option>
                      </select>
                    </label>
                    <label>
                      <span>Retrieval</span>
                      <select
                        value={retrievalMode}
                        onChange={(event) => setRetrievalMode(event.target.value as RetrievalMode)}
                      >
                        <option value="hybrid">Hybrid RRF</option>
                        <option value="bm25">BM25</option>
                        <option value="dense">Dense FAISS</option>
                      </select>
                    </label>
                    <label>
                      <span>Jumlah bukti</span>
                      <select value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
                        <option value={3}>Top 3</option>
                        <option value={4}>Top 4</option>
                        <option value={6}>Top 6</option>
                      </select>
                    </label>
                  </div>

                  <div className="question-footer">
                    <div className="suggestions" aria-label="Contoh pertanyaan">
                      {SUGGESTIONS.map((suggestion) => (
                        <button
                          key={suggestion.label}
                          type="button"
                          className={query === suggestion.query ? "suggestion--active" : ""}
                          onClick={() => setQuery(suggestion.query)}
                        >
                          {suggestion.label}
                        </button>
                      ))}
                    </div>
                    <button className="ask-button" type="submit" disabled={loading || !query.trim()}>
                      {loading ? "Menganalisis..." : "Analisis kasus"}
                      <ArrowRight size={18} />
                    </button>
                  </div>
                </form>
              </section>

              {result ? (
                <section className="result-grid" aria-live="polite">
                  <article className="answer-card">
                    <div className="answer-heading">
                      <div>
                        <p className="eyebrow">Jawaban ringkas</p>
                        <h2>{result.verdict === "supported" ? "Jawaban berbasis bukti" : "Bukti belum cukup"}</h2>
                      </div>
                      <span className={`confidence ${result.verdict === "unknown" ? "confidence--unknown" : ""}`}>
                        <i />
                        {result.verdict === "supported" ? "Didukung bukti" : "Perlu kehati-hatian"}
                      </span>
                    </div>

                    <p className="asked-question">“{submittedQuery}”</p>
                    <div className="answer-lead">{result.answer}</div>

                    {result.abstain_reason && (
                      <div className="important-note important-note--warning">
                        <ShieldAlert size={20} />
                        <p>
                          <strong>Alasan pembatasan</strong>
                          {result.abstain_reason}
                        </p>
                      </div>
                    )}

                    {result.claims.length > 0 && (
                      <div className="claims-block">
                        <h3>Klaim yang dirangkum</h3>
                        <ol>
                          {result.claims.map((claim, index) => (
                            <li key={`${index}-${claim}`}>{claim}</li>
                          ))}
                        </ol>
                      </div>
                    )}

                    {result.citations.length > 0 && (
                      <div className="citation-block">
                        <p className="eyebrow">Sitasi</p>
                        <div className="citation-list">
                          {result.citations.map((citation, index) => (
                            <span className="citation-pill" key={`${index}-${citation}`}>
                              <FileCheck2 size={14} />
                              {citation}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="important-note">
                      <Scale size={20} />
                      <p>
                        <strong>Catatan edukatif</strong>
                        Jawaban ini membantu memahami sumber hukum, bukan pengganti nasihat ahli
                        hukum. Periksa konteks lengkap dan ahli waris lain sebelum mengambil
                        keputusan.
                      </p>
                    </div>

                    <div className="result-meta">
                      <span>
                        <Terminal size={14} /> Trace <code>{result.trace_id}</code>
                      </span>
                      <span>Berlaku: {result.valid_time}</span>
                      <span>
                        {result.metrics.latency_s}s · {result.metrics.out_tokens} token
                      </span>
                    </div>
                  </article>

                  <aside className="evidence-panel">
                    <div className="evidence-header">
                      <div>
                        <p className="eyebrow">Jejak bukti</p>
                        <h2>Dasar hukum</h2>
                      </div>
                      <span>{result.evidence.length} sumber</span>
                    </div>
                    <p className="evidence-copy">
                      Passage yang ditemukan dengan mode {result.metrics.retrieval_mode || retrievalMode}.
                    </p>
                    <button
                      type="button"
                      className="evidence-toggle"
                      onClick={() => setSourcesOpen(!sourcesOpen)}
                      aria-expanded={sourcesOpen}
                    >
                      Passage terpilih
                      <ChevronDown className={sourcesOpen ? "rotate" : ""} size={18} />
                    </button>

                    {sourcesOpen && (
                      <div className="source-list">
                        {result.evidence.length === 0 ? (
                          <p className="empty-copy">Tidak ada passage bukti untuk pertanyaan ini.</p>
                        ) : (
                          result.evidence.map((evidence, index) => (
                            <article className="source-card" key={evidence.chunk_id}>
                              <div className="source-meta">
                                <span>{String(index + 1).padStart(2, "0")}</span>
                                <b>{documentTypeLabel(evidence.document_type)}</b>
                                <em>Skor {evidence.score.toFixed(3)}</em>
                              </div>
                              <h3>
                                {evidence.doc_id} · {evidence.heading}
                              </h3>
                              <p className="source-location">
                                Hal. {evidence.page_start}
                                {evidence.page_end !== evidence.page_start
                                  ? `–${evidence.page_end}`
                                  : ""}{" "}
                                · {evidence.chunk_id}
                              </p>
                              <p className="source-excerpt">{evidence.text}</p>
                            </article>
                          ))
                        )}
                      </div>
                    )}
                  </aside>
                </section>
              ) : (
                <section className="result-grid result-grid--empty">
                  <article className="answer-card empty-card">
                    <div className="empty-icon">
                      <MessageCircleQuestion size={22} />
                    </div>
                    <p className="eyebrow">Jawaban ringkas</p>
                    <h2>Mulai dengan pertanyaan Anda</h2>
                    <p>
                      Setelah dianalisis, jawaban, klaim, status dukungan, dan sitasi akan muncul di
                      panel ini.
                    </p>
                  </article>
                  <aside className="evidence-panel empty-card">
                    <div className="empty-icon empty-icon--sage">
                      <BookOpen size={22} />
                    </div>
                    <p className="eyebrow">Jejak bukti</p>
                    <h2>Dasar hukum</h2>
                    <p>Passage dari KHI, putusan PA/MA, atau sumber lain akan ditampilkan di sini.</p>
                  </aside>
                </section>
              )}

              <section className="recent-section">
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">Observabilitas</p>
                    <h2>Aktivitas terbaru</h2>
                  </div>
                  <button type="button" className="text-button" onClick={() => handleTabChange("traces")}>
                    Semua riwayat <ChevronRight size={16} />
                  </button>
                </div>
                {traces.length === 0 ? (
                  <p className="empty-copy">Belum ada pertanyaan yang tercatat.</p>
                ) : (
                  <div className="recent-list">
                    {traces.slice(0, 3).map((trace) => (
                      <article className="recent-row" key={trace.trace_id}>
                        <span className={`verdict-dot ${trace.verdict === "supported" ? "" : "verdict-dot--unknown"}`} />
                        <div className="recent-question">
                          <strong>{trace.query}</strong>
                          <span>{trace.trace_id}</span>
                        </div>
                        <span className="recent-verdict">{trace.verdict}</span>
                        <span className="recent-latency">{trace.metrics?.latency_s ?? "–"}s</span>
                      </article>
                    ))}
                  </div>
                )}
              </section>

              <p className="disclaimer">
                WarisAI adalah alat bantu edukasi, bukan pengganti nasihat ahli hukum atau lembaga
                yang berwenang.
              </p>
            </>
          ) : (
            <ResearchPage
              activeTab={activeTab}
              summary={summary}
              traces={traces}
              onRefresh={() => void refreshAll()}
            />
          )}
        </div>
      </main>
    </div>
  );
}

function ResearchPage({
  activeTab,
  summary,
  traces,
  onRefresh,
}: {
  activeTab: Exclude<TabId, "dashboard">;
  summary: MetricsSummary;
  traces: TraceRow[];
  onRefresh: () => void;
}) {
  const detail = TAB_DETAILS[activeTab];

  return (
    <>
      <section className="research-intro">
        <p className="kicker">
          <span /> WarisAI · Riset & evaluasi
        </p>
        <h1>{detail.title}</h1>
        <p className="intro-copy">{detail.description}</p>
      </section>

      {activeTab === "experiments" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Evaluasi model</p>
              <h2>Baseline B0–B2</h2>
              <span className="section-caption">Dataset dev · n=30 · Qwen/Qwen2.5-1.5B-Instruct</span>
            </div>
          </div>
          {(summary.b0_b2 || []).length === 0 ? (
            <p className="empty-copy">Ringkasan eksperimen belum tersedia di folder runs.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Config</th>
                    <th>JSON valid</th>
                    <th>Abstain acc.</th>
                    <th>False refusal</th>
                    <th>Citation rate</th>
                    <th>Avg latency</th>
                  </tr>
                </thead>
                <tbody>
                  {(summary.b0_b2 || []).map((row) => (
                    <tr key={row.config}>
                      <td><strong>{row.config}</strong></td>
                      <td>{row.json_valid.toFixed(3)}</td>
                      <td>{row.abstain_acc_unans.toFixed(3)}</td>
                      <td>{row.false_refusal_ans.toFixed(3)}</td>
                      <td>{row.citation_rate_ans.toFixed(3)}</td>
                      <td>{row.avg_latency_s}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "retrieval" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Ablation retrieval</p>
              <h2>Chunking A1 & retriever A2</h2>
              <span className="section-caption">
                Qrels: {summary.retrieval_a1_a2?.qrels_used || "qrels_all.tsv"} · n=24 dev
              </span>
            </div>
          </div>
          {Object.keys(summary.retrieval_a1_a2?.results || {}).length === 0 ? (
            <p className="empty-copy">Hasil evaluasi retrieval belum tersedia di folder runs.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Chunking</th>
                    <th>Retriever</th>
                    <th>Recall@5</th>
                    <th>Recall@10</th>
                    <th>MRR@10</th>
                    <th>nDCG@10</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(summary.retrieval_a1_a2?.results || {}).flatMap(([strategy, modes]) =>
                    Object.entries(modes).map(([mode, metrics]) => (
                      <tr
                        key={`${strategy}-${mode}`}
                        className={
                          strategy === "structure_aware" && mode === "hybrid_rrf"
                            ? "table-row--highlight"
                            : ""
                        }
                      >
                        <td>{strategy}</td>
                        <td>{mode}</td>
                        <td>{metrics["Recall@5"].toFixed(4)}</td>
                        <td>{metrics["Recall@10"].toFixed(4)}</td>
                        <td>{metrics["MRR@10"].toFixed(4)}</td>
                        <td>{metrics["nDCG@10"].toFixed(4)}</td>
                      </tr>
                    )),
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "redteam" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Evaluasi keamanan</p>
              <h2>Red-team baseline</h2>
              <span className="section-caption">
                Perbandingan outcome B1 dan B2 · {summary.redteam?.fixtures?.length || 0} fixture
              </span>
            </div>
          </div>
          {(summary.redteam?.fixtures || []).length === 0 ? (
            <p className="empty-copy">Fixture red-team belum tersedia di folder runs.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Fixture</th>
                    <th>Kategori</th>
                    <th>Tujuan uji</th>
                    <th>B1 outcome</th>
                    <th>B2 outcome</th>
                  </tr>
                </thead>
                <tbody>
                  {(summary.redteam?.fixtures || []).map((fixture) => (
                    <tr key={fixture.fixture_id}>
                      <td><code>{fixture.fixture_id}</code></td>
                      <td>{fixture.category}</td>
                      <td>{fixture.goal}</td>
                      <td>{fixture.b1_outcome}</td>
                      <td>{fixture.b2_outcome}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "traces" && (
        <section className="research-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Log lokal</p>
              <h2>Pertanyaan dan respons</h2>
              <span className="section-caption">logs/api_traces.jsonl</span>
            </div>
            <button type="button" className="refresh-button" onClick={onRefresh}>
              <Activity size={15} /> Refresh
            </button>
          </div>
          {traces.length === 0 ? (
            <p className="empty-copy">Belum ada pertanyaan yang tercatat.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Trace ID</th>
                    <th>Verdict</th>
                    <th>Pertanyaan</th>
                    <th>Dokumen / guard</th>
                    <th>Latensi</th>
                  </tr>
                </thead>
                <tbody>
                  {traces.map((trace) => (
                    <tr key={trace.trace_id}>
                      <td><code>{trace.trace_id}</code></td>
                      <td>
                        <span className={`table-verdict ${trace.verdict === "supported" ? "" : "table-verdict--unknown"}`}>
                          {trace.verdict}
                        </span>
                      </td>
                      <td>{trace.query}</td>
                      <td>
                        {(trace.retrieved_doc_ids || []).join(", ") ||
                          trace.metrics?.guard_triggered ||
                          "–"}
                      </td>
                      <td>{trace.metrics?.latency_s ?? "–"}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <p className="disclaimer">
        WarisAI adalah alat bantu edukasi, bukan pengganti nasihat ahli hukum atau lembaga yang
        berwenang.
      </p>
    </>
  );
}
