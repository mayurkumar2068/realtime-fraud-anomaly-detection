"use strict";

const ALL_V = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);
const KEY_FEATURES = ["Amount", "V14", "V17", "V12", "V10", "V16", "V3", "V7", "V27"];
const OTHER_FEATURES = ALL_V.filter((f) => !KEY_FEATURES.includes(f));
const ALL_FEATURES = [...ALL_V, "Amount"];
const QUEUE_KEY = "sentinelfraud_analyst_queue_v1";

// Real rows from the held-out VALIDATION split (never test)
const PRESETS = {
  normal: {
    id: "VAL-00000",
    label: "Normal validation row",
    data: { V1: -1.148777, V2: 0.950548, V3: -2.815091, V4: -2.11649, V5: 3.419491, V6: 2.498558, V7: 0.553323, V8: 1.05433, V9: -0.305002, V10: -0.041944, V11: -0.241613, V12: 0.089269, V13: -0.381935, V14: 1.112109, V15: 0.265137, V16: -0.638162, V17: -0.333172, V18: -0.49995, V19: -0.31926, V20: 0.135513, V21: 0.217374, V22: 0.707846, V23: -0.227824, V24: 0.759831, V25: -0.165657, V26: 0.117659, V27: 0.525183, V28: 0.309, Amount: 9.17 },
  },
  fraud: {
    id: "VAL-01908",
    label: "Fraud validation row",
    data: { V1: -2.628922, V2: 2.275636, V3: -3.745369, V4: 1.226948, V5: -1.132966, V6: -1.256353, V7: -1.75242, V8: 0.281736, V9: -1.792343, V10: -4.820779, V11: 4.176098, V12: -4.61901, V13: 0.74269, V14: -7.636963, V15: -0.197888, V16: -4.140396, V17: -7.604715, V18: -1.524505, V19: 1.271322, V20: 0.133106, V21: 0.87073, V22: 1.269473, V23: -0.265494, V24: -0.480549, V25: 0.169665, V26: 0.096081, V27: 0.070036, V28: 0.063768, Amount: 144.62 },
  },
  fp: {
    id: "VAL-05433",
    label: "Borderline FP (normal)",
    data: { V1: -35.27401, V2: -34.889342, V3: -15.070015, V4: 9.211564, V5: -6.226835, V6: 3.828063, V7: 10.778805, V8: -6.462003, V9: 6.588395, V10: 4.524278, V11: 3.556634, V12: 1.445127, V13: 3.048211, V14: -2.463534, V15: 4.970057, V16: 4.516603, V17: -1.78411, V18: -3.839299, V19: 0.356394, V20: -15.595737, V21: -7.09034, V22: -4.722186, V23: -26.429741, V24: 1.765486, V25: -4.564506, V26: -0.59462, V27: 1.110848, V28: -0.714247, Amount: 1676.6 },
  },
};

const ROUTE_META = {
  overview: { title: "Overview", crumb: "Executive fraud operations dashboard" },
  scorer: { title: "Live Scorer", crumb: "Real-time single transaction inspection" },
  batch: { title: "Batch Studio", crumb: "Dynamic CSV upload, schema mapping & triage workflow" },
  queue: { title: "Analyst Queue", crumb: "Local case triage & resolution workflow" },
  analytics: { title: "Model Analytics", crumb: "Frozen v1 test metrics, thresholds & v2 research" },
  system: { title: "System Health", crumb: "Live API status, contract tester & decision artifact" },
  about: { title: "About Project", crumb: "Story, principles, tech stack & dataset credit" },
  help: { title: "FAQ & Help", crumb: "Plain-English answers about scoring & metrics" },
  privacy: { title: "Privacy Policy", crumb: "Local-only processing & zero transaction logging" },
  terms: { title: "Terms of Use", crumb: "Educational & portfolio disclaimer" },
};

const V2_SUMMARY = [
  { name: "HistGradientBoosting", mean: 0.7653, lo: 0.7373, hi: 0.7863, color: "#c81e4a" },
  { name: "LogisticRegression", mean: 0.7570, lo: 0.6919, hi: 0.8067, color: "#0f2444" },
  { name: "RankAvg (LOF+IF)", mean: 0.3093, lo: 0.1361, hi: 0.5786, color: "#475569" },
  { name: "LOF (v1 settings)", mean: 0.2675, lo: 0.1068, hi: 0.4208, color: "#64748b" },
  { name: "IsolationForest (v1)", mean: 0.1522, lo: 0.0322, hi: 0.3570, color: "#94a3b8" },
];

const state = {
  phase4: null,
  decision: null,
  curves: null,
  presetScores: null,
  valSamples: null,
  staticMode: false,
  imbScale: "linear",
  health: null,
  scorerSource: PRESETS.normal.label,
  scorerLastResult: null,
  scorerLastPayload: null,
  // Batch workflow state
  batchStep: 1,
  csvFile: null, // { name, delimiter, headers, rows, profiles }
  mapping: {}, // sourceCol -> role ("ignore"|"__id"|"__label"|"Amount"|"V1".."V28")
  genericSelected: new Set(),
  scoringMode: "lof", // "lof" | "generic"
  batchResults: [],
  batchSkipped: 0,
  batchFilter: "all",
  batchSearch: "",
  batchSort: "score_desc",
  batchLatencyMs: 0,
  batchRunMode: "lof",
  // Queue state
  queue: loadQueue(),
  queueFilter: "all",
  queueSearch: "",
  selectedCaseId: null,
  // System state
  healthPings: [],
  pollTimer: null,
  ovTab: "v1",
  thrTab: "A_best_f1",
  showGrid: localStorage.getItem("sentinelfraud_grid_v1") !== "off",
};

function loadQueue() {
  try {
    const raw = localStorage.getItem(QUEUE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveQueue() {
  localStorage.setItem(QUEUE_KEY, JSON.stringify(state.queue));
  updateQueueBadge();
}

function updateQueueBadge() {
  const pending = state.queue.filter((c) => c.status === "pending" || c.status === "escalated").length;
  const badge = document.getElementById("queue-badge");
  badge.textContent = String(pending);
  badge.classList.toggle("zero", pending === 0);
}

function fmt(n, digits = 4) {
  return Number.isFinite(n) ? n.toFixed(digits) : "—";
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

let activeRequests = 0;
function setTopLoader(on) {
  activeRequests = Math.max(0, activeRequests + (on ? 1 : -1));
  const el = document.getElementById("top-loader");
  if (el) el.classList.toggle("active", activeRequests > 0);
}

function setBtnLoading(btn, isLoading, loadingText = "Working…") {
  if (!btn) return;
  if (isLoading) {
    if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> ${escapeHtml(loadingText)}`;
  } else {
    btn.disabled = false;
    if (btn.dataset.origHtml) {
      btn.innerHTML = btn.dataset.origHtml;
      delete btn.dataset.origHtml;
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function animateValue(el, target, formatter, duration = 650) {
  const start = performance.now();
  const step = (now) => {
    const p = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = formatter(target * eased);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function toast(msg, kind = "info") {
  const box = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.2s";
    setTimeout(() => el.remove(), 220);
  }, 3600);
}

/* ==================== ROUTER & MOBILE DRAWER ==================== */
function closeDrawer() {
  const drawer = document.getElementById("mobile-drawer");
  if (drawer) drawer.classList.remove("open");
}

function navigate() {
  const hash = (location.hash || "#/overview").replace(/^#\//, "");
  const route = ROUTE_META[hash] ? hash : "overview";
  document.querySelectorAll(".page-view").forEach((el) => el.classList.remove("active"));
  document.getElementById(`page-${route}`).classList.add("active");
  document.querySelectorAll(".nav-link, .mobile-drawer a").forEach((a) => a.classList.toggle("active", a.dataset.route === route));
  closeDrawer();
  window.scrollTo({ top: 0, behavior: "instant" });
  if (route === "queue") renderQueue();
  if (route === "overview") requestAnimationFrame(() => renderOverviewChart());
  if (route === "analytics") requestAnimationFrame(() => renderAllAnalyticsCharts());
  if (route === "system") requestAnimationFrame(() => renderHealthSpark());
  if (route === "batch" && state.batchResults.length) requestAnimationFrame(() => renderBatchHistogram(state.batchResults));
}

window.addEventListener("hashchange", navigate);
document.getElementById("menu-toggle").addEventListener("click", () => {
  document.getElementById("mobile-drawer").classList.toggle("open");
});

/* ==================== DATA LOADING ==================== */
async function loadProjectData() {
  const [p4, dec, curves, presets, samples] = await Promise.all([
    fetch("./data/phase4_results.json").then((r) => r.json()),
    fetch("./data/decision.json").then((r) => r.json()),
    fetch("./data/analytics_curves.json").then((r) => r.json()),
    fetch("./data/preset_scores.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch("./data/val_samples.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  state.phase4 = p4;
  state.decision = dec;
  state.curves = curves;
  state.presetScores = presets;
  state.valSamples = samples;
  const qThr = document.getElementById("q-stat-thr");
  if (qThr) qThr.textContent = dec.recommended_threshold.toFixed(2);
  document.getElementById("sys-decision-json").textContent = JSON.stringify(dec, null, 2);
  renderOverview();
  renderAnalytics();
}

function featuresMatch(a, b) {
  if (!a || !b) return false;
  for (const k of ALL_FEATURES) {
    const va = Number(a[k]);
    const vb = Number(b[k]);
    if (!Number.isFinite(va) || !Number.isFinite(vb) || Math.abs(va - vb) > 1e-6) return false;
  }
  return true;
}

function findPrecomputedScore(payload) {
  if (state.presetScores) {
    for (const key of Object.keys(state.presetScores)) {
      const p = state.presetScores[key];
      if (featuresMatch(payload, p.features)) {
        return { score: p.score, threshold: p.threshold, decision: p.decision, model_name: p.model_name, latency_ms: 0, precomputed: true };
      }
    }
  }
  if (state.valSamples) {
    for (const s of state.valSamples) {
      if (typeof s.precomputed_score === "number" && featuresMatch(payload, s.features)) {
        return {
          score: s.precomputed_score,
          threshold: s.precomputed_threshold,
          decision: s.precomputed_decision,
          model_name: s.precomputed_model || "LOF",
          latency_ms: 0,
          precomputed: true,
        };
      }
    }
  }
  return null;
}

async function scoreSingleSmart(payload) {
  if (!state.staticMode) {
    const r = await fetch("./api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const ct = r.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${r.status}`);
      return { ...body, precomputed: false };
    }
    state.staticMode = true;
  }
  const cached = findPrecomputedScore(payload);
  if (cached) return cached;
  throw new Error("Static demo mode (GitHub Pages): precomputed LOF scores are available for the 3 presets and 25 validation samples only. Run FastAPI locally for arbitrary live scoring.");
}

async function scoreBatchSmart(transactions) {
  if (!state.staticMode) {
    const r = await fetch("./api/score/batch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ transactions }) });
    const ct = r.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${r.status}`);
      return { ...body, precomputed: false };
    }
    state.staticMode = true;
  }
  const results = transactions.map((tx) => findPrecomputedScore(tx));
  if (results.every(Boolean)) {
    return { results, latency_ms: 0, precomputed: true };
  }
  throw new Error("Static demo mode (GitHub Pages): exact LOF API requires running FastAPI locally. For custom CSV files, switch to Generic Outlier Preview (runs 100% in your browser!).");
}

/* ==================== OVERVIEW PAGE ==================== */
function renderOverview() {
  if (!state.phase4 || !state.decision) return;
  const lofA = state.phase4.models.LOF.thresholds.A_best_f1;
  const t = lofA.test;
  const ci = lofA.test_ci_95;
  const kpis = [
    { label: "Test PR-AUC (LOF)", tip: "Ranking quality score (0 to 1). Random guessing here is 0.0013 — LOF is 295× better.", target: t.pr_auc, fmt: (v) => v.toFixed(4), note: `95% CI [${fmt(ci.pr_auc[0])}, ${fmt(ci.pr_auc[1])}]`, cls: "good" },
    { label: "Test Precision", tip: "Out of all transactions flagged REVIEW, how many were truly fraud.", target: t.precision * 100, fmt: (v) => `${v.toFixed(1)}%`, note: `${t.tp} TP / ${t.tp + t.fp} alerts`, cls: "good" },
    { label: "Test Recall", tip: "Out of all real frauds that happened, how many the AI caught.", target: t.recall * 100, fmt: (v) => `${v.toFixed(1)}%`, note: `${t.tp} caught · ${t.fn} missed`, cls: "" },
    { label: "False Positives / Day", tip: "Legitimate purchases mistakenly flagged for analyst review per day.", target: t.fp_per_day, fmt: (v) => v.toFixed(1), note: `${t.alerts_per_day.toFixed(1)} total alerts/day`, cls: "" },
    { label: "API p95 Latency", tip: "95% of single transaction checks finish faster than this time.", target: 11.63, fmt: (v) => `${v.toFixed(2)} ms`, note: "p50 7.68 ms · Apple M1", cls: "good" },
    { label: "Throughput (1 client)", tip: "Requests per second measured with one sequential client.", target: 120.4, fmt: (v) => `${v.toFixed(1)} req/s`, note: "Sequential HTTP benchmark", cls: "" },
  ];
  const container = document.getElementById("ov-kpis");
  container.innerHTML = kpis
    .map(
      (k, idx) => `<div class="kpi"><span class="kpi-label">${k.label}<span class="help-tip" title="${escapeHtml(k.tip)}">?</span></span><span class="kpi-val" id="ov-kv-${idx}">${k.fmt(0)}</span><span class="kpi-note ${k.cls}">${k.note}</span></div>`
    )
    .join("");
  kpis.forEach((k, idx) => animateValue(document.getElementById(`ov-kv-${idx}`), k.target, k.fmt));

  const dec = state.decision;
  document.getElementById("ov-decision-summary").innerHTML = `
    <div class="grid-2-tight">
      <div class="kpi" style="padding:12px;"><span class="kpi-label">Final Model</span><span class="kpi-val" style="font-size:1.15rem;">${escapeHtml(dec.final_model)}</span><span class="kpi-note">k=20 · 20k normal rows</span></div>
      <div class="kpi" style="padding:12px;"><span class="kpi-label">Frozen Threshold</span><span class="kpi-val" style="font-size:1.15rem;">${dec.recommended_threshold.toFixed(4)}</span><span class="kpi-note">Eq. contam ${(dec.recommended_equivalent_contamination * 100).toFixed(3)}%</span></div>
    </div>
    <p style="margin:0;font-size:0.83rem;color:var(--text-secondary);">${escapeHtml(dec.business_rationale)}</p>`;
  renderOverviewChart();
}

function renderOverviewChart() {
  const el = document.getElementById("ov-chart");
  const sub = document.getElementById("ov-chart-sub");
  if (!state.phase4) return;
  const cs = getComputedStyle(document.documentElement);
  const cGrid = cs.getPropertyValue("--chart-grid").trim() || "#e3efe7";
  const cText = cs.getPropertyValue("--text-secondary").trim() || "#415e4e";
  const cMuted = cs.getPropertyValue("--text-muted").trim() || "#658071";
  const cPrim = cs.getPropertyValue("--chart-primary").trim() || "#10b981";
  const cPrimLbl = cs.getPropertyValue("--chart-primary-label").trim() || "#065f46";
  const cSec = cs.getPropertyValue("--chart-secondary").trim() || "#cbd5c9";
  const cLine = cs.getPropertyValue("--text").trim() || "#182c22";

  if (state.ovTab === "v1") {
    sub.textContent = "v1 frozen test set: LOF vs Isolation Forest (Option A) with 95% bootstrap CIs";
    const lof = state.phase4.models.LOF.thresholds.A_best_f1;
    const ifo = state.phase4.models.IsolationForest.thresholds.A_best_f1;
    const metrics = [
      { key: "PR-AUC", l: lof.test.pr_auc, lci: lof.test_ci_95.pr_auc, i: ifo.test.pr_auc, ici: ifo.test_ci_95.pr_auc },
      { key: "Precision", l: lof.test.precision, lci: lof.test_ci_95.precision, i: ifo.test.precision, ici: ifo.test_ci_95.precision },
      { key: "Recall", l: lof.test.recall, lci: lof.test_ci_95.recall, i: ifo.test.recall, ici: ifo.test_ci_95.recall },
      { key: "F1", l: lof.test.f1, lci: null, i: ifo.test.f1, ici: null },
    ];
    const W = 640, H = 290, padL = 48, padR = 20, padT = 38, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yPos = (v) => padT + plotH * (1 - v / 0.8);
    let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="v1 model comparison chart">`;
    [0, 0.2, 0.4, 0.6, 0.8].forEach((tick) => {
      const y = yPos(tick);
      if (state.showGrid || tick === 0) {
        svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${cGrid}" stroke-width="1" ${tick === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
      }
      svg += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" font-weight="500" fill="${cMuted}">${tick.toFixed(1)}</text>`;
    });
    const grpW = plotW / metrics.length;
    metrics.forEach((m, idx) => {
      const cx = padL + grpW * idx + grpW / 2, bw = 42;
      const lx = cx - bw - 5, ly = yPos(m.l);
      svg += `<rect x="${lx}" y="${ly}" width="${bw}" height="${Math.max(2, padT + plotH - ly)}" rx="7" fill="${cPrim}"/>`;
      if (m.lci) {
        const y0 = yPos(m.lci[0]), y1 = yPos(m.lci[1]), mx = lx + bw / 2;
        svg += `<line x1="${mx}" y1="${y0}" x2="${mx}" y2="${y1}" stroke="${cLine}" stroke-width="1.8" stroke-linecap="round"/>`;
        svg += `<line x1="${mx - 6}" y1="${y0}" x2="${mx + 6}" y2="${y0}" stroke="${cLine}" stroke-width="1.8" stroke-linecap="round"/>`;
        svg += `<line x1="${mx - 6}" y1="${y1}" x2="${mx + 6}" y2="${y1}" stroke="${cLine}" stroke-width="1.8" stroke-linecap="round"/>`;
      }
      svg += `<text x="${lx + bw / 2}" y="${(m.lci ? yPos(m.lci[1]) : ly) - 8}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${cPrimLbl}">${m.l.toFixed(3)}</text>`;
      const ix = cx + 5, iy = yPos(m.i);
      svg += `<rect x="${ix}" y="${iy}" width="${bw}" height="${Math.max(2, padT + plotH - iy)}" rx="7" fill="${cSec}"/>`;
      if (m.ici) {
        const y0 = yPos(m.ici[0]), y1 = yPos(m.ici[1]), mx = ix + bw / 2;
        svg += `<line x1="${mx}" y1="${y0}" x2="${mx}" y2="${y1}" stroke="${cMuted}" stroke-width="1.6" stroke-linecap="round"/>`;
        svg += `<line x1="${mx - 6}" y1="${y0}" x2="${mx + 6}" y2="${y0}" stroke="${cMuted}" stroke-width="1.6" stroke-linecap="round"/>`;
        svg += `<line x1="${mx - 6}" y1="${y1}" x2="${mx + 6}" y2="${y1}" stroke="${cMuted}" stroke-width="1.6" stroke-linecap="round"/>`;
      }
      svg += `<text x="${ix + bw / 2}" y="${(m.ici ? yPos(m.ici[1]) : iy) - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${cMuted}">${m.i.toFixed(3)}</text>`;
      svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${cText}">${m.key}</text>`;
    });
    svg += `<rect x="${padL}" y="8" width="14" height="14" rx="4" fill="${cPrim}"/><text x="${padL + 20}" y="19" font-size="12" fill="${cText}" font-weight="650">LOF (Final v1)</text>`;
    svg += `<rect x="${padL + 132}" y="8" width="14" height="14" rx="4" fill="${cSec}"/><text x="${padL + 152}" y="19" font-size="12" fill="${cMuted}" font-weight="650">Isolation Forest</text></svg>`;
    el.innerHTML = svg;
  } else {
    sub.textContent = "v2 expanding 3-fold dev set (mean PR-AUC with min–max range bar; NOT comparable to v1 test)";
    const W = 640, H = 290, padL = 176, padR = 58, padT = 22, padB = 38;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xPos = (v) => padL + plotW * v;
    const rowH = plotH / V2_SUMMARY.length;
    let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="v2 3-fold PR-AUC comparison">`;
    [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
      const x = xPos(tick);
      if (state.showGrid || tick === 0) {
        svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${cGrid}" ${tick === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
      }
      svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="500" fill="${cMuted}">${tick.toFixed(2)}</text>`;
    });
    V2_SUMMARY.forEach((m, idx) => {
      const y = padT + idx * rowH + rowH * 0.2, bh = rowH * 0.58, cy = y + bh / 2;
      svg += `<text x="${padL - 12}" y="${cy + 4}" text-anchor="end" font-size="12" font-weight="650" fill="${cText}">${m.name}</text>`;
      svg += `<rect x="${padL}" y="${y}" width="${Math.max(4, xPos(m.mean) - padL)}" height="${bh}" rx="7" fill="${m.color}"/>`;
      svg += `<line x1="${xPos(m.lo)}" y1="${cy}" x2="${xPos(m.hi)}" y2="${cy}" stroke="${cLine}" stroke-width="2" stroke-linecap="round"/>`;
      svg += `<line x1="${xPos(m.lo)}" y1="${cy - 5}" x2="${xPos(m.lo)}" y2="${cy + 5}" stroke="${cLine}" stroke-width="2" stroke-linecap="round"/>`;
      svg += `<line x1="${xPos(m.hi)}" y1="${cy - 5}" x2="${xPos(m.hi)}" y2="${cy + 5}" stroke="${cLine}" stroke-width="2" stroke-linecap="round"/>`;
      svg += `<text x="${xPos(m.hi) + 10}" y="${cy + 4}" font-size="11.5" font-weight="700" fill="${cLine}">${m.mean.toFixed(3)}</text>`;
    });
    el.innerHTML = svg + `</svg>`;
  }
}

document.querySelectorAll("[data-ov-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-ov-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.ovTab = btn.dataset.ovTab;
    renderOverviewChart();
  });
});

/* ==================== LIVE SCORER ==================== */
function buildScorerInputs() {
  const mk = (name) => {
    const div = document.createElement("div");
    div.className = "field";
    const lbl = document.createElement("label");
    lbl.setAttribute("for", `sc-f-${name}`);
    lbl.textContent = name === "Amount" ? "Amount (>=0)" : name;
    const inp = document.createElement("input");
    inp.id = `sc-f-${name}`;
    inp.type = "number";
    inp.step = "any";
    inp.required = true;
    if (name === "Amount") inp.min = "0";
    inp.addEventListener("input", () => {
      state.scorerSource = "Custom / edited input";
      document.getElementById("scorer-source-badge").textContent = state.scorerSource;
      renderDeviations(tryReadScorerPayload());
    });
    div.append(lbl, inp);
    return div;
  };
  KEY_FEATURES.forEach((f) => document.getElementById("sc-key-fields").appendChild(mk(f)));
  OTHER_FEATURES.forEach((f) => document.getElementById("sc-other-fields").appendChild(mk(f)));
}

function loadIntoScorer(values, sourceLabel) {
  ALL_FEATURES.forEach((f) => {
    if (f in values) document.getElementById(`sc-f-${f}`).value = String(values[f]);
  });
  state.scorerSource = sourceLabel;
  document.getElementById("scorer-source-badge").textContent = sourceLabel;
  document.getElementById("sc-error").style.display = "none";
  renderDeviations(values);
}

function tryReadScorerPayload() {
  const obj = {};
  for (const f of ALL_FEATURES) {
    const v = Number(document.getElementById(`sc-f-${f}`).value);
    obj[f] = Number.isFinite(v) ? v : 0;
  }
  return obj;
}

function readScorerPayloadStrict() {
  const obj = {};
  for (const f of ALL_FEATURES) {
    const el = document.getElementById(`sc-f-${f}`);
    const v = Number(el.value);
    if (el.value.trim() === "" || !Number.isFinite(v)) throw new Error(`${f} must be a finite number.`);
    if (f === "Amount" && v < 0) throw new Error("Amount must be >= 0.");
    obj[f] = v;
  }
  return obj;
}

function renderGauge(score, threshold) {
  const el = document.getElementById("sc-gauge");
  const maxVal = Math.max(4.5, score !== null ? score * 1.15 : 4.5);
  const pct = (v) => Math.max(0, Math.min(1, v / maxVal));
  const ang = (p) => Math.PI * (1 - p);
  const cx = 150, cy = 122, r = 92;
  const pt = (p, rad = r) => [cx + rad * Math.cos(ang(p)), cy - rad * Math.sin(ang(p))];
  const t1 = pt(pct(threshold), r - 14), t2 = pt(pct(threshold), r + 14);
  let needle = "";
  if (score !== null) {
    const sPt = pt(pct(score), r - 18);
    needle = `<line x1="${cx}" y1="${cy}" x2="${sPt[0].toFixed(1)}" y2="${sPt[1].toFixed(1)}" stroke="${score >= threshold ? "#dc2626" : "#059669"}" stroke-width="4" stroke-linecap="round"/>`;
  }
  const arc = (p0, p1, stroke) => {
    const a = pt(p0), b = pt(p1);
    return `<path d="M ${a[0].toFixed(1)} ${a[1].toFixed(1)} A ${r} ${r} 0 0 1 ${b[0].toFixed(1)} ${b[1].toFixed(1)}" fill="none" stroke="${stroke}" stroke-width="14"/>`;
  };
  const tp = pct(threshold);
  el.innerHTML = `<svg viewBox="0 0 300 148" style="width:100%;max-width:340px;margin:0 auto;display:block;">
    ${arc(0, Math.max(0.01, tp * 0.72), "#10b981")}
    ${arc(Math.max(0.01, tp * 0.72), Math.max(0.02, tp), "#f59e0b")}
    ${arc(Math.max(0.02, tp), 1, "#ef4444")}
    <line x1="${t1[0].toFixed(1)}" y1="${t1[1].toFixed(1)}" x2="${t2[0].toFixed(1)}" y2="${t2[1].toFixed(1)}" stroke="#0f172a" stroke-width="3"/>
    ${needle}<circle cx="${cx}" cy="${cy}" r="6" fill="#0f172a"/>
    <text x="${cx}" y="${cy + 22}" text-anchor="middle" font-size="11" fill="#64748b">Frozen threshold: ${threshold.toFixed(2)}</text>
    <text x="58" y="${cy + 18}" text-anchor="middle" font-size="10.5" fill="#64748b">0.0</text>
    <text x="242" y="${cy + 18}" text-anchor="middle" font-size="10.5" fill="#64748b">${maxVal.toFixed(1)}</text>
  </svg>`;
}

function renderDeviations(payload, targetId = "sc-deviations") {
  const el = document.getElementById(targetId);
  if (!el || !payload) return;
  const entries = Object.entries(payload)
    .filter(([k, v]) => k !== "Amount" && Number.isFinite(Number(v)))
    .map(([name, v]) => ({ name, val: Number(v) }))
    .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
    .slice(0, 6);
  if (!entries.length) {
    el.innerHTML = '<div class="muted" style="font-size:0.8rem;">No numeric feature deviations available.</div>';
    return;
  }
  const maxAbs = Math.max(1, ...entries.map((r) => Math.abs(r.val)));
  el.innerHTML = entries
    .map((r) => {
      const pct = Math.min(100, (Math.abs(r.val) / maxAbs) * 100);
      return `<div class="dev-row"><span class="mono" style="font-weight:600;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(r.name)}</span><div class="dev-track"><div class="dev-fill ${r.val < 0 ? "neg" : "pos"}" style="width:${pct.toFixed(1)}%"></div></div><span class="text-right">${r.val.toFixed(2)}</span></div>`;
    })
    .join("");
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    loadIntoScorer(p.data, p.label);
    toast(`Loaded ${p.label}`, "info");
  });
});

document.getElementById("sc-reset").addEventListener("click", () => {
  loadIntoScorer(Object.fromEntries(ALL_FEATURES.map((f) => [f, 0])), "All zeros");
});

document.getElementById("sc-json-load").addEventListener("click", () => {
  try {
    loadIntoScorer(JSON.parse(document.getElementById("sc-json-input").value), "Imported JSON");
    toast("JSON loaded into form", "ok");
  } catch (err) {
    const el = document.getElementById("sc-error");
    el.textContent = `Invalid JSON: ${err.message}`;
    el.style.display = "block";
  }
});

document.getElementById("scorer-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  document.getElementById("sc-error").style.display = "none";
  const btn = document.getElementById("sc-submit");
  let payload;
  try {
    payload = readScorerPayloadStrict();
  } catch (err) {
    const el = document.getElementById("sc-error");
    el.textContent = err.message;
    el.style.display = "block";
    return;
  }
  setBtnLoading(btn, true, "Analyzing…");
  setTopLoader(true);
  const scanOverlay = document.getElementById("sc-scan-overlay");
  scanOverlay.classList.add("active");
  try {
    const t0 = performance.now();
    const [body] = await Promise.all([
      scoreSingleSmart(payload),
      sleep(420), // brief visual scan beat so the user clearly sees the check running
    ]);
    const rtt = performance.now() - t0;
    state.scorerLastResult = body;
    state.scorerLastPayload = payload;
    const badge = document.getElementById("sc-decision-badge");
    badge.textContent = body.decision;
    badge.className = `badge ${body.decision} ${body.decision === "review" ? "decision-pulse-warn" : "decision-pulse-ok"}`;
    document.getElementById("sc-val-score").textContent = body.score.toFixed(4);
    document.getElementById("sc-val-thr").textContent = body.threshold.toFixed(4);
    document.getElementById("sc-val-lat").textContent = body.precomputed ? "Precomputed" : `${body.latency_ms.toFixed(2)} ms`;
    document.getElementById("sc-val-rtt").textContent = body.precomputed ? "Static Demo" : `${rtt.toFixed(2)} ms`;
    renderGauge(body.score, body.threshold);
    const diff = body.score - body.threshold;
    const preNote = body.precomputed ? " (precomputed from saved models/lof.joblib — static GitHub Pages mode)" : "";
    document.getElementById("sc-explain").textContent =
      (body.decision === "review"
        ? `Flagged for review: score sits +${diff.toFixed(4)} above frozen threshold (${body.threshold.toFixed(4)}).`
        : `Approved automatically: score sits ${Math.abs(diff).toFixed(4)} below frozen threshold (${body.threshold.toFixed(4)}).`) + preNote;
    document.getElementById("sc-queue-action").style.display = body.decision === "review" ? "block" : "none";
    document.getElementById("sc-queued-note").textContent = "";
    renderDeviations(payload);
    toast(`${body.precomputed ? "Precomputed" : "Scored"}: ${body.decision.toUpperCase()} (${body.score.toFixed(3)})`, body.decision === "review" ? "warn" : "ok");
  } catch (err) {
    const el = document.getElementById("sc-error");
    el.textContent = `Scoring failed: ${err.message}`;
    el.style.display = "block";
  } finally {
    scanOverlay.classList.remove("active");
    setTopLoader(false);
    setBtnLoading(btn, false);
  }
});

document.getElementById("sc-send-queue").addEventListener("click", () => {
  if (!state.scorerLastResult || !state.scorerLastPayload) return;
  const id = `CASE-${Date.now().toString().slice(-6)}`;
  state.queue.unshift({
    id,
    mode: "lof",
    source: state.scorerSource,
    amount: state.scorerLastPayload.Amount,
    score: state.scorerLastResult.score,
    threshold: state.scorerLastResult.threshold,
    status: "pending",
    addedAt: new Date().toLocaleTimeString(),
    notes: "",
    reasons: [],
    features: state.scorerLastPayload,
    trueLabel: null,
  });
  saveQueue();
  document.getElementById("sc-queued-note").textContent = `Added as ${id}.`;
  toast(`Sent ${id} to Analyst Queue`, "ok");
});

/* ==================== DYNAMIC BATCH STUDIO (3-STEP WIZARD) ==================== */
function setBatchStep(step) {
  state.batchStep = step;
  document.querySelectorAll("[data-bstep]").forEach((el) => {
    const n = Number(el.dataset.bstep);
    el.classList.toggle("active", n === step);
    el.classList.toggle("done", n < step && (step === 2 ? !!state.csvFile : step === 3 ? state.batchResults.length > 0 : false));
  });
  document.querySelectorAll(".batch-pane").forEach((el) => el.classList.remove("active"));
  document.getElementById(`batch-pane-${step}`).classList.add("active");
}

document.querySelectorAll("[data-bstep]").forEach((el) => {
  el.addEventListener("click", () => {
    const n = Number(el.dataset.bstep);
    if (n === 2 && !state.csvFile) { toast("Upload a CSV file first.", "warn"); return; }
    if (n === 3 && !state.batchResults.length) { toast("Run scoring first.", "warn"); return; }
    setBatchStep(n);
  });
});

// RFC-4180 delimiter-detecting CSV parser (supports quoted fields, commas, semicolons, tabs, BOM)
function detectDelimiter(headerLine) {
  const counts = [",", ";", "\t"].map((d) => ({ d, c: (headerLine.split(d).length - 1) }));
  counts.sort((a, b) => b.c - a.c);
  return counts[0].c > 0 ? counts[0].d : ",";
}

function parseDelimitedLine(line, delim) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') { cur += '"'; i++; }
        else inQuotes = false;
      } else cur += ch;
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delim) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function parseDynamicCsv(rawText, fileName) {
  const clean = rawText.replace(/^\uFEFF/, "");
  const lines = clean.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) throw new Error("File must contain a header row and at least 1 data row.");
  const delimiter = detectDelimiter(lines[0]);
  const headers = parseDelimitedLine(lines[0], delimiter);
  if (headers.length < 2) throw new Error("Could not detect multiple columns.");

  const rows = lines.slice(1).map((line) => {
    const vals = parseDelimitedLine(line, delimiter);
    const obj = {};
    headers.forEach((h, idx) => { obj[h] = vals[idx] ?? ""; });
    return obj;
  });

  // Profile each column
  const profiles = headers.map((h) => {
    let missing = 0, numeric = 0;
    const samples = [];
    for (let i = 0; i < rows.length; i++) {
      const raw = rows[i][h];
      if (raw === "" || raw.toLowerCase() === "nan" || raw.toLowerCase() === "null") {
        missing++;
      } else {
        const cleanedNum = raw.replace(/[$,€£]/g, "");
        if (cleanedNum !== "" && Number.isFinite(Number(cleanedNum))) numeric++;
        if (samples.length < 3 && !samples.includes(raw)) samples.push(raw);
      }
    }
    const nonMiss = rows.length - missing;
    const isNumeric = nonMiss > 0 && numeric / nonMiss >= 0.8;
    return { col: h, missing, missingPct: (100 * missing) / rows.length, type: isNumeric ? "numeric" : "text", samples };
  });

  return { name: fileName, delimiter, headers, rows, profiles };
}

function autoMapColumns(profiles) {
  const map = {};
  const usedTargets = new Set();
  const genericSet = new Set();

  const tryAssign = (col, target) => {
    if (!usedTargets.has(target)) {
      map[col] = target;
      usedTargets.add(target);
      return true;
    }
    return false;
  };

  profiles.forEach((p) => {
    const norm = p.col.toLowerCase().replace(/[^a-z0-9]/g, "");
    // Exact V1..V28 or feat1..feat28
    const vMatch = norm.match(/^(?:v|feat|feature|pc|pca)(\d{1,2})$/);
    if (vMatch) {
      const idx = Number(vMatch[1]);
      if (idx >= 1 && idx <= 28 && tryAssign(p.col, `V${idx}`)) return;
    }
    if (["amount", "amt", "txamount", "transactionamount", "total", "price", "value", "charge"].includes(norm)) {
      if (tryAssign(p.col, "Amount")) return;
    }
    if (["id", "txid", "transactionid", "ref", "reference", "orderid"].includes(norm)) {
      if (tryAssign(p.col, "__id")) return;
    }
    if (["class", "isfraud", "fraud", "label", "target"].includes(norm)) {
      if (tryAssign(p.col, "__label")) return;
    }
    map[p.col] = "ignore";
  });

  // Select numeric non-ID/label/time columns for generic fallback scoring
  profiles.forEach((p) => {
    const norm = p.col.toLowerCase().replace(/[^a-z0-9]/g, "");
    const isIdOrTime = ["__id", "__label"].includes(map[p.col]) || ["time", "timestamp", "date", "index", "unnamed0"].includes(norm);
    if (p.type === "numeric" && !isIdOrTime) genericSet.add(p.col);
  });

  state.mapping = map;
  state.genericSelected = genericSet;
  const missingForLof = getMissingLofTargets();
  state.scoringMode = missingForLof.length === 0 ? "lof" : "generic";
}

function getMissingLofTargets() {
  const mappedTargets = new Set(Object.values(state.mapping));
  return ALL_FEATURES.filter((t) => !mappedTargets.has(t));
}

function renderUploadPreview() {
  const f = state.csvFile;
  if (!f) return;
  document.getElementById("batch-upload-info").style.display = "block";
  document.getElementById("bu-file").textContent = f.name;
  document.getElementById("bu-rows").textContent = f.rows.length.toLocaleString();
  document.getElementById("bu-cols").textContent = String(f.headers.length);
  document.getElementById("bu-delim").textContent = f.delimiter === "\t" ? "\\t (tab)" : f.delimiter;

  const tbl = document.getElementById("batch-preview-table");
  const showCols = f.headers.slice(0, 12);
  const thead = `<thead><tr>${showCols.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}${f.headers.length > 12 ? `<th>+${f.headers.length - 12} more</th>` : ""}</tr></thead>`;
  const tbody = `<tbody>${f.rows
    .slice(0, 5)
    .map(
      (r) => `<tr>${showCols.map((h) => `<td>${escapeHtml(r[h] || "—")}</td>`).join("")}${f.headers.length > 12 ? `<td class="muted">&hellip;</td>` : ""}</tr>`
    )
    .join("")}</tbody>`;
  tbl.innerHTML = thead + tbody;
}

function renderMapper() {
  const f = state.csvFile;
  if (!f) return;
  const missingLof = getMissingLofTargets();
  const lofReady = missingLof.length === 0;

  const lofCard = document.getElementById("mode-card-lof");
  const genCard = document.getElementById("mode-card-generic");
  document.getElementById("mode-lof-status").textContent = lofReady ? "Ready (29/29)" : `Missing ${missingLof.length}`;
  lofCard.classList.toggle("selected", state.scoringMode === "lof");
  lofCard.classList.toggle("disabled", !lofReady);
  genCard.classList.toggle("selected", state.scoringMode === "generic");

  const alertEl = document.getElementById("batch-schema-alert");
  if (lofReady && state.scoringMode === "lof") {
    alertEl.className = "alert success";
    alertEl.innerHTML = "All <strong>29 features (V1&ndash;V28 + Amount)</strong> are mapped! Scoring will call the live frozen <strong>LOF FastAPI endpoint</strong> (<code>POST /api/score/batch</code>).";
  } else if (!lofReady) {
    alertEl.className = "alert warn";
    alertEl.innerHTML = `<strong>Dynamic schema detected:</strong> this CSV is missing <code>${escapeHtml(missingLof.slice(0, 8).join(", "))}${missingLof.length > 8 ? ` (+${missingLof.length - 8} more)` : ""}</code> required by the v1 LOF model. You can either remap columns below OR run <strong>Generic Outlier Preview</strong> (${state.genericSelected.size} numeric column(s) selected) — honestly badged as a non-ML robust z-score check.`;
  } else {
    alertEl.className = "alert info";
    alertEl.innerHTML = `<strong>Generic Outlier Preview selected:</strong> runs robust z-score / IQR anomaly detection across <strong>${state.genericSelected.size}</strong> numeric column(s) in-browser.`;
  }

  const roleOptions = [
    { val: "ignore", label: "— Ignore —" },
    { val: "__id", label: "Transaction ID" },
    { val: "__label", label: "Class / Fraud Label" },
    { val: "Amount", label: "Amount (required for LOF)" },
    ...ALL_V.map((v) => ({ val: v, label: `${v} (PCA)` })),
  ];

  const tbody = document.getElementById("batch-mapper-body");
  tbody.innerHTML = "";
  f.profiles.forEach((p) => {
    const tr = document.createElement("tr");
    const cur = state.mapping[p.col] || "ignore";
    const optsHtml = roleOptions.map((o) => `<option value="${o.val}" ${o.val === cur ? "selected" : ""}>${o.label}</option>`).join("");
    const genChecked = state.genericSelected.has(p.col) ? "checked" : "";
    const genDisabled = p.type !== "numeric" ? "disabled" : "";
    tr.innerHTML = `
      <td class="mono" style="font-weight:600;">${escapeHtml(p.col)}</td>
      <td><span class="badge ${p.type === "numeric" ? "info" : "neutral"}">${p.type}</span></td>
      <td>${p.missing > 0 ? `${p.missing} (${p.missingPct.toFixed(1)}%)` : "0"}</td>
      <td class="muted" style="max-width:220px;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(p.samples.join(", "))}</td>
      <td><select class="input-select" data-mapcol="${escapeHtml(p.col)}">${optsHtml}</select></td>
      <td><label class="checkbox-inline"><input type="checkbox" data-gencol="${escapeHtml(p.col)}" ${genChecked} ${genDisabled}/> Include</label></td>`;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll("[data-mapcol]").forEach((sel) => {
    sel.addEventListener("change", () => {
      state.mapping[sel.dataset.mapcol] = sel.value;
      if (getMissingLofTargets().length === 0) state.scoringMode = "lof";
      renderMapper();
    });
  });
  tbody.querySelectorAll("[data-gencol]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) state.genericSelected.add(cb.dataset.gencol);
      else state.genericSelected.delete(cb.dataset.gencol);
      renderMapper();
    });
  });

  const canRun = state.scoringMode === "lof" ? lofReady : state.genericSelected.size > 0;
  document.getElementById("batch-start-score").disabled = !canRun;
  document.getElementById("batch-val-summary").textContent =
    state.scoringMode === "lof"
      ? lofReady ? `Ready: ${f.rows.length} rows → LOF API` : `Missing ${missingLof.length} LOF column(s)`
      : state.genericSelected.size > 0 ? `Ready: ${f.rows.length} rows → Outlier Preview (${state.genericSelected.size} cols)` : "Select at least 1 numeric column";
}

function parseNumLoose(raw) {
  const s = String(raw ?? "").replace(/[$,€£]/g, "").trim();
  if (s === "" || s.toLowerCase() === "nan" || s.toLowerCase() === "null") return NaN;
  return Number(s);
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function scoreGenericOutliers(rows, numericCols, idCol, amtCol, labelCol) {
  const t0 = performance.now();
  // Compute robust stats per column (median, MAD -> fallback IQR/1.349 -> fallback std)
  const stats = {};
  numericCols.forEach((col) => {
    const vals = rows.map((r) => parseNumLoose(r[col])).filter((v) => Number.isFinite(v));
    if (vals.length < 3) { stats[col] = { med: 0, scale: 1, skip: true }; return; }
    const med = median(vals);
    const absDevs = vals.map((v) => Math.abs(v - med));
    let scale = median(absDevs) * 1.4826;
    if (scale === 0) {
      const sorted = [...vals].sort((a, b) => a - b);
      const q25 = sorted[Math.floor(sorted.length * 0.25)];
      const q75 = sorted[Math.floor(sorted.length * 0.75)];
      scale = (q75 - q25) / 1.349;
    }
    if (scale === 0) {
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      scale = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length) || 1;
    }
    stats[col] = { med, scale, skip: false };
  });

  const thr = 3.5; // Standard Iglewicz–Hoaglin robust z-score cutoff
  const results = [];
  rows.forEach((r, idx) => {
    const devs = [];
    const feats = {};
    numericCols.forEach((col) => {
      const v = parseNumLoose(r[col]);
      if (Number.isFinite(v)) {
        feats[col] = v;
        if (!stats[col].skip) {
          const z = (v - stats[col].med) / stats[col].scale;
          devs.push({ col, z, val: v });
        }
      }
    });
    if (!devs.length) return;
    devs.sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
    // RMS of top 3 absolute robust z-scores (capped cleanly for visual readability)
    const top = devs.slice(0, 3);
    const score = Math.sqrt(top.reduce((acc, d) => acc + d.z * d.z, 0) / top.length);
    const reasons = top
      .filter((d) => Math.abs(d.z) >= 1.5)
      .map((d) => `${d.col} ${d.z >= 0 ? "+" : ""}${d.z.toFixed(1)}σ`);
    const amtVal = amtCol ? parseNumLoose(r[amtCol]) : NaN;
    const lblVal = labelCol ? parseNumLoose(r[labelCol]) : NaN;
    results.push({
      id: idCol && r[idCol] ? r[idCol] : `ROW-${String(idx + 1).padStart(4, "0")}`,
      mode: "generic",
      source: state.csvFile ? state.csvFile.name : "Generic CSV",
      amount: Number.isFinite(amtVal) ? amtVal : (feats[numericCols[0]] ?? 0),
      score,
      threshold: thr,
      decision: score >= thr ? "review" : "approve",
      reasons: reasons.length ? reasons : ["Within typical range"],
      features: feats,
      true_label: lblVal === 0 || lblVal === 1 ? lblVal : null,
    });
  });
  return { results, elapsedMs: performance.now() - t0 };
}

async function runMappedBatchScoring() {
  const f = state.csvFile;
  if (!f) return;
  const skipInvalid = document.getElementById("batch-skip-invalid").checked;
  const progWrap = document.getElementById("batch-progress-wrap");
  const progFill = document.getElementById("batch-progress-fill");
  const progText = document.getElementById("batch-progress-text");
  progWrap.style.display = "block";
  progFill.style.width = "10%";

  const findCol = (role) => Object.keys(state.mapping).find((k) => state.mapping[k] === role) || null;
  const idCol = findCol("__id");
  const labelCol = findCol("__label");
  const amtCol = findCol("Amount");

  try {
    if (state.scoringMode === "lof") {
      const valid = [];
      let skipped = 0;
      const revMap = {};
      Object.entries(state.mapping).forEach(([src, target]) => {
        if (ALL_FEATURES.includes(target)) revMap[target] = src;
      });
      f.rows.forEach((r, idx) => {
        const feats = {};
        let bad = false;
        for (const t of ALL_FEATURES) {
          const n = parseNumLoose(r[revMap[t]]);
          if (!Number.isFinite(n) || (t === "Amount" && n < 0)) { bad = true; break; }
          feats[t] = n;
        }
        if (bad) {
          if (skipInvalid) { skipped++; return; }
          throw new Error(`Row ${idx + 2} has invalid/missing values or negative Amount.`);
        }
        const lbl = labelCol ? parseNumLoose(r[labelCol]) : NaN;
        valid.push({
          id: idCol && r[idCol] ? r[idCol] : `ROW-${String(idx + 1).padStart(4, "0")}`,
          features: feats,
          true_label: lbl === 0 || lbl === 1 ? lbl : null,
        });
      });
      if (!valid.length) throw new Error("No valid rows left after validation.");

      const results = [];
      let serverMs = 0;
      let usedPrecomputed = false;
      for (let i = 0; i < valid.length; i += 1000) {
        const chunk = valid.slice(i, i + 1000);
        progText.textContent = state.staticMode
          ? `Checking chunk ${Math.floor(i / 1000) + 1} (${i + chunk.length} / ${valid.length} rows) against precomputed LOF scores...`
          : `Scoring chunk ${Math.floor(i / 1000) + 1} (${i + chunk.length} / ${valid.length} rows) via FastAPI...`;
        const body = await scoreBatchSmart(chunk.map((x) => x.features));
        if (body.precomputed) usedPrecomputed = true;
        serverMs += body.latency_ms || 0;
        body.results.forEach((res, j) => {
          const topDev = ALL_V
            .map((v) => ({ v, val: chunk[j].features[v] }))
            .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
            .slice(0, 2)
            .map((d) => `${d.v}: ${d.val.toFixed(1)}`);
          results.push({
            id: chunk[j].id,
            mode: "lof",
            source: f.name,
            amount: chunk[j].features.Amount,
            score: res.score,
            threshold: res.threshold,
            decision: res.decision,
            reasons: res.decision === "review" ? topDev : ["Normal neighborhood"],
            features: chunk[j].features,
            true_label: chunk[j].true_label,
          });
        });
        progFill.style.width = `${Math.round(((i + chunk.length) / valid.length) * 100)}%`;
      }
      state.batchResults = results;
      state.batchSkipped = skipped;
      state.batchLatencyMs = serverMs;
      state.batchRunMode = "lof";
      toast(`${usedPrecomputed ? "Loaded precomputed LOF scores for" : "Scored"} ${results.length} rows${skipped ? ` (${skipped} skipped)` : ""}`, "ok");
    } else {
      progText.textContent = "Computing robust z-score outlier preview across selected numeric columns...";
      progFill.style.width = "60%";
      const cols = Array.from(state.genericSelected);
      const { results, elapsedMs } = scoreGenericOutliers(f.rows, cols, idCol, amtCol, labelCol);
      progFill.style.width = "100%";
      state.batchResults = results;
      state.batchSkipped = Math.max(0, f.rows.length - results.length);
      state.batchLatencyMs = elapsedMs;
      state.batchRunMode = "generic";
      toast(`Scored ${results.length} rows with Generic Outlier Preview (non-ML)`, "warn");
    }
    setTimeout(() => { progWrap.style.display = "none"; progFill.style.width = "0%"; }, 250);
    setBatchStep(3);
    renderBatch();
  } catch (err) {
    progWrap.style.display = "none";
    toast(`Scoring failed: ${err.message}`, "error");
    const alertEl = document.getElementById("batch-schema-alert");
    alertEl.className = "alert error";
    alertEl.textContent = err.message;
  }
}

function renderBatch() {
  const all = state.batchResults;
  const rev = all.filter((x) => x.decision === "review");
  const modePill = document.getElementById("batch-active-mode-pill");
  modePill.className = `mode-pill ${state.batchRunMode === "lof" ? "ml" : "generic"}`;
  modePill.textContent = state.batchRunMode === "lof" ? "LOF API (Frozen v1)" : "Generic Outlier Preview (Non-ML)";
  document.getElementById("batch-run-meta").textContent =
    state.batchRunMode === "lof"
      ? `Scored via live POST /api/score/batch`
      : `Robust z-score fallback (CSV lacked V1–V28 PCA features)`;

  document.getElementById("bk-total").textContent = String(all.length);
  document.getElementById("bk-skipped").textContent = state.batchSkipped ? `${state.batchSkipped} skipped` : "0 skipped";
  document.getElementById("bk-review").textContent = String(rev.length);
  document.getElementById("bk-approve").textContent = String(all.length - rev.length);
  document.getElementById("bk-rate").textContent = all.length ? `${((100 * rev.length) / all.length).toFixed(1)}%` : "—";
  document.getElementById("bk-lat").textContent = all.length ? `${state.batchLatencyMs.toFixed(1)} ms` : "—";
  document.getElementById("batch-export").disabled = all.length === 0;
  document.getElementById("batch-export-json").disabled = all.length === 0;
  document.getElementById("batch-push-queue").disabled = rev.length === 0;

  renderBatchHistogram(all);
  renderBatchEvalBox(all);

  let rows = state.batchFilter === "all" ? [...all] : all.filter((x) => x.decision === state.batchFilter);
  if (state.batchSearch.trim()) {
    const q = state.batchSearch.toLowerCase();
    rows = rows.filter(
      (r) => r.id.toLowerCase().includes(q) || r.reasons.join(" ").toLowerCase().includes(q) || String(r.amount).includes(q)
    );
  }
  rows.sort((a, b) => {
    if (state.batchSort === "score_desc") return b.score - a.score;
    if (state.batchSort === "score_asc") return a.score - b.score;
    if (state.batchSort === "amount_desc") return b.amount - a.amount;
    return a.id.localeCompare(b.id);
  });

  const tbody = document.getElementById("batch-tbody");
  tbody.innerHTML = "";
  document.getElementById("batch-empty").style.display = rows.length ? "none" : "block";
  rows.slice(0, 250).forEach((row) => {
    const tr = document.createElement("tr");
    tr.className = "clickable";
    const lblText = row.true_label === 1 ? "Fraud (1)" : row.true_label === 0 ? "Normal (0)" : "—";
    const chips = row.reasons.map((c) => `<span class="reason-chip">${escapeHtml(c)}</span>`).join("");
    tr.innerHTML = `
      <td class="mono" style="font-weight:600;">${escapeHtml(row.id)}</td>
      <td><span class="mode-pill ${row.mode === "lof" ? "ml" : "generic"}">${row.mode === "lof" ? "LOF" : "Outlier"}</span></td>
      <td>$${row.amount.toFixed(2)}</td>
      <td style="font-weight:700;">${row.score.toFixed(4)}</td>
      <td>${row.threshold.toFixed(2)}</td>
      <td><span class="badge ${row.decision}">${row.decision}</span></td>
      <td><div class="reason-chips">${chips}</div></td>
      <td>${lblText}</td>`;
    tr.addEventListener("click", () => {
      if (row.mode === "lof") {
        loadIntoScorer(row.features, `${row.id} (from Batch)`);
        location.hash = "#/scorer";
      } else {
        toast(`${row.id}: ${row.reasons.join(", ")}`, "info");
      }
    });
    tbody.appendChild(tr);
  });
}

function renderBatchHistogram(items) {
  const el = document.getElementById("batch-histogram");
  if (!items.length) { el.innerHTML = '<div class="empty">Run a batch job to visualize score distribution.</div>'; return; }
  const thr = items[0].threshold;
  const maxS = Math.max(thr * 1.4, ...items.map((x) => x.score));
  const minS = Math.min(0, ...items.map((x) => x.score));
  const bins = 14, counts = Array(bins).fill(0), step = (maxS - minS) / bins || 1;
  items.forEach((x) => counts[Math.min(bins - 1, Math.max(0, Math.floor((x.score - minS) / step)))]++);
  const maxC = Math.max(1, ...counts);
  const W = 540, H = 200, padL = 32, padR = 16, padT = 18, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB, bw = plotW / bins;
  const tx = padL + ((thr - minS) / (maxS - minS || 1)) * plotW;
  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  if (state.showGrid) {
    [0.25, 0.5, 0.75, 1].forEach((frac) => {
      const gy = padT + plotH * (1 - frac);
      svg += `<line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="${getComputedStyle(document.documentElement).getPropertyValue("--chart-grid").trim() || "#e3efe7"}" stroke-dasharray="4 4"/>`;
    });
  }
  svg += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="${getComputedStyle(document.documentElement).getPropertyValue("--chart-grid").trim() || "#e3efe7"}"/>`;
  counts.forEach((c, i) => {
    const mid = minS + (i + 0.5) * step, h = (c / maxC) * plotH;
    svg += `<rect x="${padL + i * bw + 2}" y="${padT + plotH - h}" width="${Math.max(2, bw - 4)}" height="${h}" rx="4" fill="${mid >= thr ? "#ef4444" : (getComputedStyle(document.documentElement).getPropertyValue("--chart-primary").trim() || "#10b981")}"/>`;
    if (c > 0) svg += `<text x="${padL + i * bw + bw / 2}" y="${padT + plotH - h - 4}" text-anchor="middle" font-size="9.5" fill="#475569">${c}</text>`;
  });
  svg += `<line x1="${tx}" y1="${padT - 4}" x2="${tx}" y2="${H - padB}" stroke="#0f172a" stroke-width="2" stroke-dasharray="4 3"/>`;
  svg += `<text x="${Math.min(W - 60, tx + 4)}" y="${padT + 8}" font-size="10" font-weight="700" fill="#0f172a">thr ${thr.toFixed(2)}</text>`;
  svg += `<text x="${padL}" y="${H - 10}" font-size="10" fill="#64748b">${minS.toFixed(2)}</text>`;
  svg += `<text x="${W - padR}" y="${H - 10}" text-anchor="end" font-size="10" fill="#64748b">${maxS.toFixed(2)}</text></svg>`;
  el.innerHTML = svg;
}

function renderBatchEvalBox(items) {
  const el = document.getElementById("batch-eval-box");
  if (!items.length) { el.innerHTML = '<div class="empty">No batch results yet.</div>'; return; }
  const labeled = items.filter((x) => x.true_label === 0 || x.true_label === 1);
  if (labeled.length) {
    const tp = labeled.filter((x) => x.decision === "review" && x.true_label === 1).length;
    const fp = labeled.filter((x) => x.decision === "review" && x.true_label === 0).length;
    const fn = labeled.filter((x) => x.decision === "approve" && x.true_label === 1).length;
    const tn = labeled.filter((x) => x.decision === "approve" && x.true_label === 0).length;
    el.innerHTML = `<div class="grid-2-tight">
      <div class="kpi" style="padding:12px;"><span class="kpi-label">True Positives</span><span class="kpi-val" style="color:var(--ok);">${tp}</span></div>
      <div class="kpi" style="padding:12px;"><span class="kpi-label">False Positives</span><span class="kpi-val" style="color:var(--warn);">${fp}</span></div>
      <div class="kpi" style="padding:12px;"><span class="kpi-label">Missed Frauds</span><span class="kpi-val" style="color:var(--danger);">${fn}</span></div>
      <div class="kpi" style="padding:12px;"><span class="kpi-label">True Negatives</span><span class="kpi-val">${tn}</span></div>
    </div><p class="card-sub">Counts for this batch only — see <strong>Model Analytics</strong> for official frozen v1 test metrics.</p>`;
    return;
  }
  const flagged = items.filter((x) => x.decision === "review").length;
  el.innerHTML = `<div class="alert ${state.batchRunMode === "lof" ? "info" : "warn"}">
    ${state.batchRunMode === "lof"
      ? `Scored via <strong>LOF API</strong>. No <code>Class</code> column provided — <strong>${flagged}</strong> transaction(s) flagged for analyst review.`
      : `Scored via <strong>Generic Outlier Preview (non-ML)</strong> because the uploaded CSV lacked <code>V1–V28</code>. Flagged <strong>${flagged}</strong> statistical outlier(s) (robust z-score &ge; 3.5). Push flagged rows to the Analyst Queue to triage.`}
  </div>`;
}

// Upload handlers with real FileReader progress bar & step animations
function readFileWithProgress(file, onProgress) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onprogress = (ev) => {
      if (ev.lengthComputable) onProgress(Math.round((ev.loaded / ev.total) * 60));
    };
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read file."));
    reader.readAsText(file);
  });
}

async function handleFileUpload(file) {
  const progCard = document.getElementById("batch-upload-progress");
  const progFill = document.getElementById("bup-fill");
  const progLabel = document.getElementById("bup-label");
  const progPct = document.getElementById("bup-pct");
  const infoBox = document.getElementById("batch-upload-info");

  infoBox.style.display = "none";
  progCard.style.display = "block";
  setTopLoader(true);
  const setStep = (pct, label) => {
    progFill.style.width = `${pct}%`;
    progPct.textContent = `${pct}%`;
    progLabel.textContent = label;
  };

  try {
    setStep(12, `Reading ${file.name}…`);
    const text = await readFileWithProgress(file, (p) => setStep(Math.max(15, p), `Reading ${file.name}…`));
    setStep(72, "Detecting delimiter & parsing rows…");
    await sleep(220);
    const parsed = parseDynamicCsv(text, file.name);
    setStep(90, `Profiling ${parsed.headers.length} columns across ${parsed.rows.length.toLocaleString()} rows…`);
    await sleep(220);
    state.csvFile = parsed;
    autoMapColumns(parsed.profiles);
    renderUploadPreview();
    renderMapper();
    setStep(100, "Upload complete!");
    await sleep(260);
    progCard.style.display = "none";
    toast(`Loaded ${parsed.name}: ${parsed.rows.length} rows, ${parsed.headers.length} columns`, "ok");
  } catch (err) {
    progCard.style.display = "none";
    toast(`CSV error: ${err.message}`, "error");
  } finally {
    setTopLoader(false);
  }
}

const dropzone = document.getElementById("batch-dropzone");
const fileInput = document.getElementById("batch-file-input");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files[0]) handleFileUpload(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => { if (fileInput.files[0]) handleFileUpload(fileInput.files[0]); });

document.getElementById("batch-goto-step2").addEventListener("click", () => { renderMapper(); setBatchStep(2); });
document.getElementById("batch-back-step1").addEventListener("click", () => setBatchStep(1));
document.getElementById("batch-back-step2").addEventListener("click", () => { renderMapper(); setBatchStep(2); });
document.getElementById("batch-auto-map").addEventListener("click", () => {
  if (!state.csvFile) return;
  autoMapColumns(state.csvFile.profiles);
  renderMapper();
  toast("Re-ran automatic column mapping", "info");
});
document.getElementById("mode-card-lof").addEventListener("click", () => {
  if (getMissingLofTargets().length === 0) { state.scoringMode = "lof"; renderMapper(); }
  else toast("Map all V1–V28 + Amount columns first to use Exact LOF Mode.", "warn");
});
document.getElementById("mode-card-generic").addEventListener("click", () => {
  state.scoringMode = "generic";
  renderMapper();
});
document.getElementById("batch-start-score").addEventListener("click", runMappedBatchScoring);

document.getElementById("batch-dl-template").addEventListener("click", () => {
  const cols = ["TransactionID", ...ALL_V, "Amount", "Class"];
  const zeros = ["TX-0001", ...ALL_V.map(() => "0"), "25.00", ""];
  const blob = new Blob([cols.join(",") + "\n" + zeros.join(",") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "lof_template.csv";
  a.click();
});

document.getElementById("batch-run-sample").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  setBtnLoading(btn, true, "Loading 25 rows…");
  setTopLoader(true);
  try {
    const csvText = await fetch("./data/val_sample.csv").then((r) => r.text());
    state.csvFile = parseDynamicCsv(csvText, "validation_sample_25.csv");
    autoMapColumns(state.csvFile.profiles);
    renderUploadPreview();
    renderMapper();
    await sleep(320);
    await runMappedBatchScoring();
  } finally {
    setTopLoader(false);
    setBtnLoading(btn, false);
  }
});

document.querySelectorAll("[data-bfilter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-bfilter]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.batchFilter = btn.dataset.bfilter;
    renderBatch();
  });
});
document.getElementById("batch-search").addEventListener("input", (e) => { state.batchSearch = e.target.value; renderBatch(); });
document.getElementById("batch-sort").addEventListener("change", (e) => { state.batchSort = e.target.value; renderBatch(); });

document.getElementById("batch-export").addEventListener("click", () => {
  if (!state.batchResults.length) return;
  const header = "id,mode,amount,score,threshold,decision,reasons,true_label\n";
  const rows = state.batchResults
    .map((r) => `"${r.id}",${r.mode},${r.amount},${r.score},${r.threshold},${r.decision},"${r.reasons.join("; ")}",${r.true_label ?? ""}`)
    .join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([header + rows], { type: "text/csv" }));
  a.download = "fraud_batch_scores.csv";
  a.click();
});

document.getElementById("batch-export-json").addEventListener("click", () => {
  if (!state.batchResults.length) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(state.batchResults, null, 2)], { type: "application/json" }));
  a.download = "fraud_batch_scores.json";
  a.click();
});

document.getElementById("batch-push-queue").addEventListener("click", () => {
  let added = 0;
  state.batchResults.filter((x) => x.decision === "review").forEach((f) => {
    if (!state.queue.some((q) => q.id === f.id)) {
      state.queue.unshift({
        id: f.id,
        mode: f.mode,
        source: f.source,
        amount: f.amount,
        score: f.score,
        threshold: f.threshold,
        status: "pending",
        addedAt: new Date().toLocaleTimeString(),
        notes: "",
        reasons: f.reasons,
        features: f.features,
        trueLabel: f.true_label,
      });
      added++;
    }
  });
  saveQueue();
  toast(`Pushed ${added} flagged case(s) to Analyst Queue`, "ok");
});

/* ==================== ANALYST QUEUE ==================== */
function renderQueue() {
  const counts = {
    pending: state.queue.filter((c) => c.status === "pending").length,
    confirmed_fraud: state.queue.filter((c) => c.status === "confirmed_fraud").length,
    false_positive: state.queue.filter((c) => c.status === "false_positive").length,
    escalated: state.queue.filter((c) => c.status === "escalated").length,
  };
  const resolved = counts.confirmed_fraud + counts.false_positive;
  const prec = resolved ? `${((100 * counts.confirmed_fraud) / resolved).toFixed(1)}%` : "—";
  document.getElementById("queue-kpis").innerHTML = `
    <div class="kpi"><span class="kpi-label">Pending Review</span><span class="kpi-val" style="color:var(--warn);">${counts.pending}</span></div>
    <div class="kpi"><span class="kpi-label">Confirmed Fraud</span><span class="kpi-val" style="color:var(--danger);">${counts.confirmed_fraud}</span></div>
    <div class="kpi"><span class="kpi-label">False Positives</span><span class="kpi-val" style="color:var(--ok);">${counts.false_positive}</span></div>
    <div class="kpi"><span class="kpi-label">Escalated</span><span class="kpi-val">${counts.escalated}</span></div>
    <div class="kpi"><span class="kpi-label">Reviewed Precision</span><span class="kpi-val">${prec}</span><span class="kpi-note">${resolved} resolved</span></div>`;

  let list = state.queueFilter === "all" ? [...state.queue] : state.queue.filter((c) => c.status === state.queueFilter);
  if (state.queueSearch.trim()) {
    const q = state.queueSearch.toLowerCase();
    list = list.filter((c) => c.id.toLowerCase().includes(q) || (c.notes || "").toLowerCase().includes(q) || (c.source || "").toLowerCase().includes(q));
  }

  const tbody = document.getElementById("queue-tbody");
  tbody.innerHTML = "";
  document.getElementById("queue-empty").style.display = list.length ? "none" : "block";
  list.forEach((c) => {
    const mode = c.mode === "generic" ? "generic" : "lof";
    const tr = document.createElement("tr");
    tr.className = `clickable ${state.selectedCaseId === c.id ? "selected" : ""}`;
    tr.innerHTML = `
      <td class="mono" style="font-weight:600;">${escapeHtml(c.id)}</td>
      <td><span class="mode-pill ${mode === "lof" ? "ml" : "generic"}">${mode === "lof" ? "LOF" : "Outlier"}</span></td>
      <td>$${Number(c.amount).toFixed(2)}</td>
      <td style="font-weight:600;">${Number(c.score).toFixed(3)}</td>
      <td><span class="badge ${c.status}">${c.status.replace("_", " ")}</span></td>
      <td class="muted">${escapeHtml(c.addedAt)}</td>`;
    tr.addEventListener("click", () => { state.selectedCaseId = c.id; renderQueue(); });
    tbody.appendChild(tr);
  });
  renderQueueDetail();
}

function renderQueueDetail() {
  const box = document.getElementById("queue-detail");
  const item = state.queue.find((c) => c.id === state.selectedCaseId);
  if (!item) { box.innerHTML = '<div class="empty">Select a case from the queue to review and resolve.</div>'; return; }
  const trueLbl = item.trueLabel === 1 ? "Fraud (validation)" : item.trueLabel === 0 ? "Normal (validation)" : "Unlabeled / Live";
  const reasonHtml = (item.reasons || []).length ? `<div class="reason-chips" style="margin-bottom:12px;">${item.reasons.map((r) => `<span class="reason-chip">${escapeHtml(r)}</span>`).join("")}</div>` : "";
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <div><div class="mono" style="font-weight:700;font-size:1rem;">${escapeHtml(item.id)}</div><div class="card-sub">${escapeHtml(item.source)} &middot; ${trueLbl}</div></div>
      <span class="badge ${item.status}">${item.status.replace("_", " ")}</span>
    </div>
    ${reasonHtml}
    <div class="grid-2-tight">
      <div class="kpi" style="padding:10px 12px;"><span class="kpi-label">Amount</span><span class="kpi-val" style="font-size:1.15rem;">$${Number(item.amount).toFixed(2)}</span></div>
      <div class="kpi" style="padding:10px 12px;"><span class="kpi-label">Score / Thr</span><span class="kpi-val" style="font-size:1.15rem;">${Number(item.score).toFixed(3)} <span class="muted" style="font-size:0.8rem;">/ ${Number(item.threshold).toFixed(2)}</span></span></div>
    </div>
    <h4 class="card-title" style="font-size:0.82rem;margin-bottom:8px;">Top Numeric Deviations</h4>
    <div class="dev-list" id="qd-devs"></div>
    <div class="spacer-sm"></div>
    <label for="qd-notes" class="card-title" style="font-size:0.82rem;display:block;margin-bottom:4px;">Analyst Notes</label>
    <textarea id="qd-notes" placeholder="Document verification outcome...">${escapeHtml(item.notes || "")}</textarea>
    <div class="spacer-sm"></div>
    <div class="btn-row">
      <button type="button" class="btn btn-danger btn-sm" data-qact="confirmed_fraud">Confirm Fraud</button>
      <button type="button" class="btn btn-ok btn-sm" data-qact="false_positive">Mark False Positive</button>
      <button type="button" class="btn btn-warn btn-sm" data-qact="escalated">Escalate</button>
      <button type="button" class="btn btn-sm" data-qact="pending">Reopen</button>
    </div>`;
  renderDeviations(item.features, "qd-devs");
  box.querySelectorAll("[data-qact]").forEach((btn) => {
    btn.addEventListener("click", () => {
      item.status = btn.dataset.qact;
      item.notes = document.getElementById("qd-notes").value;
      saveQueue();
      renderQueue();
      toast(`Updated ${item.id} → ${item.status.replace("_", " ")}`, "ok");
    });
  });
}

document.querySelectorAll("[data-qfilter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-qfilter]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.queueFilter = btn.dataset.qfilter;
    renderQueue();
  });
});
document.getElementById("queue-search").addEventListener("input", (e) => { state.queueSearch = e.target.value; renderQueue(); });

document.getElementById("queue-seed-btn").addEventListener("click", async () => {
  try {
    const samples = state.valSamples || await fetch("./data/val_samples.json").then((r) => r.json());
    const body = await scoreBatchSmart(samples.map((s) => s.features));
    let added = 0;
    body.results.forEach((res, idx) => {
      if (res.decision === "review" && !state.queue.some((q) => q.id === samples[idx].id)) {
        state.queue.push({
          id: samples[idx].id,
          mode: "lof",
          source: body.precomputed ? "Validation sample (precomputed)" : "Validation sample",
          amount: samples[idx].features.Amount,
          score: res.score,
          threshold: res.threshold,
          status: "pending",
          addedAt: new Date().toLocaleTimeString(),
          notes: "",
          reasons: ["LOF anomaly score >= 3.04"],
          features: samples[idx].features,
          trueLabel: samples[idx].true_label,
        });
        added++;
      }
    });
    if (state.queue.length && !state.selectedCaseId) state.selectedCaseId = state.queue[0].id;
    saveQueue();
    renderQueue();
    toast(`Loaded ${added} flagged validation case(s)${body.precomputed ? " (precomputed LOF)" : ""}`, "ok");
  } catch (err) {
    toast(`Could not load samples: ${err.message}`, "error");
  }
});

document.getElementById("queue-export-btn").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(state.queue, null, 2)], { type: "application/json" }));
  a.download = "analyst_queue_backup.json";
  a.click();
});

document.getElementById("queue-import-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const arr = JSON.parse(await file.text());
    if (!Array.isArray(arr)) throw new Error("Expected a JSON array of cases.");
    state.queue = arr;
    saveQueue();
    renderQueue();
    toast(`Imported ${arr.length} queue case(s)`, "ok");
  } catch (err) {
    toast(`Import failed: ${err.message}`, "error");
  }
});

document.getElementById("queue-clear-btn").addEventListener("click", () => {
  state.queue = [];
  state.selectedCaseId = null;
  saveQueue();
  renderQueue();
  toast("Cleared analyst queue", "info");
});

/* ==================== MODEL ANALYTICS ==================== */
function renderAnalytics() {
  if (!state.phase4) return;
  const opt = state.thrTab;
  document.getElementById("analytics-tbody").innerHTML = ["LOF", "IsolationForest"]
    .map((m) => {
      const d = state.phase4.models[m].thresholds[opt];
      const t = d.test, v = d.val, ci = d.test_ci_95;
      const isRec = m === "LOF" && opt === "A_best_f1";
      return `<tr style="${isRec ? "background:var(--accent-soft);font-weight:600;" : ""}">
        <td>${m}${isRec ? ' <span class="badge ok" style="margin-left:4px;">Recommended</span>' : ""}</td>
        <td>${d.threshold.toFixed(4)}</td><td>${v.pr_auc.toFixed(4)}</td>
        <td>${t.pr_auc.toFixed(4)} <span class="muted">[${ci.pr_auc[0].toFixed(4)}, ${ci.pr_auc[1].toFixed(4)}]</span></td>
        <td>${t.precision.toFixed(4)} <span class="muted">[${ci.precision[0].toFixed(4)}, ${ci.precision[1].toFixed(4)}]</span></td>
        <td>${t.recall.toFixed(4)} <span class="muted">[${ci.recall[0].toFixed(4)}, ${ci.recall[1].toFixed(4)}]</span></td>
        <td>${t.f1.toFixed(4)}</td><td>${t.tp} / ${t.fp} / ${t.fn}</td><td>${t.fp_per_day.toFixed(1)}</td></tr>`;
    })
    .join("");
  const notes = {
    A_best_f1: "Option A (Best F1 on validation): Chosen final strategy. LOF catches 50% more fraud than Option B on validation while keeping test FP/day at 106.6 (eq. contamination 0.088%).",
    B_100_per_day: "Option B (~100 alerts/day scaled to validation time span): Fallback if analyst capacity is strictly capped. Notice Isolation Forest catches 0/74 frauds at this budget.",
    C_recall_80pct: "Option C (≥80% recall on validation): Impractical for human review — triggers 5,100+ false positives per day on test.",
  };
  document.getElementById("analytics-thr-note").textContent = notes[opt];
  renderAllAnalyticsCharts();
}

function getChartTheme() {
  const cs = getComputedStyle(document.documentElement);
  return {
    grid: cs.getPropertyValue("--chart-grid").trim() || "#e8ecf1",
    text: cs.getPropertyValue("--text-secondary").trim() || "#5e6a7c",
    muted: cs.getPropertyValue("--text-muted").trim() || "#8b95a5",
    line: cs.getPropertyValue("--text").trim() || "#0f2444",
    prim: cs.getPropertyValue("--chart-primary").trim() || "#c81e4a",
    primLbl: cs.getPropertyValue("--chart-primary-label").trim() || "#9f1239",
    sec: cs.getPropertyValue("--chart-secondary").trim() || "#0f2444",
    ok: cs.getPropertyValue("--ok").trim() || "#0f7a53",
    warn: cs.getPropertyValue("--warn").trim() || "#b45309",
  };
}

function renderAllAnalyticsCharts() {
  if (!state.phase4 || !state.curves) return;
  renderImbalanceChart();
  renderPrCurvesChart();
  renderLofThrChart();
  renderConfusionMatrices();
  renderValVsTestChart();
  renderV2HorizontalChart("an-chart-v2");
}

function renderImbalanceChart() {
  const el = document.getElementById("an-chart-imbalance");
  if (!el || !state.curves) return;
  const c = getChartTheme();
  const norm = state.curves.raw_counts.normal;
  const fraud = state.curves.raw_counts.fraud;
  const tot = state.curves.raw_counts.total;
  const isLog = state.imbScale === "log";
  const W = 520, H = 250, padL = 62, padR = 24, padT = 36, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const scaleFn = (v) => isLog ? (Math.log10(Math.max(100, v)) - 2) / (6 - 2) : v / 320000;
  const yPos = (v) => padT + plotH * (1 - scaleFn(v));
  const ticks = isLog ? [100, 1000, 10000, 100000, 1000000] : [0, 80000, 160000, 240000, 320000];

  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  ticks.forEach((tk) => {
    const y = yPos(tk);
    if (state.showGrid || tk === ticks[0]) {
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${c.grid}" ${tk === ticks[0] ? "" : 'stroke-dasharray="4 4"'}/>`;
    }
    const lbl = tk >= 1000 ? `${tk / 1000}k` : String(tk);
    svg += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="${c.muted}">${lbl}</text>`;
  });
  const items = [
    { lbl: "Normal (0)", v: norm, col: c.sec, pct: ((100 * norm) / tot).toFixed(2) },
    { lbl: "Fraud (1)", v: fraud, col: c.prim, pct: ((100 * fraud) / tot).toFixed(4) },
  ];
  items.forEach((it, idx) => {
    const cx = padL + plotW * (idx === 0 ? 0.30 : 0.70);
    const bw = 96;
    const y = yPos(it.v);
    const h = Math.max(4, padT + plotH - y);
    svg += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${h}" rx="7" fill="${it.col}"/>`;
    svg += `<text x="${cx}" y="${y - 8}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${c.line}">${it.v.toLocaleString()} (${it.pct}%)</text>`;
    svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="12" font-weight="700" fill="${c.text}">${it.lbl}</text>`;
  });
  el.innerHTML = svg + `</svg>`;
}

function renderPrCurvesChart() {
  const el = document.getElementById("an-chart-pr");
  if (!el || !state.curves || !state.phase4) return;
  const c = getChartTheme();
  const W = 520, H = 250, padL = 46, padR = 20, padT = 36, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xPos = (r) => padL + plotW * r;
  const yPos = (p) => padT + plotH * (1 - p);

  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tk) => {
    const y = yPos(tk), x = xPos(tk);
    if (state.showGrid || tk === 0) {
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${c.grid}" ${tk === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
      if (tk > 0) svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${c.grid}" stroke-dasharray="4 4"/>`;
    }
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${c.muted}">${tk.toFixed(2)}</text>`;
    svg += `<text x="${x}" y="${H - 14}" text-anchor="middle" font-size="11" fill="${c.muted}">${tk.toFixed(2)}</text>`;
  });
  const toPts = (arr) => arr.map(([r, p]) => `${xPos(r).toFixed(1)},${yPos(p).toFixed(1)}`).join(" ");
  svg += `<polyline fill="none" stroke="${c.sec}" stroke-width="2" stroke-linejoin="round" opacity="0.72" points="${toPts(state.curves.pr_curve_if)}"/>`;
  svg += `<polyline fill="none" stroke="${c.prim}" stroke-width="2.6" stroke-linejoin="round" points="${toPts(state.curves.pr_curve_lof)}"/>`;

  // Mark LOF A / B / C points
  const ptsMark = [
    { opt: "A_best_f1", lbl: "A", col: c.prim },
    { opt: "B_100_per_day", lbl: "B", col: c.ok },
    { opt: "C_recall_80pct", lbl: "C", col: c.warn },
  ];
  ptsMark.forEach((m) => {
    const v = state.phase4.models.LOF.thresholds[m.opt].val;
    const cx = xPos(v.recall), cy = yPos(v.precision);
    svg += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${m.col}" stroke="#fff" stroke-width="1.8"/>`;
    svg += `<text x="${cx + 8}" y="${cy - 5}" font-size="10.5" font-weight="800" fill="${c.line}">${m.lbl}</text>`;
  });
  svg += `<line x1="${padL}" y1="14" x2="${padL + 18}" y2="14" stroke="${c.prim}" stroke-width="3"/><text x="${padL + 24}" y="18" font-size="11" font-weight="700" fill="${c.text}">LOF (0.4271)</text>`;
  svg += `<line x1="${padL + 118}" y1="14" x2="${padL + 136}" y2="14" stroke="${c.sec}" stroke-width="2.5"/><text x="${padL + 142}" y="18" font-size="11" font-weight="700" fill="${c.text}">IF (0.0380)</text>`;
  el.innerHTML = svg + `</svg>`;
}

function renderLofThrChart() {
  const el = document.getElementById("an-chart-thr");
  if (!el || !state.curves || !state.decision) return;
  const c = getChartTheme();
  const W = 520, H = 250, padL = 46, padR = 20, padT = 36, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xPos = (t) => padL + plotW * ((t - 1.2) / (4.4 - 1.2));
  const yPos = (v) => padT + plotH * (1 - v);

  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tk) => {
    const y = yPos(tk);
    if (state.showGrid || tk === 0) svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${c.grid}" ${tk === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${c.muted}">${tk.toFixed(2)}</text>`;
  });
  [1.5, 2.0, 2.5, 3.0, 3.5, 4.0].forEach((tk) => {
    svg += `<text x="${xPos(tk)}" y="${H - 14}" text-anchor="middle" font-size="11" fill="${c.muted}">${tk.toFixed(1)}</text>`;
  });
  const pts = state.curves.lof_thr_curve;
  const line = (colIdx) => pts.map((r) => `${xPos(r[0]).toFixed(1)},${yPos(r[colIdx]).toFixed(1)}`).join(" ");
  svg += `<polyline fill="none" stroke="${c.sec}" stroke-width="2" points="${line(1)}"/>`;
  svg += `<polyline fill="none" stroke="${c.warn}" stroke-width="2" points="${line(2)}"/>`;
  svg += `<polyline fill="none" stroke="${c.prim}" stroke-width="2.6" points="${line(3)}"/>`;

  const tx = xPos(state.decision.recommended_threshold);
  svg += `<line x1="${tx}" y1="${padT}" x2="${tx}" y2="${H - padB}" stroke="${c.line}" stroke-width="1.8" stroke-dasharray="5 3"/>`;
  svg += `<text x="${tx + 5}" y="${padT + 14}" font-size="10.5" font-weight="700" fill="${c.line}">A: ${state.decision.recommended_threshold.toFixed(2)}</text>`;
  svg += `<line x1="${padL}" y1="14" x2="${padL + 16}" y2="14" stroke="${c.sec}" stroke-width="2.5"/><text x="${padL + 22}" y="18" font-size="11" font-weight="600" fill="${c.text}">Precision</text>`;
  svg += `<line x1="${padL + 90}" y1="14" x2="${padL + 106}" y2="14" stroke="${c.warn}" stroke-width="2.5"/><text x="${padL + 112}" y="18" font-size="11" font-weight="600" fill="${c.text}">Recall</text>`;
  svg += `<line x1="${padL + 166}" y1="14" x2="${padL + 182}" y2="14" stroke="${c.prim}" stroke-width="3"/><text x="${padL + 188}" y="18" font-size="11" font-weight="700" fill="${c.text}">F1</text>`;
  el.innerHTML = svg + `</svg>`;
}

function renderConfusionMatrices() {
  const el = document.getElementById("an-chart-cm");
  if (!el || !state.phase4) return;
  const lof = state.phase4.models.LOF.thresholds.A_best_f1.test;
  const ifo = state.phase4.models.IsolationForest.thresholds.A_best_f1.test;
  const card = (name, d) => `
    <div class="cm-block">
      <h4>${name} (Option A)</h4>
      <div class="cm-grid">
        <div class="cm-cell tn"><div class="cm-tag">TN</div><div class="cm-num">${d.tn.toLocaleString()}</div><div class="cm-sub">Safe approved</div></div>
        <div class="cm-cell fp"><div class="cm-tag">FP</div><div class="cm-num">${d.fp.toLocaleString()}</div><div class="cm-sub">False alarms</div></div>
        <div class="cm-cell fn"><div class="cm-tag">FN</div><div class="cm-num">${d.fn.toLocaleString()}</div><div class="cm-sub">Missed fraud</div></div>
        <div class="cm-cell tp"><div class="cm-tag">TP</div><div class="cm-num">${d.tp.toLocaleString()}</div><div class="cm-sub">Fraud caught</div></div>
      </div>
    </div>`;
  el.innerHTML = `<div class="cm-pair">${card("LOF (Final)", lof)}${card("Isolation Forest", ifo)}</div>`;
}

function renderValVsTestChart() {
  const el = document.getElementById("an-chart-vt");
  if (!el || !state.phase4) return;
  const c = getChartTheme();
  const d = state.phase4.models.LOF.thresholds.A_best_f1;
  const metrics = [
    { key: "PR-AUC", v: d.val.pr_auc, t: d.test.pr_auc, ci: d.test_ci_95.pr_auc },
    { key: "Precision", v: d.val.precision, t: d.test.precision, ci: d.test_ci_95.precision },
    { key: "Recall", v: d.val.recall, t: d.test.recall, ci: d.test_ci_95.recall },
    { key: "F1", v: d.val.f1, t: d.test.f1, ci: null },
  ];
  const W = 520, H = 250, padL = 44, padR = 16, padT = 36, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yPos = (val) => padT + plotH * (1 - val / 0.8);
  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  [0, 0.2, 0.4, 0.6, 0.8].forEach((tk) => {
    const y = yPos(tk);
    if (state.showGrid || tk === 0) svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${c.grid}" ${tk === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${c.muted}">${tk.toFixed(1)}</text>`;
  });
  const grpW = plotW / metrics.length;
  metrics.forEach((m, idx) => {
    const cx = padL + grpW * idx + grpW / 2, bw = 32;
    svg += `<rect x="${cx - bw - 3}" y="${yPos(m.v)}" width="${bw}" height="${Math.max(2, padT + plotH - yPos(m.v))}" rx="6" fill="${c.sec}"/>`;
    svg += `<rect x="${cx + 3}" y="${yPos(m.t)}" width="${bw}" height="${Math.max(2, padT + plotH - yPos(m.t))}" rx="6" fill="${c.prim}"/>`;
    if (m.ci) {
      const mx = cx + 3 + bw / 2, y0 = yPos(m.ci[0]), y1 = yPos(m.ci[1]);
      svg += `<line x1="${mx}" y1="${y0}" x2="${mx}" y2="${y1}" stroke="${c.line}" stroke-width="1.6"/>`;
      svg += `<line x1="${mx - 5}" y1="${y0}" x2="${mx + 5}" y2="${y0}" stroke="${c.line}" stroke-width="1.6"/>`;
      svg += `<line x1="${mx - 5}" y1="${y1}" x2="${mx + 5}" y2="${y1}" stroke="${c.line}" stroke-width="1.6"/>`;
    }
    svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${c.text}">${m.key}</text>`;
  });
  svg += `<rect x="${padL}" y="8" width="12" height="12" rx="3" fill="${c.sec}"/><text x="${padL + 18}" y="18" font-size="11" font-weight="600" fill="${c.text}">Validation</text>`;
  svg += `<rect x="${padL + 96}" y="8" width="12" height="12" rx="3" fill="${c.prim}"/><text x="${padL + 114}" y="18" font-size="11" font-weight="600" fill="${c.text}">Test (95% CI)</text>`;
  el.innerHTML = svg + `</svg>`;
}

function renderV2HorizontalChart(targetId) {
  const el = document.getElementById(targetId);
  if (!el) return;
  const c = getChartTheme();
  const W = 520, H = 250, padL = 160, padR = 54, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xPos = (v) => padL + plotW * v;
  const rowH = plotH / V2_SUMMARY.length;
  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tk) => {
    const x = xPos(tk);
    if (state.showGrid || tk === 0) svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${c.grid}" ${tk === 0 ? "" : 'stroke-dasharray="4 4"'}/>`;
    svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="11" fill="${c.muted}">${tk.toFixed(2)}</text>`;
  });
  V2_SUMMARY.forEach((m, idx) => {
    const y = padT + idx * rowH + rowH * 0.2, bh = rowH * 0.56, cy = y + bh / 2;
    svg += `<text x="${padL - 10}" y="${cy + 4}" text-anchor="end" font-size="11" font-weight="650" fill="${c.text}">${m.name}</text>`;
    svg += `<rect x="${padL}" y="${y}" width="${Math.max(4, xPos(m.mean) - padL)}" height="${bh}" rx="6" fill="${idx === 0 ? c.prim : idx === 1 ? c.sec : m.color}"/>`;
    svg += `<line x1="${xPos(m.lo)}" y1="${cy}" x2="${xPos(m.hi)}" y2="${cy}" stroke="${c.line}" stroke-width="1.8"/>`;
    svg += `<text x="${xPos(m.hi) + 8}" y="${cy + 4}" font-size="11" font-weight="700" fill="${c.line}">${m.mean.toFixed(3)}</text>`;
  });
  el.innerHTML = svg + `</svg>`;
}

document.querySelectorAll("[data-imb]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-imb]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.imbScale = btn.dataset.imb;
    renderImbalanceChart();
  });
});

document.querySelectorAll("[data-thr]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-thr]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.thrTab = btn.dataset.thr;
    renderAnalytics();
  });
});

const lightbox = document.getElementById("lightbox");
document.querySelectorAll("[data-lightbox]").forEach((img) => {
  img.addEventListener("click", () => {
    document.getElementById("lightbox-title").textContent = img.dataset.lightbox;
    document.getElementById("lightbox-img").src = img.src;
    document.getElementById("lightbox-img").alt = img.alt;
    lightbox.showModal();
  });
});
document.getElementById("lightbox-close").addEventListener("click", () => lightbox.close());
lightbox.addEventListener("click", (e) => { if (e.target === lightbox) lightbox.close(); });

/* ==================== SYSTEM HEALTH ==================== */
async function pingHealth() {
  const dot = document.getElementById("sidebar-dot");
  const title = document.getElementById("sidebar-api-title");
  try {
    const t0 = performance.now();
    const r = await fetch("./api/health");
    const ms = performance.now() - t0;
    const ct = r.headers.get("content-type") || "";
    if (!r.ok || !ct.includes("application/json")) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    state.staticMode = false;
    state.health = data;
    state.healthPings.push(ms);
    if (state.healthPings.length > 20) state.healthPings.shift();
    if (dot) dot.className = "pulse-dot online";
    if (title) title.textContent = `${data.model_name} · Online (${ms.toFixed(0)} ms)`;
    document.getElementById("sys-status").textContent = "Healthy";
    document.getElementById("sys-status").style.color = "var(--ok)";
    document.getElementById("sys-model").textContent = data.model_name;
    document.getElementById("sys-thr").textContent = data.threshold.toFixed(4);
    document.getElementById("sys-lat").textContent = `${ms.toFixed(2)} ms`;
    renderHealthSpark();
  } catch {
    state.staticMode = true;
    const dec = state.decision;
    if (dot) dot.className = "pulse-dot offline";
    if (title) title.textContent = "Static Demo · Precomputed LOF";
    document.getElementById("sys-status").textContent = "Static Demo";
    document.getElementById("sys-status").style.color = "var(--warn)";
    if (dec) {
      document.getElementById("sys-model").textContent = `${dec.final_model} (precomputed)`;
      document.getElementById("sys-thr").textContent = dec.recommended_threshold.toFixed(4);
    }
    document.getElementById("sys-lat").textContent = "API local only";
  }
}

function renderHealthSpark() {
  const el = document.getElementById("sys-spark");
  const pts = state.healthPings;
  if (!pts.length) return;
  const cs = getComputedStyle(document.documentElement);
  const sparkCol = cs.getPropertyValue("--accent").trim() || "#0d9460";
  const gridCol = cs.getPropertyValue("--chart-grid").trim() || "#e3efe7";
  const mutedCol = cs.getPropertyValue("--text-muted").trim() || "#658071";
  const W = 540, H = 160, padL = 36, padR = 16, padT = 28, padB = 26;
  const maxV = Math.max(10, ...pts) * 1.25;
  const step = pts.length > 1 ? (W - padL - padR) / (pts.length - 1) : 0;
  const coords = pts.map((v, i) => [padL + i * step, H - padB - (v / maxV) * (H - padT - padB)]);
  const line = coords.map((p) => p.join(",")).join(" ");
  let svg = `<svg class="svg-chart" viewBox="0 0 ${W} ${H}">
    <defs><linearGradient id="sparkArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${sparkCol}" stop-opacity="0.26"/><stop offset="100%" stop-color="${sparkCol}" stop-opacity="0.02"/></linearGradient></defs>`;
  [0, maxV / 2, maxV].forEach((t) => {
    const y = H - padB - (t / maxV) * (H - padT - padB);
    if (state.showGrid || t === 0) {
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${gridCol}" stroke-dasharray="${t === 0 ? "" : "4 4"}"/>`;
    }
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="${mutedCol}">${t.toFixed(0)}</text>`;
  });
  if (coords.length > 1) {
    const area = `${padL},${H - padB} ${line} ${coords[coords.length - 1][0]},${H - padB}`;
    svg += `<polygon points="${area}" fill="url(#sparkArea)"/>`;
    svg += `<polyline fill="none" stroke="${sparkCol}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" points="${line}"/>`;
  }
  coords.forEach(([x, y]) => { svg += `<circle cx="${x}" cy="${y}" r="3.8" fill="#ffffff" stroke="${sparkCol}" stroke-width="2.2"/>`; });
  svg += `<text x="${padL}" y="15" font-size="11.5" font-weight="600" fill="${mutedCol}">max ${Math.max(...pts).toFixed(1)} ms · avg ${(pts.reduce((a, b) => a + b, 0) / pts.length).toFixed(1)} ms</text></svg>`;
  el.innerHTML = svg;
}

document.getElementById("sys-ping-btn").addEventListener("click", pingHealth);
document.getElementById("sys-poll-btn").addEventListener("click", (e) => {
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; e.target.textContent = "Start Live Poll (3s)"; }
  else { pingHealth(); state.pollTimer = setInterval(pingHealth, 3000); e.target.textContent = "Stop Live Poll"; }
});

document.querySelectorAll("[data-valtest]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const base = { ...PRESETS.normal.data };
    let bodyStr;
    if (btn.dataset.valtest === "neg") { base.Amount = -50; bodyStr = JSON.stringify(base); }
    else if (btn.dataset.valtest === "missing") { delete base.V14; bodyStr = JSON.stringify(base); }
    else if (btn.dataset.valtest === "extra") { base.merchant_name = "coffee_shop"; bodyStr = JSON.stringify(base); }
    else bodyStr = JSON.stringify(base).replace("9.17", "NaN");
    try {
      if (state.staticMode) {
        document.getElementById("sys-valtest-out").textContent = "Static demo mode (GitHub Pages): Pydantic /score validation tests require running FastAPI locally on port 8000.";
        return;
      }
      const r = await fetch("./api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: bodyStr });
      document.getElementById("sys-valtest-out").textContent = `HTTP ${r.status}\n${JSON.stringify(await r.json(), null, 2)}`;
    } catch (err) {
      document.getElementById("sys-valtest-out").textContent = `Request failed: ${err.message}`;
    }
  });
});

/* ==================== INTERACTIVE LIVE DEMO MODAL ==================== */
const demoModal = document.getElementById("demo-modal");

async function runLiveDemo() {
  const cases = [
    { key: "normal", explain: "Normal $9.17 payment matches past normal behavior → APPROVED instantly." },
    { key: "fraud", explain: "Real fraud ($144.62): strongly unusual PCA pattern (V14, V17, V12) → FLAGGED for analyst review!" },
    { key: "fp", explain: "Legitimate large payment ($1,676.60): unusual enough to trigger a false alarm — showing why human review exists." },
  ];
  const narrator = document.getElementById("demo-narrator");
  const rerunBtn = document.getElementById("demo-rerun");
  setBtnLoading(rerunBtn, true, "Running live…");
  setTopLoader(true);

  for (let i = 0; i < 3; i++) {
    const card = document.getElementById(`demo-card-${i}`);
    card.className = "demo-card";
    document.getElementById(`demo-score-${i}`).textContent = "—";
    document.getElementById(`demo-badge-${i}`).innerHTML = "";
  }

  try {
    for (let i = 0; i < cases.length; i++) {
      const card = document.getElementById(`demo-card-${i}`);
      const scoreEl = document.getElementById(`demo-score-${i}`);
      const badgeEl = document.getElementById(`demo-badge-${i}`);
      card.classList.add("scanning");
      scoreEl.innerHTML = `<span class="spinner" style="border-color:var(--accent);border-right-color:transparent;"></span>`;
      narrator.className = "alert info";
      narrator.textContent = state.staticMode
        ? `Replaying real precomputed LOF output for transaction ${i + 1} of 3 (static demo)…`
        : `Scanning transaction ${i + 1} of 3 against live FastAPI server…`;

      const p = PRESETS[cases[i].key];
      const [data] = await Promise.all([
        scoreSingleSmart(p.data),
        sleep(650),
      ]);

      card.classList.remove("scanning");
      card.classList.add(data.decision === "review" ? "done-warn" : "done-ok");
      scoreEl.textContent = `Score: ${data.score.toFixed(2)}`;
      const latLabel = data.precomputed ? "precomputed LOF" : `${data.latency_ms.toFixed(1)} ms`;
      badgeEl.innerHTML = `<span class="badge ${data.decision} ${data.decision === "review" ? "decision-pulse-warn" : "decision-pulse-ok"}">${data.decision}</span> <span class="muted" style="font-size:0.72rem;">${latLabel}</span>`;
      narrator.className = `alert ${data.decision === "review" ? "warn" : "success"}`;
      narrator.textContent = cases[i].explain;
      await sleep(750);
    }
    narrator.className = "alert info";
    narrator.innerHTML = "<strong>Demo complete!</strong> Now try editing values in <strong>Live Scorer</strong> or uploading your own CSV in <strong>Batch Studio</strong>.";
  } catch (err) {
    narrator.className = "alert error";
    narrator.textContent = `Demo failed: ${err.message}. Make sure the FastAPI server is running on port 8000.`;
  } finally {
    setTopLoader(false);
    setBtnLoading(rerunBtn, false);
  }
}

document.getElementById("btn-watch-demo").addEventListener("click", () => {
  demoModal.showModal();
  runLiveDemo();
});
document.getElementById("demo-rerun").addEventListener("click", runLiveDemo);
document.getElementById("demo-close").addEventListener("click", () => demoModal.close());
document.getElementById("demo-go-scorer").addEventListener("click", () => demoModal.close());
document.getElementById("demo-go-batch").addEventListener("click", () => demoModal.close());
demoModal.addEventListener("click", (e) => { if (e.target === demoModal) demoModal.close(); });

/* ==================== OVERVIEW ATTACHED-TAB QUICK CHECK ==================== */
let quickBasePayload = { ...PRESETS.fraud.data };

function paintSliderTrack(slider) {
  if (!slider) return;
  const min = Number(slider.min);
  const max = Number(slider.max);
  const val = Number(slider.value);
  const pct = ((val - min) / (max - min)) * 100;
  const dark = document.documentElement.getAttribute("data-mode") === "dark";
  const filled = dark ? "#f43f6e" : "#0f2444";
  const track = dark ? "#223452" : "#e2e8f0";
  slider.style.background = `linear-gradient(90deg, ${filled} 0%, ${filled} ${pct}%, ${track} ${pct}%, ${track} 100%)`;
}

const qAmtSlider = document.getElementById("quick-slider-amt");
const qV14Slider = document.getElementById("quick-slider-v14");

function syncQuickSliders() {
  if (!qAmtSlider || !qV14Slider) return;
  document.getElementById("quick-pill-amt").textContent = `$${Number(qAmtSlider.value).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  document.getElementById("quick-pill-v14").textContent = Number(qV14Slider.value).toFixed(2);
  paintSliderTrack(qAmtSlider);
  paintSliderTrack(qV14Slider);
}

if (qAmtSlider && qV14Slider) {
  qAmtSlider.addEventListener("input", () => {
    quickBasePayload.Amount = Number(qAmtSlider.value);
    syncQuickSliders();
  });
  qV14Slider.addEventListener("input", () => {
    quickBasePayload.V14 = Number(qV14Slider.value);
    syncQuickSliders();
  });
  syncQuickSliders();
}

document.querySelectorAll("[data-quicktab]").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll("[data-quicktab]").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const isSingle = tab.dataset.quicktab === "single";
    document.getElementById("quick-panel-single").style.display = isSingle ? "block" : "none";
    document.getElementById("quick-panel-batch").style.display = isSingle ? "none" : "block";
  });
});

document.querySelectorAll("[data-quick-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.quickPreset];
    quickBasePayload = { ...p.data };
    if (qAmtSlider) qAmtSlider.value = String(Math.min(3000, p.data.Amount));
    if (qV14Slider) qV14Slider.value = String(Math.max(-15, Math.min(5, p.data.V14)));
    syncQuickSliders();
    toast(`Loaded ${p.label}`, "info");
  });
});

const quickCheckBtn = document.getElementById("quick-check-btn");
if (quickCheckBtn) {
  quickCheckBtn.addEventListener("click", async () => {
    const overlay = document.getElementById("quick-scan-overlay");
    setBtnLoading(quickCheckBtn, true, "Checking…");
    setTopLoader(true);
    if (overlay) overlay.classList.add("active");
    try {
      const [body] = await Promise.all([
        scoreSingleSmart(quickBasePayload),
        sleep(360),
      ]);
      document.getElementById("q-stat-score").textContent = body.score.toFixed(2);
      document.getElementById("q-stat-thr").textContent = body.threshold.toFixed(2);
      const decEl = document.getElementById("q-stat-dec");
      decEl.textContent = body.decision.toUpperCase();
      decEl.style.color = body.decision === "review" ? "var(--crimson)" : "var(--ok)";
      document.getElementById("q-stat-lat").textContent = body.precomputed ? "Precomputed (static)" : `${body.latency_ms.toFixed(2)} ms`;
      toast(`${body.precomputed ? "Precomputed" : "Result"}: ${body.decision.toUpperCase()} (score ${body.score.toFixed(2)})`, body.decision === "review" ? "warn" : "ok");
    } catch (err) {
      toast(`Check failed: ${err.message}`, "error");
    } finally {
      if (overlay) overlay.classList.remove("active");
      setTopLoader(false);
      setBtnLoading(quickCheckBtn, false);
    }
  });
}

/* ==================== CHART GRID TOGGLE ==================== */
function applyGridSetting(show) {
  state.showGrid = !!show;
  localStorage.setItem("sentinelfraud_grid_v1", state.showGrid ? "on" : "off");
  const btn = document.getElementById("grid-toggle-btn");
  const lbl = document.getElementById("grid-toggle-label");
  if (btn) {
    btn.classList.toggle("active", state.showGrid);
    btn.setAttribute("aria-pressed", String(state.showGrid));
  }
  if (lbl) lbl.textContent = state.showGrid ? "Grid On" : "Grid Off";
  if (state.phase4) renderOverviewChart();
  if (state.phase4 && state.curves) renderAllAnalyticsCharts();
  if (state.batchResults.length) renderBatchHistogram(state.batchResults);
  if (state.healthPings.length) renderHealthSpark();
}
const gridBtn = document.getElementById("grid-toggle-btn");
if (gridBtn) {
  gridBtn.addEventListener("click", () => {
    applyGridSetting(!state.showGrid);
    toast(`Chart gridlines turned ${state.showGrid ? "ON" : "OFF"}`, "info");
  });
}

/* ==================== LIGHT / DARK MODE TOGGLE ==================== */
const MODE_KEY = "sentinelfraud_mode_v1";
function applyColorMode(mode) {
  const dark = mode === "dark";
  document.documentElement.setAttribute("data-mode", dark ? "dark" : "light");
  localStorage.setItem(MODE_KEY, dark ? "dark" : "light");
  const btn = document.getElementById("mode-toggle-btn");
  if (btn) {
    btn.innerHTML = dark ? "&#9728;" : "&#9790;";
    btn.title = dark ? "Switch to Light mode" : "Switch to Dark mode";
  }
  if (state.phase4) renderOverviewChart();
  if (state.phase4 && state.curves) renderAllAnalyticsCharts();
  if (state.batchResults.length) renderBatchHistogram(state.batchResults);
  if (state.healthPings.length) renderHealthSpark();
  if (typeof syncQuickSliders === "function") syncQuickSliders();
}
const modeBtn = document.getElementById("mode-toggle-btn");
if (modeBtn) {
  modeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-mode") === "dark" ? "light" : "dark";
    applyColorMode(next);
    toast(`Switched to ${next === "dark" ? "Dark" : "Light"} mode`, "info");
  });
}

/* ==================== CHART.JS ENGINE (OFFLINE, THEME-AWARE) ==================== */
const _charts = {};

function destroyChart(id) {
  if (_charts[id]) {
    _charts[id].destroy();
    delete _charts[id];
  }
}

function getChartTheme() {
  const cs = getComputedStyle(document.documentElement);
  const dark = document.documentElement.getAttribute("data-mode") === "dark";
  return {
    dark,
    grid: cs.getPropertyValue("--chart-grid").trim() || (dark ? "#1f304d" : "#e8ecf1"),
    text: cs.getPropertyValue("--text-secondary").trim() || (dark ? "#cbd5e1" : "#475569"),
    muted: cs.getPropertyValue("--text-muted").trim() || (dark ? "#8fa3bf" : "#64748b"),
    line: cs.getPropertyValue("--text").trim() || (dark ? "#f1f5f9" : "#0f2444"),
    prim: cs.getPropertyValue("--chart-primary").trim() || (dark ? "#f43f6e" : "#c81e4a"),
    primFill: dark ? "rgba(244, 63, 110, 0.18)" : "rgba(200, 30, 74, 0.14)",
    sec: cs.getPropertyValue("--chart-secondary").trim() || (dark ? "#94a3b8" : "#0f2444"),
    secFill: dark ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 36, 68, 0.08)",
    ok: cs.getPropertyValue("--ok").trim() || "#10b981",
    warn: cs.getPropertyValue("--warn").trim() || "#f59e0b",
    tooltipBg: dark ? "#0f1c31" : "#0f2444",
    surface: cs.getPropertyValue("--surface").trim() || (dark ? "#111d32" : "#ffffff"),
  };
}

function baseChartOpts(c, extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 480, easing: "easeOutQuart" },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        position: "top",
        align: "start",
        labels: {
          color: c.text,
          usePointStyle: true,
          pointStyle: "circle",
          boxWidth: 8,
          boxHeight: 8,
          padding: 16,
          font: { family: "-apple-system, BlinkMacSystemFont, Inter, sans-serif", size: 12, weight: "600" },
        },
      },
      tooltip: {
        backgroundColor: c.tooltipBg,
        titleColor: "#ffffff",
        bodyColor: "#e2e8f0",
        padding: 11,
        cornerRadius: 8,
        displayColors: true,
        boxPadding: 5,
        titleFont: { size: 12, weight: "700" },
        bodyFont: { size: 12 },
      },
    },
    scales: {
      x: {
        grid: { display: state.showGrid, color: c.grid, drawBorder: false },
        border: { display: false },
        ticks: { color: c.muted, font: { size: 11, weight: "500" } },
      },
      y: {
        grid: { display: state.showGrid, color: c.grid, drawBorder: false },
        border: { display: false },
        ticks: { color: c.muted, font: { size: 11, weight: "500" } },
      },
    },
    ...extra,
  };
}

function makeGrad(ctx, colorTop, colorBot = "rgba(255,255,255,0)") {
  const g = ctx.createLinearGradient(0, 0, 0, 250);
  g.addColorStop(0, colorTop);
  g.addColorStop(1, colorBot);
  return g;
}

function renderOverviewChart() {
  const canvas = document.getElementById("cv-ov-chart");
  const sub = document.getElementById("ov-chart-sub");
  if (!canvas || !state.phase4 || typeof Chart === "undefined") return;
  destroyChart("ov");
  const c = getChartTheme();
  const ctx = canvas.getContext("2d");

  if (state.ovTab === "v1") {
    sub.textContent = "v1 frozen test set: LOF vs Isolation Forest (Option A) with hover tooltips";
    const lof = state.phase4.models.LOF.thresholds.A_best_f1;
    const ifo = state.phase4.models.IsolationForest.thresholds.A_best_f1;
    const opts = baseChartOpts(c);
    opts.scales.y.max = 0.75;
    opts.scales.y.beginAtZero = true;
    opts.scales.x.grid = { display: false };
    opts.plugins.tooltip.callbacks = {
      label: (item) => {
        const idx = item.dataIndex;
        const ciMap = item.datasetIndex === 0
          ? [lof.test_ci_95.pr_auc, lof.test_ci_95.precision, lof.test_ci_95.recall, null]
          : [ifo.test_ci_95.pr_auc, ifo.test_ci_95.precision, ifo.test_ci_95.recall, null];
        const ci = ciMap[idx];
        return ci
          ? ` ${item.dataset.label}: ${item.parsed.y.toFixed(4)} (95% CI ${ci[0].toFixed(3)}–${ci[1].toFixed(3)})`
          : ` ${item.dataset.label}: ${item.parsed.y.toFixed(4)}`;
      },
    };
    _charts.ov = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["PR-AUC", "Precision", "Recall", "F1 Score"],
        datasets: [
          {
            label: "LOF (Final v1)",
            data: [lof.test.pr_auc, lof.test.precision, lof.test.recall, lof.test.f1],
            backgroundColor: c.prim,
            borderRadius: 8,
            borderSkipped: false,
            barPercentage: 0.76,
            categoryPercentage: 0.62,
          },
          {
            label: "Isolation Forest",
            data: [ifo.test.pr_auc, ifo.test.precision, ifo.test.recall, ifo.test.f1],
            backgroundColor: c.sec,
            borderRadius: 8,
            borderSkipped: false,
            barPercentage: 0.76,
            categoryPercentage: 0.62,
          },
        ],
      },
      options: opts,
    });
  } else {
    sub.textContent = "v2 expanding 3-fold dev set (mean PR-AUC; NOT comparable to v1 test)";
    const opts = baseChartOpts(c);
    opts.indexAxis = "y";
    opts.scales.x.min = 0;
    opts.scales.x.max = 0.9;
    opts.scales.y.grid = { display: false };
    opts.plugins.legend.display = false;
    opts.plugins.tooltip.callbacks = {
      label: (item) => {
        const m = V2_SUMMARY[item.dataIndex];
        return ` Mean PR-AUC: ${m.mean.toFixed(4)} (range ${m.lo.toFixed(3)}–${m.hi.toFixed(3)})`;
      },
    };
    _charts.ov = new Chart(ctx, {
      type: "bar",
      data: {
        labels: V2_SUMMARY.map((m) => m.name),
        datasets: [
          {
            label: "Mean PR-AUC",
            data: V2_SUMMARY.map((m) => m.mean),
            backgroundColor: [c.prim, c.sec, c.warn, "#64748b", "#94a3b8"],
            borderRadius: 7,
            borderSkipped: false,
            barPercentage: 0.65,
          },
        ],
      },
      options: opts,
    });
  }
}

function renderAllAnalyticsCharts() {
  if (!state.phase4 || !state.curves || typeof Chart === "undefined") return;
  renderImbalanceChart();
  renderPrCurvesChart();
  renderLofThrChart();
  renderConfusionMatrices();
  renderValVsTestChart();
  renderV2HorizontalChart();
}

function renderImbalanceChart() {
  const canvas = document.getElementById("cv-an-imbalance");
  if (!canvas || !state.curves) return;
  destroyChart("imb");
  const c = getChartTheme();
  const isLog = state.imbScale === "log";
  const norm = state.curves.raw_counts.normal;
  const fraud = state.curves.raw_counts.fraud;
  const tot = state.curves.raw_counts.total;
  const opts = baseChartOpts(c);
  opts.plugins.legend.display = false;
  opts.scales.x.grid = { display: false };
  opts.scales.y.type = isLog ? "logarithmic" : "linear";
  if (isLog) { opts.scales.y.min = 100; opts.scales.y.max = 1000000; }
  opts.scales.y.ticks.callback = (v) => (v >= 1000 ? `${v / 1000}k` : v);
  opts.plugins.tooltip.callbacks = {
    label: (item) => {
      const v = item.raw;
      return ` ${v.toLocaleString()} transactions (${((100 * v) / tot).toFixed(4)}%)`;
    },
  };
  _charts.imb = new Chart(canvas.getContext("2d"), {
    type: "bar",
    data: {
      labels: ["Normal (Class 0)", "Fraud (Class 1)"],
      datasets: [{
        data: [norm, fraud],
        backgroundColor: [c.sec, c.prim],
        borderRadius: 10,
        borderSkipped: false,
        barPercentage: 0.48,
      }],
    },
    options: opts,
  });
}

function renderPrCurvesChart() {
  const canvas = document.getElementById("cv-an-pr");
  if (!canvas || !state.curves || !state.phase4) return;
  destroyChart("pr");
  const c = getChartTheme();
  const ctx = canvas.getContext("2d");
  const opts = baseChartOpts(c);
  opts.interaction = { mode: "nearest", intersect: false };
  opts.scales.x.type = "linear";
  opts.scales.x.min = 0;
  opts.scales.x.max = 1;
  opts.scales.x.title = { display: true, text: "Recall", color: c.muted, font: { size: 11.5, weight: "600" } };
  opts.scales.y.min = 0;
  opts.scales.y.max = 1;
  opts.scales.y.title = { display: true, text: "Precision", color: c.muted, font: { size: 11.5, weight: "600" } };
  opts.plugins.tooltip.callbacks = {
    title: (items) => (items[0] ? `Recall: ${items[0].parsed.x.toFixed(3)}` : ""),
    label: (item) => ` ${item.dataset.label}: Precision ${item.parsed.y.toFixed(3)}`,
  };

  const lofA = state.phase4.models.LOF.thresholds.A_best_f1.val;
  const lofB = state.phase4.models.LOF.thresholds.B_100_per_day.val;
  const lofC = state.phase4.models.LOF.thresholds.C_recall_80pct.val;

  _charts.pr = new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        {
          label: "LOF (PR-AUC 0.4271)",
          data: state.curves.pr_curve_lof.map(([x, y]) => ({ x, y })),
          borderColor: c.prim,
          backgroundColor: makeGrad(ctx, c.primFill),
          borderWidth: 2.6,
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          pointHoverRadius: 5,
        },
        {
          label: "Isolation Forest (0.0380)",
          data: state.curves.pr_curve_if.map(([x, y]) => ({ x, y })),
          borderColor: c.sec,
          backgroundColor: makeGrad(ctx, c.secFill),
          borderWidth: 2,
          borderDash: [5, 4],
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          pointHoverRadius: 4,
        },
        {
          label: "Option A (Best F1)",
          data: [{ x: lofA.recall, y: lofA.precision }],
          borderColor: "#ffffff",
          backgroundColor: c.prim,
          borderWidth: 2,
          pointRadius: 7,
          pointHoverRadius: 9,
          showLine: false,
        },
        {
          label: "Option B (~100/day)",
          data: [{ x: lofB.recall, y: lofB.precision }],
          borderColor: "#ffffff",
          backgroundColor: c.ok,
          borderWidth: 2,
          pointRadius: 6,
          pointHoverRadius: 8,
          showLine: false,
        },
        {
          label: "Option C (≥80% Recall)",
          data: [{ x: lofC.recall, y: lofC.precision }],
          borderColor: "#ffffff",
          backgroundColor: c.warn,
          borderWidth: 2,
          pointRadius: 6,
          pointHoverRadius: 8,
          showLine: false,
        },
      ],
    },
    options: opts,
  });
}

function renderLofThrChart() {
  const canvas = document.getElementById("cv-an-thr");
  if (!canvas || !state.curves) return;
  destroyChart("thr");
  const c = getChartTheme();
  const ctx = canvas.getContext("2d");
  const pts = state.curves.lof_thr_curve;
  const opts = baseChartOpts(c);
  opts.scales.x.type = "linear";
  opts.scales.x.min = 1.2;
  opts.scales.x.max = 4.4;
  opts.scales.x.title = { display: true, text: "Anomaly Score Threshold (frozen Option A = 3.04)", color: c.muted, font: { size: 11.5, weight: "600" } };
  opts.scales.y.min = 0;
  opts.scales.y.max = 1;
  opts.plugins.tooltip.callbacks = {
    title: (items) => (items[0] ? `Threshold: ${items[0].parsed.x.toFixed(3)}` : ""),
    label: (item) => ` ${item.dataset.label}: ${item.parsed.y.toFixed(3)}`,
  };
  _charts.thr = new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        { label: "Precision", data: pts.map((r) => ({ x: r[0], y: r[1] })), borderColor: c.sec, borderWidth: 2.2, tension: 0.3, pointRadius: 0, pointHoverRadius: 4 },
        { label: "Recall", data: pts.map((r) => ({ x: r[0], y: r[2] })), borderColor: c.warn, borderWidth: 2.2, tension: 0.3, pointRadius: 0, pointHoverRadius: 4 },
        { label: "F1 Score", data: pts.map((r) => ({ x: r[0], y: r[3] })), borderColor: c.prim, backgroundColor: makeGrad(ctx, c.primFill), fill: true, borderWidth: 2.8, tension: 0.3, pointRadius: 0, pointHoverRadius: 5 },
      ],
    },
    options: opts,
  });
}

function renderConfusionMatrices() {
  const el = document.getElementById("an-cm-inner") || document.getElementById("an-chart-cm");
  if (!el || !state.phase4) return;
  const lof = state.phase4.models.LOF.thresholds.A_best_f1.test;
  const ifo = state.phase4.models.IsolationForest.thresholds.A_best_f1.test;
  const card = (name, d) => `
    <div class="cm-block">
      <h4>${name} (Option A)</h4>
      <div class="cm-grid">
        <div class="cm-cell tn"><div class="cm-tag">TN</div><div class="cm-num">${d.tn.toLocaleString()}</div><div class="cm-sub">Safe approved</div></div>
        <div class="cm-cell fp"><div class="cm-tag">FP</div><div class="cm-num">${d.fp.toLocaleString()}</div><div class="cm-sub">False alarms</div></div>
        <div class="cm-cell fn"><div class="cm-tag">FN</div><div class="cm-num">${d.fn.toLocaleString()}</div><div class="cm-sub">Missed fraud</div></div>
        <div class="cm-cell tp"><div class="cm-tag">TP</div><div class="cm-num">${d.tp.toLocaleString()}</div><div class="cm-sub">Fraud caught</div></div>
      </div>
    </div>`;
  el.innerHTML = `<div class="cm-pair">${card("LOF (Final)", lof)}${card("Isolation Forest", ifo)}</div>`;
}

function renderValVsTestChart() {
  const canvas = document.getElementById("cv-an-vt");
  if (!canvas || !state.phase4) return;
  destroyChart("vt");
  const c = getChartTheme();
  const d = state.phase4.models.LOF.thresholds.A_best_f1;
  const opts = baseChartOpts(c);
  opts.scales.y.min = 0;
  opts.scales.y.max = 0.72;
  opts.scales.x.grid = { display: false };
  _charts.vt = new Chart(canvas.getContext("2d"), {
    type: "bar",
    data: {
      labels: ["PR-AUC", "Precision", "Recall", "F1 Score"],
      datasets: [
        { label: "Validation (57 frauds)", data: [d.val.pr_auc, d.val.precision, d.val.recall, d.val.f1], backgroundColor: c.sec, borderRadius: 8, borderSkipped: false, barPercentage: 0.76, categoryPercentage: 0.62 },
        { label: "Test (74 frauds)", data: [d.test.pr_auc, d.test.precision, d.test.recall, d.test.f1], backgroundColor: c.prim, borderRadius: 8, borderSkipped: false, barPercentage: 0.76, categoryPercentage: 0.62 },
      ],
    },
    options: opts,
  });
}

function renderV2HorizontalChart() {
  const canvas = document.getElementById("cv-an-v2");
  if (!canvas) return;
  destroyChart("v2");
  const c = getChartTheme();
  const opts = baseChartOpts(c);
  opts.indexAxis = "y";
  opts.scales.x.min = 0;
  opts.scales.x.max = 0.9;
  opts.scales.y.grid = { display: false };
  opts.plugins.legend.display = false;
  opts.plugins.tooltip.callbacks = {
    label: (item) => {
      const m = V2_SUMMARY[item.dataIndex];
      return ` Mean PR-AUC: ${m.mean.toFixed(4)} (range ${m.lo.toFixed(3)}–${m.hi.toFixed(3)})`;
    },
  };
  _charts.v2 = new Chart(canvas.getContext("2d"), {
    type: "bar",
    data: {
      labels: V2_SUMMARY.map((m) => m.name),
      datasets: [{
        data: V2_SUMMARY.map((m) => m.mean),
        backgroundColor: [c.prim, c.sec, c.warn, "#64748b", "#94a3b8"],
        borderRadius: 7,
        borderSkipped: false,
        barPercentage: 0.66,
      }],
    },
    options: opts,
  });
}

function renderBatchHistogram(items) {
  const canvas = document.getElementById("cv-batch-hist");
  const empty = document.getElementById("batch-hist-empty");
  if (!canvas || typeof Chart === "undefined") return;
  if (!items.length) {
    if (empty) empty.style.display = "block";
    destroyChart("hist");
    return;
  }
  if (empty) empty.style.display = "none";
  destroyChart("hist");
  const c = getChartTheme();
  const thr = items[0].threshold;
  const maxS = Math.max(thr * 1.4, ...items.map((x) => x.score));
  const minS = Math.min(0, ...items.map((x) => x.score));
  const bins = 12, counts = Array(bins).fill(0), step = (maxS - minS) / bins || 1;
  items.forEach((x) => counts[Math.min(bins - 1, Math.max(0, Math.floor((x.score - minS) / step)))]++);
  const labels = counts.map((_, i) => `${(minS + i * step).toFixed(1)}`);
  const colors = counts.map((_, i) => (minS + (i + 0.5) * step >= thr ? c.prim : c.sec));
  const opts = baseChartOpts(c);
  opts.plugins.legend.display = false;
  opts.scales.x.grid = { display: false };
  opts.scales.y.ticks.precision = 0;
  _charts.hist = new Chart(canvas.getContext("2d"), {
    type: "bar",
    data: { labels, datasets: [{ label: "Transactions", data: counts, backgroundColor: colors, borderRadius: 6, borderSkipped: false }] },
    options: opts,
  });
}

function renderHealthSpark() {
  const canvas = document.getElementById("cv-sys-spark");
  if (!canvas || !state.healthPings.length || typeof Chart === "undefined") return;
  destroyChart("spark");
  const c = getChartTheme();
  const ctx = canvas.getContext("2d");
  const opts = baseChartOpts(c);
  opts.plugins.legend.display = false;
  opts.scales.x.grid = { display: false };
  opts.scales.y.beginAtZero = true;
  opts.scales.y.title = { display: true, text: "ms", color: c.muted, font: { size: 11 } };
  _charts.spark = new Chart(ctx, {
    type: "line",
    data: {
      labels: state.healthPings.map((_, i) => `#${i + 1}`),
      datasets: [{
        label: "Ping Latency (ms)",
        data: state.healthPings,
        borderColor: c.prim,
        backgroundColor: makeGrad(ctx, c.primFill),
        fill: true,
        borderWidth: 2.5,
        tension: 0.35,
        pointRadius: 3.5,
        pointBackgroundColor: c.surface,
        pointBorderColor: c.prim,
        pointBorderWidth: 2,
      }],
    },
    options: opts,
  });
}

/* ==================== INIT ==================== */
applyColorMode(localStorage.getItem(MODE_KEY) || "light");
applyGridSetting(state.showGrid);
buildScorerInputs();
loadIntoScorer(PRESETS.normal.data, PRESETS.normal.label);
renderGauge(null, 3.040342);
updateQueueBadge();
navigate();
loadProjectData();
pingHealth();
