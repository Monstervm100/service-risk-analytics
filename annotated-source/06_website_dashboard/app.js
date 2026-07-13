/*
 * Service Risk Analytics dashboard logic.
 * Fetches the risk API, renders KPIs / heatmap / queries, and draws the
 * service dependency graph with a small hand-written force simulation on a
 * canvas. One accent only (amber); risk is encoded as intensity within that
 * single hue. Respects prefers-reduced-motion.
 *
 * Note on innerHTML: every string rendered here comes from this project's own
 * synthetic API (service names are a closed [a-z]+-[a-z]+ vocabulary, ids, and
 * numbers). There is no user-supplied input anywhere, so there is no XSS vector
 * and no sanitizer is needed. If real, user-controlled data is ever fed in,
 * switch these to textContent or sanitize with DOMPurify first.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const STATE = {
  graph: { nodes: [], edges: [] },
  byId: new Map(),
  selected: null,
  blastSet: new Set(),
  hops: 3,
};

/* ---------- API ---------- */
async function api(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json();
}

/* ---------- risk color ramp (single hacker-green hue) ---------- */
const RAMP = [
  [0.0, [58, 72, 56]],   // dim olive-green (low risk)
  [0.5, [22, 130, 70]],  // mid green
  [0.8, [34, 226, 107]], // bright phosphor (accent)
  [1.0, [121, 255, 156]],// brightest highlight
];
function riskColor(r, alpha = 1) {
  r = Math.max(0, Math.min(1, r));
  let lo = RAMP[0], hi = RAMP[RAMP.length - 1];
  for (let i = 0; i < RAMP.length - 1; i++) {
    if (r >= RAMP[i][0] && r <= RAMP[i + 1][0]) { lo = RAMP[i]; hi = RAMP[i + 1]; break; }
  }
  const t = (r - lo[0]) / (hi[0] - lo[0] || 1);
  const c = lo[1].map((v, i) => Math.round(v + (hi[1][i] - v) * t));
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}

/* ---------- summary + KPIs ---------- */
async function loadSummary() {
  const s = await api("/api/summary");
  $("kpiServices").textContent = s.services;
  $("kpiTeams").textContent = s.teams;
  $("kpiReleases").textContent = s.releases;
  $("kpiIncidents").textContent = s.incidents;
  $("kpiHighRisk").textContent = s.high_risk_services;
  $("modelName").textContent = s.primary_model;
  $("modelAuc").textContent = s.model_auc != null ? `AUC ${s.model_auc}` : "AUC n/a";
}

/* ---------- heatmap ---------- */
async function loadHeatmap() {
  const services = await api("/api/services");
  const host = $("heatmap");
  host.innerHTML = "";
  $("heatmapCount").textContent = `${services.length} services, highest risk first`;
  services.forEach((svc) => {
    const tile = document.createElement("div");
    tile.className = "heat-tile";
    tile.style.background = riskColor(svc.risk, 0.14);
    tile.style.borderColor = riskColor(svc.risk, 0.5);
    tile.innerHTML = `
      <div class="heat-name" title="${svc.name}">${svc.name}</div>
      <div class="heat-score" style="color:${riskColor(Math.max(0.25, svc.risk))}">${svc.risk.toFixed(2)}</div>
      <div class="heat-meta">fan-in ${svc.fan_in} / blast ${svc.blast_radius}</div>`;
    tile.addEventListener("click", () => selectService(svc.service_id));
    host.appendChild(tile);
  });
}

/* ---------- queries ---------- */
async function loadQueries() {
  const { queries } = await api("/api/queries");
  const sel = $("querySelect");
  sel.innerHTML = '<option value="">Select a query...</option>';
  queries.forEach((q) => {
    const o = document.createElement("option");
    o.value = q;
    o.textContent = q.replace(/_/g, " ");
    sel.appendChild(o);
  });
  sel.addEventListener("change", () => sel.value && runQuery(sel.value));
}
async function runQuery(name) {
  const host = $("queryResult");
  host.innerHTML = '<p class="empty">Running...</p>';
  const res = await api(`/api/query/${name}`);
  if (!res.rows.length) { host.innerHTML = '<p class="empty">No rows returned.</p>'; return; }
  const cols = res.columns;
  const isNum = (v) => typeof v === "number";
  let html = "<table><thead><tr>";
  cols.forEach((c) => (html += `<th>${c.replace(/_/g, " ")}</th>`));
  html += "</tr></thead><tbody>";
  res.rows.forEach((row) => {
    html += "<tr>";
    cols.forEach((c) => {
      const v = row[c];
      html += `<td class="${isNum(v) ? "num" : ""}">${v === null || v === undefined ? "-" : v}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  host.innerHTML = html;
}

/* ---------- side panel ---------- */
function critClass(c) { return c === "critical" ? "crit-critical" : c === "high" ? "crit-high" : ""; }

async function selectService(id) {
  STATE.selected = id;
  const [svc, blast] = await Promise.all([
    api(`/api/services/${id}`),
    api(`/api/services/${id}/blast-radius?hops=${STATE.hops}`),
  ]);
  STATE.blastSet = new Set(blast.impacted.map((i) => i.service_id));
  renderSide(svc, blast);
}

function renderSide(svc, blast) {
  $("sideTitle").textContent = "Service inspector";
  const relRows = svc.releases
    .slice()
    .reverse()
    .map(
      (r) => `
      <div class="rel-row" data-rid="${r.release_id}">
        <span class="rel-id">${r.release_id}</span>
        <span class="rel-date">${r.release_date}</span>
        <span class="rel-risk" style="color:${riskColor(Math.max(0.25, r.release_risk))}">${r.release_risk.toFixed(2)}</span>
      </div>`
    )
    .join("");

  const chips = blast.impacted
    .slice(0, 24)
    .map((i) => `<span class="chip">${i.name} <span style="color:var(--text-3)">${i.hops}h</span></span>`)
    .join("");

  $("sideBody").innerHTML = `
    <div class="detail-head">
      <span class="detail-name">${svc.name}</span>
      <span class="crit-badge ${critClass(svc.criticality)}">${svc.criticality}</span>
    </div>
    <div class="muted">${svc.service_id} / ${svc.team_name || "no team"}</div>

    <div class="risk-meter">
      <div class="risk-score" style="color:${riskColor(Math.max(0.25, svc.risk))}">${svc.risk.toFixed(2)}</div>
      <div class="risk-track"><div class="risk-fill" style="width:${(svc.risk * 100).toFixed(0)}%;background:${riskColor(Math.max(0.25, svc.risk))}"></div></div>
      <div class="risk-line"><span>current risk</span><span>incident p ${svc.incident_probability.toFixed(2)}</span></div>
    </div>

    <div class="stat-grid">
      <div class="stat"><div class="stat-num">${svc.fan_in}</div><div class="stat-cap">fan-in</div></div>
      <div class="stat"><div class="stat-num">${svc.blast_radius}</div><div class="stat-cap">blast radius</div></div>
    </div>

    <div class="subhead">Releases (newest first) - click to explain</div>
    <div class="rel-list">${relRows}</div>
    <div id="relDetail"></div>

    <div class="subhead">Blast radius - ${blast.count} services within ${blast.hops} hops</div>
    <div class="impacted-list">${chips || '<span class="muted">No downstream dependents.</span>'}</div>
  `;

  document.querySelectorAll(".rel-row").forEach((el) => {
    el.addEventListener("click", () => {
      document.querySelectorAll(".rel-row").forEach((r) => r.classList.remove("active"));
      el.classList.add("active");
      explainRelease(el.dataset.rid);
    });
  });
}

async function explainRelease(rid) {
  const rr = await api(`/api/releases/${rid}/risk`);
  const max = Math.max(...rr.top_contributors.map((c) => Math.abs(c.contribution)), 0.0001);
  const rows = rr.top_contributors
    .map((c) => {
      const w = (Math.abs(c.contribution) / max) * 100;
      const grp = c.group === "graph" ? '<span class="grp">graph</span>' : "";
      return `
        <div class="contrib-row">
          <span class="contrib-name">${c.feature}${grp}</span>
          <span class="contrib-bar"><span style="width:${w}%;opacity:${c.contribution >= 0 ? 1 : 0.4}"></span></span>
          <span class="contrib-val">${c.value}</span>
        </div>`;
    })
    .join("");
  $("relDetail").innerHTML = `
    <div class="subhead">Why this release scores ${rr.release_risk.toFixed(2)}</div>
    <div class="muted" style="margin-bottom:8px">incident probability ${rr.incident_probability.toFixed(2)} / blast ${rr.blast_radius}</div>
    <div class="contrib">${rows}</div>`;
}

/* ---------- canvas force graph ---------- */
const canvas = $("graphCanvas");
const ctx = canvas.getContext("2d");
const view = { x: 0, y: 0, k: 1 };
let W = 0, H = 0, DPR = 1;
let alpha = 1;
let hover = null;
let drag = null; // {node} or {pan:true}
let lastPointer = { x: 0, y: 0 };
let movedDuringDrag = false;

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  DPR = window.devicePixelRatio || 1;
  W = rect.width; H = rect.height;
  canvas.width = W * DPR; canvas.height = H * DPR;
}

function initGraph(data) {
  STATE.graph = data;
  STATE.byId = new Map();
  const cx = W / 2, cy = H / 2;
  data.nodes.forEach((n, i) => {
    const ang = (i / data.nodes.length) * Math.PI * 2;
    n.x = cx + Math.cos(ang) * 180 + (Math.random() - 0.5) * 40;
    n.y = cy + Math.sin(ang) * 180 + (Math.random() - 0.5) * 40;
    n.vx = 0; n.vy = 0;
    n.r = 5 + Math.sqrt(n.blast_radius) * 2.2;
    STATE.byId.set(n.id, n);
  });
  alpha = 1;
  if (REDUCED) { for (let i = 0; i < 220; i++) tick(); alpha = 0; }
}

function tick() {
  const nodes = STATE.graph.nodes, edges = STATE.graph.edges;
  const cx = W / 2, cy = H / 2;
  const REP = 5200, SPRING = 0.012, LEN = 64, GRAV = 0.015, DAMP = 0.86;
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      const dx = a.x - b.x, dy = a.y - b.y;
      const d2 = dx * dx + dy * dy || 0.01;
      const f = REP / d2;
      const d = Math.sqrt(d2);
      const ux = dx / d, uy = dy / d;
      a.vx += ux * f * 0.0016; a.vy += uy * f * 0.0016;
      b.vx -= ux * f * 0.0016; b.vy -= uy * f * 0.0016;
    }
  }
  edges.forEach((e) => {
    const a = STATE.byId.get(e.source), b = STATE.byId.get(e.target);
    if (!a || !b) return;
    const dx = b.x - a.x, dy = b.y - a.y;
    const d = Math.sqrt(dx * dx + dy * dy) || 0.01;
    const f = (d - LEN) * SPRING;
    const ux = dx / d, uy = dy / d;
    a.vx += ux * f; a.vy += uy * f;
    b.vx -= ux * f; b.vy -= uy * f;
  });
  nodes.forEach((n) => {
    n.vx += (cx - n.x) * GRAV * 0.02;
    n.vy += (cy - n.y) * GRAV * 0.02;
    if (drag && drag.node === n) return;
    n.vx *= DAMP; n.vy *= DAMP;
    n.x += n.vx * alpha * 2.2; n.y += n.vy * alpha * 2.2;
  });
}

function screenToWorld(p) { return { x: (p.x - view.x) / view.k, y: (p.y - view.y) / view.k }; }

function draw() {
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.translate(view.x, view.y);
  ctx.scale(view.k, view.k);

  const sel = STATE.selected;
  const highlightOn = !!sel;
  // edges
  STATE.graph.edges.forEach((e) => {
    const a = STATE.byId.get(e.source), b = STATE.byId.get(e.target);
    if (!a || !b) return;
    const inBlast = highlightOn && (STATE.blastSet.has(e.source) || e.source === sel) &&
      (STATE.blastSet.has(e.target) || e.target === sel);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = inBlast ? "rgba(34,226,107,0.55)" : "rgba(150,150,160,0.10)";
    ctx.lineWidth = inBlast ? 1.6 : 0.7;
    ctx.stroke();
  });
  // nodes
  STATE.graph.nodes.forEach((n) => {
    const isSel = n.id === sel;
    const inBlast = highlightOn && STATE.blastSet.has(n.id);
    const dim = highlightOn && !isSel && !inBlast;
    const col = riskColor(n.risk, dim ? 0.28 : 1);
    if (n.risk > 0.6 && !dim) { ctx.shadowColor = riskColor(n.risk, 0.8); ctx.shadowBlur = 14; }
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r + (n === hover ? 2 : 0), 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.shadowBlur = 0;
    if (isSel) {
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r + 5, 0, Math.PI * 2);
      ctx.strokeStyle = "#79ff9c"; ctx.lineWidth = 2; ctx.stroke();
    }
    if (n === hover || isSel || (n.risk > 0.7 && !dim)) {
      ctx.fillStyle = dim ? "rgba(168,172,179,0.5)" : "#e9eaec";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(n.name, n.x + n.r + 4, n.y + 3);
    }
  });
  ctx.restore();
}

function nodeAt(sx, sy) {
  const w = screenToWorld({ x: sx, y: sy });
  let best = null, bestD = Infinity;
  STATE.graph.nodes.forEach((n) => {
    const dx = n.x - w.x, dy = n.y - w.y;
    const d = dx * dx + dy * dy;
    const rr = (n.r + 4) * (n.r + 4);
    if (d < rr && d < bestD) { best = n; bestD = d; }
  });
  return best;
}

function loop() {
  if (alpha > 0.02 && !REDUCED) { tick(); alpha *= 0.992; }
  draw();
  requestAnimationFrame(loop);
}

/* ---------- canvas interaction ---------- */
function pointer(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}
canvas.addEventListener("mousedown", (e) => {
  const p = pointer(e);
  lastPointer = p; movedDuringDrag = false;
  const n = nodeAt(p.x, p.y);
  drag = n ? { node: n } : { pan: true };
});
canvas.addEventListener("mousemove", (e) => {
  const p = pointer(e);
  if (drag) {
    movedDuringDrag = true;
    if (drag.node) {
      const w = screenToWorld(p);
      drag.node.x = w.x; drag.node.y = w.y; drag.node.vx = 0; drag.node.vy = 0;
      alpha = Math.max(alpha, 0.25);
    } else {
      view.x += p.x - lastPointer.x; view.y += p.y - lastPointer.y;
    }
    lastPointer = p;
    return;
  }
  const n = nodeAt(p.x, p.y);
  hover = n;
  const tt = $("tooltip");
  if (n) {
    canvas.style.cursor = "pointer";
    tt.hidden = false;
    tt.style.left = p.x + "px"; tt.style.top = p.y + "px";
    tt.innerHTML = `<div class="tt-name">${n.name}</div>
      <div class="tt-row">risk ${n.risk.toFixed(2)} / crit ${n.criticality}</div>
      <div class="tt-row">fan-in ${n.fan_in} / blast ${n.blast_radius}</div>`;
  } else {
    canvas.style.cursor = "grab";
    tt.hidden = true;
  }
});
window.addEventListener("mouseup", () => {
  if (drag && drag.node && !movedDuringDrag) selectService(drag.node.id);
  drag = null;
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const p = pointer(e);
  const w = screenToWorld(p);
  const factor = e.deltaY < 0 ? 1.1 : 0.9;
  view.k = Math.max(0.3, Math.min(3.5, view.k * factor));
  view.x = p.x - w.x * view.k; view.y = p.y - w.y * view.k;
}, { passive: false });

$("resetView").addEventListener("click", () => { view.x = 0; view.y = 0; view.k = 1; alpha = Math.max(alpha, 0.4); });
$("hopsRange").addEventListener("input", (e) => {
  STATE.hops = +e.target.value;
  $("hopsOut").textContent = STATE.hops;
  if (STATE.selected) selectService(STATE.selected);
});

/* ---------- boot ---------- */
async function loadAll() {
  resize();
  await loadSummary();
  const graph = await api("/api/graph");
  initGraph(graph);
  await Promise.all([loadHeatmap(), loadQueries()]);
}

async function boot() {
  $("errorBanner").hidden = true;
  $("loading").classList.remove("hidden");
  // The server builds its model on the first request, so a cold start can take
  // several seconds. Retry persistently with capped backoff; only show the
  // banner after a sustained failure window, and clear it once data lands.
  let lastErr = null;
  for (let attempt = 0; attempt < 12; attempt++) {
    try {
      await loadAll();
      $("loading").classList.add("hidden");
      $("errorBanner").hidden = true;
      return;
    } catch (err) {
      lastErr = err;
      if (attempt >= 3) {
        $("errorText").textContent =
          "Connecting to the local server... (" +
          (lastErr && lastErr.message) + ")";
        $("errorBanner").hidden = false;
      }
      const wait = Math.min(2500, 500 * (attempt + 1));
      await new Promise((r) => setTimeout(r, wait));
    }
  }
  $("loading").classList.add("hidden");
  $("errorText").textContent =
    "The local server is not responding yet. Click Retry, or start it with uvicorn. (" +
    (lastErr && lastErr.message) + ")";
  $("errorBanner").hidden = false;
}

window.addEventListener("resize", resize);
$("refreshBtn").addEventListener("click", boot);
$("retryBtn").addEventListener("click", boot);

boot();
requestAnimationFrame(loop);
