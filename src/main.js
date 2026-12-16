import { MODELS, computeVram, computeRoutingPoint, computeMonthlyCost } from "./serving.js";

const els = {
  model: document.getElementById("model"),
  precision: document.getElementById("precision"),
  kvPrecision: document.getElementById("kv-precision"),
  attn: document.getElementById("attn"),
  gpu: document.getElementById("gpu"),
  seqLen: document.getElementById("seq-len"),
  seqVal: document.getElementById("seq-val"),
  batchSize: document.getElementById("batch-size"),
  batchVal: document.getElementById("batch-val"),
  routePct: document.getElementById("route-pct"),
  routeVal: document.getElementById("route-val"),
  reqDay: document.getElementById("req-day"),
  tokReq: document.getElementById("tok-req"),
  scorecard: document.getElementById("scorecard"),
  vramView: document.getElementById("vram-view"),
  paretoView: document.getElementById("pareto-view"),
  costView: document.getElementById("cost-view"),
};

const fmtUsd = (n) => n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

function renderVramSvg(v) {
  const w = 380, h = 190, pad = 28;
  const maxGb = Math.max(v.totalGb * 1.12, v.gpuVramGb * 1.1);
  const scaleX = (gb) => pad + (gb / maxGb) * (w - 2 * pad);
  const barY = 74, barH = 42;

  const wW = scaleX(v.weightsGb) - pad;
  const kvW = scaleX(v.kvGb) - pad;
  const ohW = scaleX(v.overheadGb) - pad;
  const capX = scaleX(v.gpuVramGb);

  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="VRAM breakdown">
      <rect x="${pad}" y="${barY}" width="${wW.toFixed(1)}" height="${barH}" fill="#6495ED" />
      <rect x="${(pad + wW).toFixed(1)}" y="${barY}" width="${kvW.toFixed(1)}" height="${barH}" fill="#00BCD4" />
      <rect x="${(pad + wW + kvW).toFixed(1)}" y="${barY}" width="${ohW.toFixed(1)}" height="${barH}" fill="#D8FF00" />
      <line x1="${capX.toFixed(1)}" y1="36" x2="${capX.toFixed(1)}" y2="148" stroke="#FF6633" stroke-width="2.2" stroke-dasharray="5 4" />
      <text x="${Math.min(capX - 24, w - 85).toFixed(1)}" y="28" fill="#FF6633" font-size="10">GPU ${v.gpuVramGb} GB</text>
      <text x="${pad}" y="168" fill="#C4C7C5" font-size="10">0 GB</text>
      <text x="${w - pad - 42}" y="168" fill="#C4C7C5" font-size="10">${maxGb.toFixed(0)} GB</text>
    </svg>
    <div class="legend">
      <span style="color:#6495ED">■ Weights (${v.weightsGb.toFixed(1)} GB)</span>
      <span style="color:#00BCD4">■ KV-Cache (${v.kvGb.toFixed(1)} GB · ${v.activeKvHeads}h)</span>
      <span style="color:#D8FF00">■ Overhead (${v.overheadGb.toFixed(1)} GB)</span>
    </div>
  `;
}

function renderParetoSvg(routerPt) {
  const w = 380, h = 190, pad = 30;
  const pts = [
    { label: "8B", cost: MODELS["8b"].costPer1M, quality: MODELS["8b"].quality, color: "#00BCD4" },
    { label: "32B", cost: MODELS["32b"].costPer1M, quality: MODELS["32b"].quality, color: "#6495ED" },
    { label: "70B", cost: MODELS["70b"].costPer1M, quality: MODELS["70b"].quality, color: "#FF6633" },
    { label: "Router", cost: routerPt.cost, quality: routerPt.quality, color: "#D8FF00" },
  ];

  const toX = (c) => pad + (c / 1.35) * (w - 2 * pad);
  const toY = (q) => h - pad - ((q - 70) / 30) * (h - 2 * pad);

  const dots = pts.map((p) => `
    <circle cx="${toX(p.cost).toFixed(1)}" cy="${toY(p.quality).toFixed(1)}" r="5.5" fill="${p.color}" />
    <text x="${(toX(p.cost) + 8).toFixed(1)}" y="${(toY(p.quality) + 3).toFixed(1)}" fill="#E3E3E3" font-size="10">${p.label}</text>
  `).join("");

  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="Cost vs quality Pareto">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#444746" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#444746" />
      ${dots}
      <text x="${pad}" y="18" fill="#C4C7C5" font-size="10">Quality</text>
      <text x="${w - pad - 68}" y="${h - 8}" fill="#C4C7C5" font-size="10">$/1M Tokens</text>
    </svg>
    <div class="legend">
      <span style="color:#D8FF00">● Router: $${routerPt.cost.toFixed(2)} / 1M · Quality ${routerPt.quality.toFixed(1)}</span>
    </div>
  `;
}

function render() {
  const seqLen = Number(els.seqLen.value);
  const batchSize = Number(els.batchSize.value);
  const routePct = Number(els.routePct.value);
  els.seqVal.textContent = String(seqLen);
  els.batchVal.textContent = String(batchSize);
  els.routeVal.textContent = `${routePct}%`;

  const v = computeVram(
    els.model.value,
    els.precision.value,
    seqLen,
    batchSize,
    els.gpu.value,
    els.attn.value,
    els.kvPrecision.value
  );
  const routerPt = computeRoutingPoint(routePct);
  const cost = computeMonthlyCost(Number(els.reqDay.value), Number(els.tokReq.value), routerPt.cost);

  els.scorecard.innerHTML = `
    <span>Total VRAM: <strong>${v.totalGb.toFixed(1)} GB</strong></span>
    <span>Status: <strong class="${v.fits ? "fit-ok" : "fit-oom"}">${v.fits ? "FITS GPU" : "OOM"}</strong></span>
    <span>KV Savings vs MHA FP16: <strong>${v.kvSavingsPct.toFixed(0)}%</strong></span>
    <span>Est. Throughput: <strong>${v.estTokPerSec.toFixed(0)} tok/s</strong></span>
    <span>Routed Cost: <strong>$${routerPt.cost.toFixed(2)} / 1M</strong></span>
  `;

  els.vramView.innerHTML = renderVramSvg(v);
  els.paretoView.innerHTML = renderParetoSvg(routerPt);
  els.costView.innerHTML = `
    <div class="cost-card"><span>Monthly Volume</span><strong>${cost.monthlyTokensM.toFixed(1)}M tok</strong></div>
    <div class="cost-card"><span>Unrouted 70B Baseline</span><strong>${fmtUsd(cost.baselineSpend)}/mo</strong></div>
    <div class="cost-card"><span>Routed Spend (${routePct}% 8B)</span><strong>${fmtUsd(cost.routedSpend)}/mo</strong></div>
    <div class="cost-card savings"><span>Estimated Savings</span><strong>${fmtUsd(cost.savings)}/mo (${cost.savingsPct.toFixed(0)}%)</strong></div>
  `;
}

[
  els.model, els.precision, els.kvPrecision, els.attn, els.gpu,
  els.seqLen, els.batchSize, els.routePct, els.reqDay, els.tokReq,
].forEach((el) => el.addEventListener("input", render));

render();
