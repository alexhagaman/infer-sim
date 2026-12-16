export const MODELS = {
  "8b": { label: "8B", paramsB: 8, layers: 32, qHeads: 32, kvHeads: 8, headDim: 128, costPer1M: 0.15, quality: 76 },
  "32b": { label: "32B", paramsB: 32, layers: 64, qHeads: 40, kvHeads: 8, headDim: 128, costPer1M: 0.55, quality: 87 },
  "70b": { label: "70B", paramsB: 70, layers: 80, qHeads: 64, kvHeads: 8, headDim: 128, costPer1M: 1.20, quality: 93 },
};

export const GPUS = {
  l4: { label: "1× L4", vramGb: 24, bwGbps: 300 },
  a100: { label: "1× A100", vramGb: 80, bwGbps: 2039 },
  h100: { label: "1× H100", vramGb: 80, bwGbps: 3350 },
  "4xh100": { label: "4× H100", vramGb: 320, bwGbps: 13400 },
};

const WEIGHT_BYTES = { fp16: 2.0, int8: 1.0, int4: 0.5 };
const KV_BYTES = { fp16: 2.0, fp8: 1.0 };

export function computeVram(modelKey, precision, seqLen, batchSize, gpuKey, attn = "gqa", kvPrecision = "fp16") {
  const m = MODELS[modelKey];
  const gpu = GPUS[gpuKey];
  const wBytes = WEIGHT_BYTES[precision];
  const kvBytes = KV_BYTES[kvPrecision] ?? 2.0;
  const activeKvHeads = attn === "mha" ? m.qHeads : m.kvHeads;

  const weightsGb = (m.paramsB * 1e9 * wBytes) / (1024 ** 3);
  const kvBytesPerTok = 2 * m.layers * activeKvHeads * m.headDim * kvBytes;
  const kvGb = (kvBytesPerTok * seqLen * batchSize) / (1024 ** 3);
  const overheadGb = weightsGb * 0.08 + 0.6;
  const totalGb = weightsGb + kvGb + overheadGb;

  const mhaKvGb = ((2 * m.layers * m.qHeads * m.headDim * 2.0) * seqLen * batchSize) / (1024 ** 3);
  const kvSavingsPct = mhaKvGb > 0 ? Math.max(0, (1 - kvGb / mhaKvGb) * 100) : 0;

  const estTokPerSec = (gpu.bwGbps / Math.max(weightsGb + kvGb * 0.25, 1)) * Math.min(batchSize, 16) * 0.45;
  return {
    weightsGb,
    kvGb,
    overheadGb,
    totalGb,
    kvSavingsPct,
    activeKvHeads,
    gpuVramGb: gpu.vramGb,
    fits: totalGb <= gpu.vramGb,
    estTokPerSec,
  };
}

export function computeRoutingPoint(routePct8b) {
  const wSmall = routePct8b / 100;
  const wLarge = 1 - wSmall;
  const cost = wSmall * MODELS["8b"].costPer1M + wLarge * MODELS["70b"].costPer1M;
  const quality = wSmall * MODELS["8b"].quality + wLarge * MODELS["70b"].quality + 2.5 * Math.sin(Math.PI * wSmall);
  return { cost, quality: Math.min(quality, 95) };
}

export function computeMonthlyCost(reqPerDay, tokensPerReq, routedCostPer1M) {
  const monthlyTokensM = (Math.max(0, reqPerDay) * Math.max(0, tokensPerReq) * 30) / 1e6;
  const routedSpend = monthlyTokensM * routedCostPer1M;
  const baselineSpend = monthlyTokensM * MODELS["70b"].costPer1M;
  const savings = Math.max(0, baselineSpend - routedSpend);
  const savingsPct = baselineSpend > 0 ? (savings / baselineSpend) * 100 : 0;
  return { monthlyTokensM, routedSpend, baselineSpend, savings, savingsPct };
}
