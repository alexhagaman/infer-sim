import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

// Load browser ES module without adding package.json ("type": "module").
async function loadEsm(relativePath) {
  const source = await readFile(new URL(relativePath, import.meta.url), "utf8");
  return import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
}

const {
  MODELS,
  GPUS,
  computeVram,
  computeRoutingPoint,
  computeMonthlyCost,
} = await loadEsm("../src/serving.js");

test("computeVram calculates weight, KV-cache, overhead, and fit accurately", () => {
  const res = computeVram("70b", "int4", 8192, 8, "h100", "gqa", "fp16");
  const expectedWeights = (70e9 * 0.5) / 1024 ** 3;
  const expectedKv = (2 * 80 * 8 * 128 * 2.0 * 8192 * 8) / 1024 ** 3;
  const expectedOverhead = expectedWeights * 0.08 + 0.6;

  assert.ok(Math.abs(res.weightsGb - expectedWeights) < 1e-9);
  assert.ok(Math.abs(res.kvGb - expectedKv) < 1e-9);
  assert.ok(Math.abs(res.overheadGb - expectedOverhead) < 1e-9);
  assert.ok(Math.abs(res.totalGb - (expectedWeights + expectedKv + expectedOverhead)) < 1e-9);
  assert.equal(res.activeKvHeads, 8);
  assert.equal(res.gpuVramGb, GPUS.h100.vramGb);
  assert.equal(res.fits, res.totalGb <= GPUS.h100.vramGb);
  assert.ok(res.kvSavingsPct > 80);
  assert.ok(res.estTokPerSec > 0);
});

test("computeVram reflects weight precision, KV precision, and GQA vs MHA scaling", () => {
  const fp16 = computeVram("32b", "fp16", 4096, 4, "a100", "gqa", "fp16");
  const int8 = computeVram("32b", "int8", 4096, 4, "a100", "gqa", "fp16");
  const int4 = computeVram("32b", "int4", 4096, 4, "a100", "gqa", "fp16");
  assert.ok(Math.abs(fp16.weightsGb / int8.weightsGb - 2) < 1e-9);
  assert.ok(Math.abs(int8.weightsGb / int4.weightsGb - 2) < 1e-9);

  const kvFp8 = computeVram("32b", "int4", 4096, 4, "a100", "gqa", "fp8");
  assert.ok(Math.abs(int4.kvGb / kvFp8.kvGb - 2) < 1e-9);

  const mha = computeVram("70b", "fp16", 8192, 4, "l4", "mha", "fp16");
  assert.equal(mha.activeKvHeads, MODELS["70b"].qHeads);
  assert.equal(mha.kvSavingsPct, 0);
  assert.equal(mha.fits, false);

  const fit4x = computeVram("70b", "fp16", 8192, 4, "4xh100", "gqa", "fp8");
  assert.equal(fit4x.fits, true);
});

test("computeRoutingPoint interpolates endpoints and caps synergy bonus", () => {
  const all70b = computeRoutingPoint(0);
  assert.ok(Math.abs(all70b.cost - MODELS["70b"].costPer1M) < 1e-9);
  assert.ok(Math.abs(all70b.quality - MODELS["70b"].quality) < 1e-9);

  const all8b = computeRoutingPoint(100);
  assert.ok(Math.abs(all8b.cost - MODELS["8b"].costPer1M) < 1e-9);
  assert.ok(Math.abs(all8b.quality - MODELS["8b"].quality) < 1e-9);

  const mid = computeRoutingPoint(50);
  const expectedCost = 0.5 * MODELS["8b"].costPer1M + 0.5 * MODELS["70b"].costPer1M;
  const expectedQuality = 0.5 * MODELS["8b"].quality + 0.5 * MODELS["70b"].quality + 2.5;
  assert.ok(Math.abs(mid.cost - expectedCost) < 1e-9);
  assert.ok(Math.abs(mid.quality - Math.min(expectedQuality, 95)) < 1e-9);
});

test("computeMonthlyCost computes spend, savings, and zero/negative edge cases", () => {
  const res = computeMonthlyCost(50000, 1000, 0.30);
  assert.equal(res.monthlyTokensM, 1500);
  assert.ok(Math.abs(res.routedSpend - 450) < 1e-9);
  assert.ok(Math.abs(res.baselineSpend - 1800) < 1e-9);
  assert.ok(Math.abs(res.savings - 1350) < 1e-9);
  assert.ok(Math.abs(res.savingsPct - 75) < 1e-9);

  const zero = computeMonthlyCost(-100, 500, 0.5);
  assert.equal(zero.monthlyTokensM, 0);
  assert.equal(zero.savings, 0);
  assert.equal(zero.savingsPct, 0);

  const expensive = computeMonthlyCost(1000, 1000, 2.0);
  assert.equal(expensive.savings, 0);
  assert.equal(expensive.savingsPct, 0);
});
