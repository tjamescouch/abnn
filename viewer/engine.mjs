// Flat-buffer Spiking Neural Network & Three-Factor Dopamine Engine
// Single mathematical source: sel/spiking.sel -> viewer/spiking.sel.mjs (CPU) & viewer/spiking.wgsl.mjs (WebGPU).
//
// Packed 16-byte synapse layout matching abnn/src/core/kernels/brain.metal:
//   struct SynapsePacked { uint32_t src; uint32_t dst; float w; float pad; };
//   (`pad` encodes static sign +1.0 excitatory / -1.0 inhibitory, while `w` stays strictly in [wMin, wMax]).
//
// Populations:
//   0: INPUT   [0, nInput)
//   1: OUTPUT  [nInput, nInput + nOutput)
//   2: HID_EXC [nInput + nOutput, nInput + nOutput + nHidExc)
//   3: HID_INH [nInput + nOutput + nHidExc, nNeuron)
//
// Synapse Projection Groups:
//   0: IN_OUT  (dense / structured direct afferent -> output motor/class readout)
//   1: IN_HID  (topographic afferent -> cortical excitatory sheet)
//   2: HID_EXC (2D inverse-square 1/(d^2 + 1) spatial cortical recurrent excitatory projections)
//   3: HID_INH (local inhibitory Basket/PV interneuron stabilization projections)
//   4: HID_OUT (cortical excitatory -> output readout projections)

import {
  lif_step,
  izh_step,
  homeo_step,
  etrace_update,
  reward_stats_step,
  three_factor_step,
} from './spiking.sel.mjs';
import { SPIKING_SEL_WGSL } from './spiking.wgsl.mjs';

export const RENORM_THRESHOLD = 4_000_000;
export const CURRENT_SCALE = 1024.0; // Fixed-point atomic i32 current accumulator scale (1 mV/nA = 1024 units)

export const DEFAULT_CONFIG = {
  nInput: 256,
  nOutput: 64,
  nHidden: 4096, // 64x64 2D cortical sheet!
  nSynapses: 1_000_000,
  cpuFallbackSynapses: 65_536,
  membraneMode: 'lif', // 'lif' | 'izh'
  dtMs: 1.0,
  vRest: -65.0,
  vReset: -65.0,
  vThBase: -52.0,
  rM: 10.0,
  tauM: 16.0,
  tauRef: 2.0,
  // Izhikevich regular-spiking (RS) / fast-spiking (FS) parameters
  izhA: 0.02,
  izhB: 0.2,
  izhC: -65.0,
  izhD: 8.0,
  izhPeak: 30.0,
  // Homeostasis
  targetHz: 12.0,
  tauRateMs: 120.0,
  etaTh: 0.0025,
  thJump: 0.45,
  vThMin: -58.0,
  vThMax: -42.0,
  etaHome: 1.0e-4,
  // STDP & eligibility trace
  aLTP: 0.06,
  aLTD: 0.032,
  tauPre: 20.0,
  tauVis: 20.0,
  kTauE: 0.04, // ~25 ms discrete trace decay constant (or configurable)
  traceMax: 2.5,
  wMin: 0.001,
  wMax: 1.0,
  // Three-factor dopamine & exploration
  etaRewardOut: 0.12,
  etaRewardHid: 0.008,
  etaL2: 2.0e-4,
  alphaRBar: 0.01,
  alphaRVar: 0.01,
  teacherRate: 0.55,
  teacherRateFloor: 0.05,
  exploreScale: 0.45,
  maxSpikesPerPass: 2048,
  outCap: 512,
};

export function xorshift32(seed) {
  let s = (seed >>> 0) || 1;
  return function nextU32() {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return s >>> 0;
  };
}

/**
 * Build flat 16-byte packed synaptic graph (`ArrayBuffer` of length `nSyn * 16`)
 * with dense `input -> output` projections plus `1/(d^2 + 1)` 2D cortical sheet spatial connectivity.
 */
export function buildCorticalGraph(cfg, seed = 1337) {
  const { nInput, nOutput, nHidden, nSynapses } = cfg;
  const nHidExc = Math.floor(nHidden * 0.8);
  const nHidInh = nHidden - nHidExc;
  const nNeuron = nInput + nOutput + nHidden;

  const synBuffer = new ArrayBuffer(nSynapses * 16);
  const synU32 = new Uint32Array(synBuffer);
  const synF32 = new Float32Array(synBuffer);

  const nextU32 = xorshift32(seed);
  const uni = () => nextU32() / 4294967296.0;

  let idx = 0;
  const writeSyn = (src, dst, w, sign) => {
    const base = idx * 4;
    synU32[base] = src >>> 0;
    synU32[base + 1] = dst >>> 0;
    synF32[base + 2] = w;
    synF32[base + 3] = sign;
    idx++;
  };

  // Group 0: Dense Input -> Output readout projections (nInput * nOutput, e.g. 256 * 64 = 16,384)
  const g0Start = idx;
  for (let i = 0; i < nInput && idx < nSynapses; i++) {
    for (let o = 0; o < nOutput && idx < nSynapses; o++) {
      writeSyn(i, nInput + o, 0.18 + 0.16 * uni(), 1.0);
    }
  }
  const g0End = idx;

  // 2D cortical coordinates on [0, 1] x [0, 1]
  const sideHid = Math.max(1, Math.ceil(Math.sqrt(nHidden)));
  const hidX = new Float32Array(nHidden);
  const hidY = new Float32Array(nHidden);
  for (let h = 0; h < nHidden; h++) {
    hidX[h] = ((h % sideHid) + 0.5) / sideHid;
    hidY[h] = (Math.floor(h / sideHid) + 0.5) / sideHid;
  }

  const remaining = Math.max(0, nSynapses - idx);
  const nInHid = Math.min(remaining, Math.floor(remaining * 0.12));
  const nHidOut = Math.min(remaining - nInHid, Math.floor(remaining * 0.10));
  const nRecurrent = remaining - nInHid - nHidOut;
  const nHidExcSyn = Math.floor(nRecurrent * 0.80);
  const nHidInhSyn = nRecurrent - nHidExcSyn;

  const hidStart = nInput + nOutput;
  const inhStart = hidStart + nHidExc;

  // Group 1: Topographic Input -> Hidden Excitatory projections (1/(d^2 + 0.08) receptive fields)
  const g1Start = idx;
  const sideIn = Math.max(1, Math.ceil(Math.sqrt(nInput)));
  while (idx < g1Start + nInHid) {
    const pre = nextU32() % nInput;
    const postLocal = nextU32() % nHidExc;
    const ix = ((pre % sideIn) + 0.5) / sideIn;
    const iy = (Math.floor(pre / sideIn) + 0.5) / sideIn;
    const dx = ix - hidX[postLocal];
    const dy = iy - hidY[postLocal];
    const d2 = dx * dx + dy * dy;
    if (uni() < 0.12 / (d2 + 0.10)) {
      writeSyn(pre, hidStart + postLocal, 0.28 + 0.24 * uni(), 1.0);
    }
  }
  const g1End = idx;

  // Group 2: Hidden Excitatory -> Hidden (1/(d^2 + 1) spatial law matching brain-engine.cpp!)
  const g2Start = idx;
  while (idx < g2Start + nHidExcSyn) {
    const preLocal = nextU32() % nHidExc;
    const postLocal = nextU32() % nHidden;
    if (preLocal === postLocal) continue;
    const dx = (hidX[preLocal] - hidX[postLocal]) * 3.0;
    const dy = (hidY[preLocal] - hidY[postLocal]) * 3.0;
    const p = 1.0 / (dx * dx + dy * dy + 1.0);
    if (uni() < p) {
      writeSyn(hidStart + preLocal, hidStart + postLocal, 0.08 + 0.14 * uni(), 1.0);
    }
  }
  const g2End = idx;

  // Group 3: Hidden Inhibitory -> Hidden Local Surround Inhibition
  const g3Start = idx;
  while (idx < g3Start + nHidInhSyn) {
    const preLocal = nHidExc + (nextU32() % Math.max(1, nHidInh));
    const postLocal = nextU32() % nHidden;
    if (preLocal === postLocal) continue;
    const dx = (hidX[preLocal] - hidX[postLocal]) * 4.0;
    const dy = (hidY[preLocal] - hidY[postLocal]) * 4.0;
    const p = 1.0 / (dx * dx + dy * dy + 1.0);
    if (uni() < p) {
      writeSyn(hidStart + preLocal, hidStart + postLocal, 0.12 + 0.18 * uni(), -1.0);
    }
  }
  const g3End = idx;

  // Group 4: Hidden Excitatory -> Output Motor/Class Readout
  const g4Start = idx;
  while (idx < g4Start + nHidOut && idx < nSynapses) {
    const preLocal = nextU32() % nHidExc;
    const outIdx = nextU32() % nOutput;
    writeSyn(hidStart + preLocal, nInput + outIdx, 0.14 + 0.18 * uni(), 1.0);
  }
  const g4End = idx;

  const groups = [
    { id: 'in-out', label: 'IN → OUT', start: g0Start, end: g0End, sign: 1 },
    { id: 'in-hid', label: 'IN → EXC', start: g1Start, end: g1End, sign: 1 },
    { id: 'exc-hid', label: 'EXC → CORTEX', start: g2Start, end: g2End, sign: 1 },
    { id: 'inh-hid', label: 'INH → CORTEX', start: g3Start, end: g3End, sign: -1 },
    { id: 'hid-out', label: 'EXC → OUT', start: g4Start, end: g4End, sign: 1 },
  ];

  const populations = [
    { id: 'input', label: 'AFFERENT IN', start: 0, end: nInput, kind: 'input' },
    { id: 'output', label: 'READOUT OUT', start: nInput, end: nInput + nOutput, kind: 'output' },
    { id: 'hid-exc', label: 'CORTICAL EXC', start: hidStart, end: inhStart, kind: 'exc' },
    { id: 'hid-inh', label: 'INTERNEURON INH', start: inhStart, end: nNeuron, kind: 'inh' },
  ];

  return {
    nNeuron,
    nInput,
    nOutput,
    nHidden,
    nHidExc,
    nHidInh,
    nSynapses,
    sideHid,
    synBuffer,
    groups,
    populations,
  };
}

/**
 * Serialize / deserialize binary `model.bnn` checkpoint matching native macOS `Brain::save` / `Brain::load`
 * (uint32 N_SYN, uint32 N_NRN, followed by N_SYN * 16-byte SynapsePacked records).
 */
export function serializeModelBnn(nSyn, nNeuron, synBuffer) {
  const out = new ArrayBuffer(8 + nSyn * 16);
  const hdr = new DataView(out);
  hdr.setUint32(0, nSyn >>> 0, true);
  hdr.setUint32(4, nNeuron >>> 0, true);
  new Uint8Array(out, 8).set(new Uint8Array(synBuffer, 0, nSyn * 16));
  return out;
}

export function deserializeModelBnn(arrayBuffer) {
  if (arrayBuffer.byteLength < 8) throw new Error('Invalid model.bnn header');
  const hdr = new DataView(arrayBuffer);
  const nSyn = hdr.getUint32(0, true);
  const nNeuron = hdr.getUint32(4, true);
  if (arrayBuffer.byteLength < 8 + nSyn * 16) {
    throw new Error(`Truncated model.bnn: expected ${8 + nSyn * 16} bytes, got ${arrayBuffer.byteLength}`);
  }
  const synBuffer = arrayBuffer.slice(8, 8 + nSyn * 16);
  return { nSyn, nNeuron, synBuffer };
}

/**
 * Deterministic CPU flat-buffer reference & Web-Worker fallback engine.
 * Calls the exact `sel/spiking.sel`-compiled functions from `viewer/spiking.sel.mjs`.
 */
export class CpuSpikingEngine {
  constructor(cfg = {}, seed = 1337) {
    this.cfg = { ...DEFAULT_CONFIG, ...cfg };
    this.seed = seed;
    this.rng = xorshift32(seed ^ 0x5a5a5a5a);
    this.graph = buildCorticalGraph(this.cfg, seed);

    const { nNeuron, nOutput, nSynapses, synBuffer } = this.graph;
    this.synBuffer = synBuffer;
    this.synU32 = new Uint32Array(synBuffer);
    this.synF32 = new Float32Array(synBuffer);
    this.eTrace = new Float32Array(nSynapses);

    this.v = new Float32Array(nNeuron).fill(this.cfg.vRest);
    this.u = new Float32Array(nNeuron).fill(this.cfg.izhB * this.cfg.vRest);
    this.vTh = new Float32Array(nNeuron).fill(this.cfg.vThBase);
    this.refrac = new Float32Array(nNeuron);
    this.rateHz = new Float32Array(nNeuron);
    this.iAccum = new Int32Array(nNeuron);
    this.spikes = new Uint8Array(nNeuron);
    this.lastFired = new Uint32Array(nNeuron);
    this.lastVisited = new Uint32Array(nNeuron);

    this.gain = new Float32Array(nOutput).fill(1.0);
    this.bias = new Float32Array(nOutput).fill(0.0);

    this.clock = 1;
    this.rBar = 0.0;
    this.rVar = 0.05;
    this.dopamine = 0.0;
    this.lastDwRew = 0.0;
    this.lastDwTeach = 0.0;
    this.lastOutSpikes = 0;
    this.emaLoss = 0.25;
    this.bestEmaLoss = 0.25;
    this.inCooldown = false;
    this.cooldownCtr = 0;
    this.kGain = 1.0;
    this.passCount = 0;
  }

  injectDopamine(pulse) {
    this.dopamine = Math.max(-2.5, Math.min(2.5, this.dopamine + pulse));
  }

  renormalizeClockIfNeeded() {
    if (this.clock <= RENORM_THRESHOLD) return false;
    const base = this.clock;
    for (let i = 0; i < this.graph.nNeuron; i++) {
      this.lastFired[i] = this.lastFired[i] > base ? this.lastFired[i] - base : 0;
      this.lastVisited[i] = 0;
    }
    this.clock = 1;
    return true;
  }

  /**
   * Advance one simulation tick (`dtMs`):
   *   1. Inject afferent input spikes `[0, nInput)` and optional supervised/exploratory output currents
   *   2. Integrate all hidden & output membranes via `.sel` `lif_step` or `izh_step` + `homeo_step`, enforcing global spike budget + `OUT_CAP`
   *   3. Traverse flat `SynapsePacked` array: deliver synaptic currents to post-synaptic `iAccum`, decay & tag `eTrace`, and apply `.sel` `three_factor_step`
   */
  step(afferentSpikes, expectedOut = null, externalReward = 0.0) {
    this.renormalizeClockIfNeeded();
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nSynapses } = this.graph;
    const now = ++this.clock;
    this.passCount++;

    // Combine decaying phasic dopamine trace with task/user reward pulse
    this.dopamine = this.dopamine * 0.88 + externalReward;
    const effectiveReward = this.dopamine * this.kGain;

    // Update running reward mean & variance via sel/spiking.sel `reward_stats_step`
    const [rNorm, nextRBar, nextRVar] = reward_stats_step(
      effectiveReward, this.rBar, this.rVar, cfg.alphaRBar, cfg.alphaRVar
    );

    // 1. Afferent spike injection strictly within [0, nInput)
    this.spikes.fill(0);
    const inLen = afferentSpikes ? Math.min(nInput, afferentSpikes.length) : 0;
    for (let i = 0; i < inLen; i++) {
      if (afferentSpikes[i]) {
        this.spikes[i] = 1;
        this.lastFired[i] = now;
        this.lastVisited[i]++;
        const [rNext] = homeo_step(
          this.vTh[i], this.rateHz[i], 1.0, cfg.dtMs, cfg.tauRateMs,
          cfg.targetHz, 0.0, 0.0, cfg.vThMin, cfg.vThMax
        );
        this.rateHz[i] = rNext;
      } else {
        const [rNext] = homeo_step(
          this.vTh[i], this.rateHz[i], 0.0, cfg.dtMs, cfg.tauRateMs,
          cfg.targetHz, 0.0, 0.0, cfg.vThMin, cfg.vThMax
        );
        this.rateHz[i] = rNext;
      }
    }

    // 2. Integrate output + hidden neurons with OUT_CAP reservation
    let budgetRem = cfg.maxSpikesPerPass;
    let outSpikesCount = 0;
    const invScale = 1.0 / CURRENT_SCALE;
    const isIzh = cfg.membraneMode === 'izh';

    for (let n = nInput; n < nNeuron; n++) {
      const isOut = n < nInput + nOutput;
      let iSyn = this.iAccum[n] * invScale;
      this.iAccum[n] = 0;

      if (isOut) {
        const o = n - nInput;
        iSyn = iSyn * this.gain[o] + this.bias[o];
        // Teacher forcing + stochastic OU/Bernoulli exploration drive
        const uRand = (this.rng() / 4294967296.0) - 0.5;
        iSyn += uRand * cfg.exploreScale * 2.6;
        if (expectedOut && cfg.teacherRate > 0.001) {
          const pTeach = Math.min(1.0, (expectedOut[o] || 0) * cfg.teacherRate);
          if ((this.rng() / 4294967296.0) < pTeach * 0.35) {
            iSyn += 2.8;
          }
        }
      } else {
        // Mild background thalamic noise for cortical sheet excitability
        const uRand = (this.rng() / 4294967296.0) - 0.46;
        iSyn += uRand * cfg.exploreScale * 1.35;
      }

      let vNext, spike, refracNext, uNext = this.u[n];
      if (!isIzh) {
        [vNext, spike, refracNext] = lif_step(
          this.v[n], iSyn, this.refrac[n], this.vTh[n],
          cfg.dtMs, cfg.vRest, cfg.vReset, cfg.rM, cfg.tauM, cfg.tauRef
        );
      } else {
        const isInh = n >= nInput + nOutput + this.graph.nHidExc;
        const a = isInh ? 0.1 : cfg.izhA;
        const d = isInh ? 2.0 : cfg.izhD;
        [vNext, uNext, spike] = izh_step(
          this.v[n], this.u[n], iSyn * 7.5, cfg.izhPeak,
          cfg.dtMs, a, cfg.izhB, cfg.izhC, d
        );
        refracNext = 0;
      }

      // Enforce global spike budget & OUT_CAP reservation (hidden cannot starve last OUT_CAP spikes!)
      if (spike > 0.5) {
        if (budgetRem <= 0 || (!isOut && budgetRem <= cfg.outCap)) {
          spike = 0.0;
          vNext = isIzh ? Math.min(vNext, cfg.izhPeak - 1.0) : (this.vTh[n] - 0.25);
        } else {
          budgetRem--;
          if (isOut) outSpikesCount++;
        }
      }

      this.v[n] = vNext;
      this.u[n] = uNext;
      this.refrac[n] = refracNext;

      const [rNext, thNext] = homeo_step(
        this.vTh[n], this.rateHz[n], spike, cfg.dtMs,
        cfg.tauRateMs, cfg.targetHz, cfg.etaTh, cfg.thJump, cfg.vThMin, cfg.vThMax
      );
      this.rateHz[n] = rNext;
      this.vTh[n] = thNext;

      if (spike > 0.5) {
        this.spikes[n] = 1;
        this.lastFired[n] = now;
        this.lastVisited[n]++;
      }
    }

    // Runaway output burst guard-rail from owl/behaviors/reward-modulated-learning.md
    if (outSpikesCount > nOutput * 150) {
      cfg.exploreScale = Math.max(0.30, cfg.exploreScale * 0.85);
    }

    // 3. Synaptic traversal, current delivery for next tick, STDP eligibility tagging, and 3-factor weight update
    // Compute synaptic scaling so recurrent drive stays balanced regardless of graph density
    const fanInOut = Math.max(16, nSynapses / Math.max(1, nNeuron));
    const synGainHid = 28.0 / Math.sqrt(fanInOut);
    const synGainOut = 14.0 / Math.sqrt(Math.max(8, nInput * 0.35));

    let dwRewAcc = 0.0;
    let dwTeachAcc = 0.0;
    const doRewardMod = Math.abs(effectiveReward) > 1e-5;

    for (let s = 0; s < nSynapses; s++) {
      const base = s * 4;
      const src = this.synU32[base];
      const dst = this.synU32[base + 1];
      let w = this.synF32[base + 2];
      const sign = this.synF32[base + 3];

      const preSpiked = this.spikes[src] === 1;
      const postSpiked = this.spikes[dst] === 1;
      const isOutSyn = dst >= nInput && dst < nInput + nOutput ? 1.0 : 0.0;

      // Deliver spike current to destination accumulator for next tick
      if (preSpiked) {
        const gain = isOutSyn > 0.5 ? synGainOut : synGainHid;
        const cur = Math.round(w * sign * gain * CURRENT_SCALE);
        this.iAccum[dst] += cur;
      }

      // Compute signed delta_t = t_post - t_pre when either pre or post spiked this tick
      let deltaT = 0.0;
      let coSpike = 0.0;
      if (preSpiked || postSpiked) {
        const tsPre = this.lastFired[src];
        const tsPost = this.lastFired[dst];
        if (tsPre > 0 && tsPost > 0) {
          const rawDt = (tsPost | 0) - (tsPre | 0);
          if (Math.abs(rawDt) <= 100) {
            deltaT = rawDt * cfg.dtMs;
          }
        }
        if (preSpiked && postSpiked) coSpike = 0.15;
        else if (preSpiked && isOutSyn > 0.5) coSpike = 0.04;
      }

      // Eligibility trace decay & update via sel/spiking.sel `etrace_update`
      let trace = this.eTrace[s];
      if (deltaT !== 0.0 || coSpike !== 0.0) {
        [trace] = etrace_update(
          trace, cfg.kTauE, deltaT, w,
          cfg.aLTP, cfg.aLTD, cfg.tauPre, cfg.tauVis,
          cfg.wMin, cfg.wMax, coSpike, cfg.traceMax
        );
      } else {
        trace *= (1.0 - cfg.kTauE);
      }
      this.eTrace[s] = trace;

      // Plasticity update (excitatory projections plastic; inhibitory projections stabilized via homeostasis)
      if (sign > 0.0 && (doRewardMod || deltaT !== 0.0 || (this.passCount & 15) === (s & 15))) {
        const etaRew = isOutSyn > 0.5 ? cfg.etaRewardOut : cfg.etaRewardHid;
        const aLtpEff = cfg.teacherRate >= 0.4 ? cfg.aLTP : cfg.aLTP * 0.25;
        const aLtdEff = cfg.teacherRate >= 0.4 ? cfg.aLTD : cfg.aLTD * 0.20;
        const [wNext, dw] = three_factor_step(
          w, trace, deltaT,
          doRewardMod ? effectiveReward : this.rBar,
          this.rBar, this.rVar,
          this.rateHz[src], this.rateHz[dst], cfg.targetHz,
          aLtpEff, aLtdEff, cfg.tauPre, cfg.tauVis,
          doRewardMod ? etaRew : 0.0,
          cfg.etaHome, cfg.etaL2, isOutSyn,
          cfg.wMin, cfg.wMax
        );
        this.synF32[base + 2] = wNext;
        if (doRewardMod) dwRewAcc += Math.abs(dw);
        else dwTeachAcc += Math.abs(dw);
      }
    }

    this.rBar = nextRBar;
    this.rVar = nextRVar;
    this.lastDwRew = dwRewAcc;
    this.lastDwTeach = dwTeachAcc;
    this.lastOutSpikes = outSpikesCount;

    return {
      clock: this.clock,
      outSpikes: outSpikesCount,
      rNorm,
      dopamine: this.dopamine,
      dwRew: dwRewAcc,
      dwTeach: dwTeachAcc,
    };
  }
}

/**
 * WebGPU WGSL Compute Shader Engine scaling up to 1,000,000 packed 16-byte synapses at 60 FPS.
 * Embeds `SPIKING_SEL_WGSL` lowered directly from `sel/spiking.sel` via `sel2metal`!
 */
export function buildWgslShaderSource() {
  return /* wgsl */ `
struct SynapsePacked {
  src: u32,
  dst: u32,
  w: f32,
  sign: f32,
}

struct SimParams {
  nNeuron: u32,
  nInput: u32,
  nOutput: u32,
  nHidExc: u32,
  nSynapses: u32,
  clock: u32,
  membraneMode: u32,
  maxSpikes: u32,

  outCap: u32,
  passCount: u32,
  doRewardMod: u32,
  seed: u32,

  dtMs: f32,
  vRest: f32,
  vReset: f32,
  rM: f32,

  tauM: f32,
  tauRef: f32,
  izhA: f32,
  izhB: f32,

  izhC: f32,
  izhD: f32,
  izhPeak: f32,
  targetHz: f32,

  tauRateMs: f32,
  etaTh: f32,
  thJump: f32,
  vThMin: f32,

  vThMax: f32,
  etaHome: f32,
  aLTP: f32,
  aLTD: f32,

  tauPre: f32,
  tauVis: f32,
  kTauE: f32,
  traceMax: f32,

  wMin: f32,
  wMax: f32,
  etaRewardOut: f32,
  etaRewardHid: f32,

  etaL2: f32,
  reward: f32,
  rBar: f32,
  rVar: f32,

  teacherRate: f32,
  exploreScale: f32,
  synGainHid: f32,
  synGainOut: f32,
}

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<storage, read_write> syn: array<SynapsePacked>;
@group(0) @binding(2) var<storage, read_write> eTrace: array<f32>;
@group(0) @binding(3) var<storage, read_write> neuronState: array<vec4<f32>>; // (v, u, vTh, refrac)
@group(0) @binding(4) var<storage, read_write> rateHz: array<f32>;
@group(0) @binding(5) var<storage, read_write> iAccum: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> lastFired: array<u32>;
@group(0) @binding(7) var<storage, read_write> spikes: array<u32>;
@group(0) @binding(8) var<storage, read> afferentAndExpected: array<f32>; // [0..nInput) afferent spikes, [nInput..nInput+nOutput) expected, [nInput+nOutput..+2*nOutput) gain/bias
@group(0) @binding(9) var<storage, read_write> counters: array<atomic<u32>>; // [0]=budgetRem, [1]=outSpikes, [2]=dwRewScaled, [3]=dwTeachScaled

fn hash_u32(x: u32) -> u32 {
  var h = x;
  h ^= h >> 16u;
  h *= 0x85ebca6bu;
  h ^= h >> 13u;
  h *= 0xc2b2ae35u;
  return h ^ (h >> 16u);
}

fn rand01(a: u32, b: u32) -> f32 {
  return f32(hash_u32(a ^ (b * 0x9e3779b9u)) & 0x00ffffffu) * (1.0 / 16777216.0);
}

${SPIKING_SEL_WGSL}

@compute @workgroup_size(256)
fn integrate_neurons(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= P.nNeuron) { return; }

  // Afferent sensory neurons [0, nInput)
  if (n < P.nInput) {
    let spk = select(0.0, 1.0, afferentAndExpected[n] > 0.5);
    spikes[n] = select(0u, 1u, spk > 0.5);
    if (spk > 0.5) {
      lastFired[n] = P.clock;
    }
    let h = homeo_step(neuronState[n].z, rateHz[n], spk, P.dtMs, P.tauRateMs, P.targetHz, 0.0, 0.0, P.vThMin, P.vThMax);
    rateHz[n] = h[0];
    atomicStore(&iAccum[n], 0);
    return;
  }

  let isOut = n < (P.nInput + P.nOutput);
  let rawCur = atomicExchange(&iAccum[n], 0);
  var iSyn = f32(rawCur) * (1.0 / 1024.0);

  if (isOut) {
    let o = n - P.nInput;
    let g = afferentAndExpected[P.nInput + P.nOutput + o];
    let b = afferentAndExpected[P.nInput + 2u * P.nOutput + o];
    iSyn = iSyn * g + b;
    let uRand = rand01(n + P.seed, P.clock) - 0.5;
    iSyn += uRand * P.exploreScale * 2.6;
    if (P.teacherRate > 0.001) {
      let expVal = afferentAndExpected[P.nInput + o];
      let pTeach = min(1.0, expVal * P.teacherRate);
      if (rand01(n ^ 0x55aa55aau, P.clock + P.seed) < pTeach * 0.35) {
        iSyn += 2.8;
      }
    }
  } else {
    let uRand = rand01(n + P.seed, P.clock) - 0.46;
    iSyn += uRand * P.exploreScale * 1.35;
  }

  var st = neuronState[n];
  var vNext = st.x;
  var uNext = st.y;
  var spike = 0.0;
  var refracNext = st.w;

  if (P.membraneMode == 0u) {
    let res = lif_step(st.x, iSyn, st.w, st.z, P.dtMs, P.vRest, P.vReset, P.rM, P.tauM, P.tauRef);
    vNext = res[0];
    spike = res[1];
    refracNext = res[2];
  } else {
    let isInh = n >= (P.nInput + P.nOutput + P.nHidExc);
    let a = select(P.izhA, 0.1, isInh);
    let d = select(P.izhD, 2.0, isInh);
    let res = izh_step(st.x, st.y, iSyn * 7.5, P.izhPeak, P.dtMs, a, P.izhB, P.izhC, d);
    vNext = res[0];
    uNext = res[1];
    spike = res[2];
    refracNext = 0.0;
  }

  // Enforce global spike budget & OUT_CAP reservation
  if (spike > 0.5) {
    let oldRem = atomicSub(&counters[0], 1u);
    if (oldRem == 0u || oldRem > P.maxSpikes || (!isOut && oldRem <= P.outCap)) {
      spike = 0.0;
      vNext = select(st.z - 0.25, min(vNext, P.izhPeak - 1.0), P.membraneMode == 1u);
    } else if (isOut) {
      atomicAdd(&counters[1], 1u);
    }
  }

  let hm = homeo_step(st.z, rateHz[n], spike, P.dtMs, P.tauRateMs, P.targetHz, P.etaTh, P.thJump, P.vThMin, P.vThMax);
  rateHz[n] = hm[0];
  neuronState[n] = vec4<f32>(vNext, uNext, hm[1], refracNext);

  if (spike > 0.5) {
    spikes[n] = 1u;
    lastFired[n] = P.clock;
  } else {
    spikes[n] = 0u;
  }
}

@compute @workgroup_size(256)
fn traverse_synapses(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  // Fold 2D dispatch for > 16M threads if ever needed
  let s = gid.x + gid.y * (65535u * 256u);
  if (s >= P.nSynapses) { return; }

  var rec = syn[s];
  let preSpiked = spikes[rec.src] == 1u;
  let postSpiked = spikes[rec.dst] == 1u;
  let isOutSyn = select(0.0, 1.0, rec.dst >= P.nInput && rec.dst < (P.nInput + P.nOutput));

  if (preSpiked) {
    let gain = select(P.synGainHid, P.synGainOut, isOutSyn > 0.5);
    let cur = i32(round(rec.w * rec.sign * gain * 1024.0));
    atomicAdd(&iAccum[rec.dst], cur);
  }

  var deltaT = 0.0;
  var coSpike = 0.0;
  if (preSpiked || postSpiked) {
    let tsPre = lastFired[rec.src];
    let tsPost = lastFired[rec.dst];
    if (tsPre > 0u && tsPost > 0u) {
      let rawDt = i32(tsPost) - i32(tsPre);
      if (abs(rawDt) <= 100) {
        deltaT = f32(rawDt) * P.dtMs;
      }
    }
    if (preSpiked && postSpiked) {
      coSpike = 0.15;
    } else if (preSpiked && isOutSyn > 0.5) {
      coSpike = 0.04;
    }
  }

  var trace = eTrace[s];
  if (deltaT != 0.0 || coSpike != 0.0) {
    let et = etrace_update(trace, P.kTauE, deltaT, rec.w, P.aLTP, P.aLTD, P.tauPre, P.tauVis, P.wMin, P.wMax, coSpike, P.traceMax);
    trace = et[0];
  } else {
    trace = trace * (1.0 - P.kTauE);
  }
  eTrace[s] = trace;

  let doRew = P.doRewardMod == 1u;
  if (rec.sign > 0.0 && (doRew || deltaT != 0.0 || ((P.passCount & 15u) == (s & 15u)))) {
    let etaRew = select(P.etaRewardHid, P.etaRewardOut, isOutSyn > 0.5);
    let aLtpEff = select(P.aLTP * 0.25, P.aLTP, P.teacherRate >= 0.4);
    let aLtdEff = select(P.aLTD * 0.20, P.aLTD, P.teacherRate >= 0.4);
    let rewVal = select(P.rBar, P.reward, doRew);
    let etaVal = select(0.0, etaRew, doRew);
    let tf = three_factor_step(
      rec.w, trace, deltaT, rewVal, P.rBar, P.rVar,
      rateHz[rec.src], rateHz[rec.dst], P.targetHz,
      aLtpEff, aLtdEff, P.tauPre, P.tauVis,
      etaVal, P.etaHome, P.etaL2, isOutSyn,
      P.wMin, P.wMax
    );
    rec.w = tf[0];
    syn[s] = rec;
    if (lid.x == 0u) {
      let scaled = u32(abs(tf[1]) * 1000000.0);
      if (doRew) {
        atomicAdd(&counters[2], scaled);
      } else {
        atomicAdd(&counters[3], scaled);
      }
    }
  }
}

@compute @workgroup_size(256)
fn renormalize_clock(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= P.nNeuron) { return; }
  let lf = lastFired[n];
  lastFired[n] = select(0u, lf - P.clock, lf > P.clock);
}
`;
}

export async function requestWebGpuDevice({ allowFallback = true } = {}) {
  if (!globalThis.navigator?.gpu) return null;
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (allowFallback ? await navigator.gpu.requestAdapter() : null);
  if (!adapter) return null;
  const info = adapter.info || {};
  const label = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'WebGPU Adapter';
  const isFallback = Boolean(
    adapter.isFallbackAdapter ||
    info.isFallbackAdapter ||
    /swiftshader|llvmpipe|lavapipe|software|basic render/i.test(label)
  );
  if (!allowFallback && isFallback) return null;
  const wantedStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024);
  const wantedBuf = Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024);
  const wantedBindings = Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10);
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: wantedStorage,
      maxBufferSize: wantedBuf,
      maxStorageBuffersPerShaderStage: wantedBindings,
    },
  });
  return { adapter, device, label, isFallback };
}

const PIPELINE_CACHE = new WeakMap();

export class WebGpuSpikingEngine {
  constructor(device, label, cfg = {}, seed = 1337) {
    this.device = device;
    this.adapterLabel = label;
    this.cfg = { ...DEFAULT_CONFIG, ...cfg };
    this.seed = seed;
    this.graph = buildCorticalGraph(this.cfg, seed);

    this.clock = 1;
    this.passCount = 0;
    this.rBar = 0.0;
    this.rVar = 0.05;
    this.dopamine = 0.0;
    this.kGain = 1.0;
    this.lastDwRew = 0.0;
    this.lastDwTeach = 0.0;
    this.lastOutSpikes = 0;

    // Host telemetry mirrors updated asynchronously from compact staging readback
    const { nNeuron, nOutput, nSynapses } = this.graph;
    this.v = new Float32Array(nNeuron).fill(this.cfg.vRest);
    this.vTh = new Float32Array(nNeuron).fill(this.cfg.vThBase);
    this.rateHz = new Float32Array(nNeuron);
    this.spikes = new Uint8Array(nNeuron);
    this.gain = new Float32Array(nOutput).fill(1.0);
    this.bias = new Float32Array(nOutput).fill(0.0);

    // Subsampled synapse inspector window (4096 representative synapses across all 5 projection groups)
    this.sampleCount = Math.min(4096, nSynapses);
    this.sampleIndices = new Uint32Array(this.sampleCount);
    for (let i = 0; i < this.sampleCount; i++) {
      this.sampleIndices[i] = Math.floor((i * nSynapses) / this.sampleCount);
    }
    this.sampledWeights = new Float32Array(this.sampleCount);
    this.sampledTraces = new Float32Array(this.sampleCount);
    const hostSynF32 = new Float32Array(this.graph.synBuffer);
    for (let i = 0; i < this.sampleCount; i++) {
      this.sampledWeights[i] = hostSynF32[this.sampleIndices[i] * 4 + 2];
    }

    this._uploadBuf = new Float32Array(this.cfg.nInput + 3 * this.cfg.nOutput);
    this._uniformBufData = new ArrayBuffer(192);
    this._uniformU32 = new Uint32Array(this._uniformBufData);
    this._uniformF32 = new Float32Array(this._uniformBufData);
    this._readbackInFlight = false;
    this._stepsSinceReadback = 0;
    this.onReadback = null;
  }

  isReadbackInFlight() {
    return this._readbackInFlight;
  }

  canPipelineStep() {
    return !this._readbackInFlight || this._stepsSinceReadback < 4;
  }

  async init() {
    const d = this.device;
    const U = GPUBufferUsage;
    const { nNeuron, nInput, nOutput, nSynapses, synBuffer } = this.graph;

    let cached = PIPELINE_CACHE.get(d);
    if (!cached) {
      const code = buildWgslShaderSource();
      d.pushErrorScope('validation');
      const module = d.createShaderModule({ code });
      // Explicit BindGroupLayout shared across all 3 pipelines avoids auto-layout dead-binding mismatches!
      const bgl = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const pl = d.createPipelineLayout({ bindGroupLayouts: [bgl] });
      const [pIntegrate, pTraverse, pRenorm] = await Promise.all([
        d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'integrate_neurons' } }),
        d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'traverse_synapses' } }),
        d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'renormalize_clock' } }),
      ]);
      const err = await d.popErrorScope();
      if (err) throw new Error(`WGSL validation failed: ${err.message}`);
      cached = { bgl, pIntegrate, pTraverse, pRenorm };
      PIPELINE_CACHE.set(d, cached);
    }

    this.pIntegrate = cached.pIntegrate;
    this.pTraverse = cached.pTraverse;
    this.pRenorm = cached.pRenorm;

    const mkBuf = (size, usage, initData = null) => {
      const aligned = Math.max(16, Math.ceil(size / 4) * 4);
      const b = d.createBuffer({ size: aligned, usage });
      if (initData) d.queue.writeBuffer(b, 0, initData);
      return b;
    };

    const initNeuronState = new Float32Array(nNeuron * 4);
    for (let i = 0; i < nNeuron; i++) {
      initNeuronState[i * 4] = this.cfg.vRest;
      initNeuronState[i * 4 + 1] = this.cfg.izhB * this.cfg.vRest;
      initNeuronState[i * 4 + 2] = this.cfg.vThBase;
      initNeuronState[i * 4 + 3] = 0.0;
    }

    this.bUniform = mkBuf(192, U.UNIFORM | U.COPY_DST);
    this.bSyn = mkBuf(nSynapses * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC, synBuffer);
    this.bETrace = mkBuf(nSynapses * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bNeuronState = mkBuf(nNeuron * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC, initNeuronState);
    this.bRateHz = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bIAccum = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST);
    this.bLastFired = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST);
    this.bSpikes = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bInput = mkBuf((nInput + 3 * nOutput) * 4, U.STORAGE | U.COPY_DST);
    this.bCounters = mkBuf(16, U.STORAGE | U.COPY_DST | U.COPY_SRC);

    // Compact staging buffer for non-blocking 60 FPS telemetry readback (~100 KB for 4,416 neurons)
    this.neuronReadBytes = nNeuron * (16 + 4 + 4) + 16; // neuronState + rateHz + spikes + counters
    this.bStageNeurons = mkBuf(this.neuronReadBytes, U.MAP_READ | U.COPY_DST);

    // Inspector staging buffer for 5 projection slices (each 256 synapses = 1280 synapses total)
    this.sliceLen = Math.min(256, Math.floor(nSynapses / 5) || nSynapses);
    this.bStageSynSlices = mkBuf(5 * this.sliceLen * 20, U.MAP_READ | U.COPY_DST);

    this.bindGroup = d.createBindGroup({
      layout: cached.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.bUniform } },
        { binding: 1, resource: { buffer: this.bSyn } },
        { binding: 2, resource: { buffer: this.bETrace } },
        { binding: 3, resource: { buffer: this.bNeuronState } },
        { binding: 4, resource: { buffer: this.bRateHz } },
        { binding: 5, resource: { buffer: this.bIAccum } },
        { binding: 6, resource: { buffer: this.bLastFired } },
        { binding: 7, resource: { buffer: this.bSpikes } },
        { binding: 8, resource: { buffer: this.bInput } },
        { binding: 9, resource: { buffer: this.bCounters } },
      ],
    });
    return this;
  }

  injectDopamine(pulse) {
    this.dopamine = Math.max(-2.5, Math.min(2.5, this.dopamine + pulse));
  }

  _writeUniforms(effectiveReward, doRewardMod) {
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nHidExc, nSynapses } = this.graph;
    const u = this._uniformU32;
    const f = this._uniformF32;

    const fanInOut = Math.max(16, nSynapses / Math.max(1, nNeuron));
    const synGainHid = 28.0 / Math.sqrt(fanInOut);
    const synGainOut = 14.0 / Math.sqrt(Math.max(8, nInput * 0.35));

    u[0] = nNeuron;
    u[1] = nInput;
    u[2] = nOutput;
    u[3] = nHidExc;
    u[4] = nSynapses;
    u[5] = this.clock;
    u[6] = cfg.membraneMode === 'izh' ? 1 : 0;
    u[7] = cfg.maxSpikesPerPass;

    u[8] = cfg.outCap;
    u[9] = this.passCount;
    u[10] = doRewardMod ? 1 : 0;
    u[11] = this.seed >>> 0;

    f[12] = cfg.dtMs;
    f[13] = cfg.vRest;
    f[14] = cfg.vReset;
    f[15] = cfg.rM;

    f[16] = cfg.tauM;
    f[17] = cfg.tauRef;
    f[18] = cfg.izhA;
    f[19] = cfg.izhB;

    f[20] = cfg.izhC;
    f[21] = cfg.izhD;
    f[22] = cfg.izhPeak;
    f[23] = cfg.targetHz;

    f[24] = cfg.tauRateMs;
    f[25] = cfg.etaTh;
    f[26] = cfg.thJump;
    f[27] = cfg.vThMin;

    f[28] = cfg.vThMax;
    f[29] = cfg.etaHome;
    f[30] = cfg.aLTP;
    f[31] = cfg.aLTD;

    f[32] = cfg.tauPre;
    f[33] = cfg.tauVis;
    f[34] = cfg.kTauE;
    f[35] = cfg.traceMax;

    f[36] = cfg.wMin;
    f[37] = cfg.wMax;
    f[38] = cfg.etaRewardOut;
    f[39] = cfg.etaRewardHid;

    f[40] = cfg.etaL2;
    f[41] = effectiveReward;
    f[42] = this.rBar;
    f[43] = this.rVar;

    f[44] = cfg.teacherRate;
    f[45] = cfg.exploreScale;
    f[46] = synGainHid;
    f[47] = synGainOut;

    this.device.queue.writeBuffer(this.bUniform, 0, this._uniformBufData);
  }

  /**
   * Dispatch one simulation step on WebGPU without blocking the UI thread.
   * When `syncReadback = true` (used in tests/warm-up), awaits exact GPU buffer readback immediately.
   */
  async step(afferentSpikes, expectedOut = null, externalReward = 0.0, syncReadback = false, wantReadback = true) {
    const d = this.device;
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nSynapses } = this.graph;

    if (this.clock > RENORM_THRESHOLD) {
      this._writeUniforms(0.0, false);
      const encR = d.createCommandEncoder();
      const passR = encR.beginComputePass();
      passR.setPipeline(this.pRenorm);
      passR.setBindGroup(0, this.bindGroup);
      passR.dispatchWorkgroups(Math.ceil(nNeuron / 256));
      passR.end();
      d.queue.submit([encR.finish()]);
      this.clock = 1;
    }

    this.clock++;
    this.passCount++;
    this.dopamine = this.dopamine * 0.88 + externalReward;
    const effectiveReward = this.dopamine * this.kGain;
    const doRewardMod = Math.abs(effectiveReward) > 1e-5;

    const [rNorm, nextRBar, nextRVar] = reward_stats_step(
      effectiveReward, this.rBar, this.rVar, cfg.alphaRBar, cfg.alphaRVar
    );

    // Upload afferent spikes + expected target + gain/bias
    this._uploadBuf.fill(0);
    if (afferentSpikes) {
      for (let i = 0; i < Math.min(nInput, afferentSpikes.length); i++) {
        this._uploadBuf[i] = afferentSpikes[i] ? 1.0 : 0.0;
      }
    }
    if (expectedOut) {
      for (let o = 0; o < Math.min(nOutput, expectedOut.length); o++) {
        this._uploadBuf[nInput + o] = expectedOut[o];
      }
    }
    this._uploadBuf.set(this.gain, nInput + nOutput);
    this._uploadBuf.set(this.bias, nInput + 2 * nOutput);
    d.queue.writeBuffer(this.bInput, 0, this._uploadBuf);
    d.queue.writeBuffer(this.bCounters, 0, new Uint32Array([cfg.maxSpikesPerPass, 0, 0, 0]));
    this._writeUniforms(effectiveReward, doRewardMod);

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();

    pass.setPipeline(this.pIntegrate);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(nNeuron / 256));

    pass.setPipeline(this.pTraverse);
    pass.setBindGroup(0, this.bindGroup);
    const totalWg = Math.ceil(nSynapses / 256);
    if (totalWg <= 65535) {
      pass.dispatchWorkgroups(totalWg, 1);
    } else {
      pass.dispatchWorkgroups(65535, Math.ceil(totalWg / 65535));
    }
    pass.end();

    this.rBar = nextRBar;
    this.rVar = nextRVar;

    if (syncReadback && this._pendingMapPromise) {
      await this._pendingMapPromise;
    }
    const wantRead = !this._readbackInFlight && (syncReadback || wantReadback);
    if (wantRead) {
      this._readbackInFlight = true;
      this._stepsSinceReadback = 0;
      const readClock = this.clock;
      let off = 0;
      enc.copyBufferToBuffer(this.bNeuronState, 0, this.bStageNeurons, off, nNeuron * 16);
      off += nNeuron * 16;
      enc.copyBufferToBuffer(this.bRateHz, 0, this.bStageNeurons, off, nNeuron * 4);
      off += nNeuron * 4;
      enc.copyBufferToBuffer(this.bSpikes, 0, this.bStageNeurons, off, nNeuron * 4);
      off += nNeuron * 4;
      enc.copyBufferToBuffer(this.bCounters, 0, this.bStageNeurons, off, 16);

      // Copy 5 representative slices across projection groups for live weight & eligibility matrix inspection
      for (let g = 0; g < 5; g++) {
        const grp = this.graph.groups[g];
        const count = Math.min(this.sliceLen, Math.max(0, grp.end - grp.start));
        if (count > 0) {
          enc.copyBufferToBuffer(
            this.bSyn, grp.start * 16,
            this.bStageSynSlices, g * this.sliceLen * 16,
            count * 16
          );
          enc.copyBufferToBuffer(
            this.bETrace, grp.start * 4,
            this.bStageSynSlices, 5 * this.sliceLen * 16 + g * this.sliceLen * 4,
            count * 4
          );
        }
      }
      d.queue.submit([enc.finish()]);

      const mapPromise = Promise.all([
        this.bStageNeurons.mapAsync(GPUMapMode.READ),
        this.bStageSynSlices.mapAsync(GPUMapMode.READ),
      ]).then(() => {
        if (this._destroyed) return;
        const nrnRaw = this.bStageNeurons.getMappedRange();
        const stF32 = new Float32Array(nrnRaw, 0, nNeuron * 4);
        for (let i = 0; i < nNeuron; i++) {
          this.v[i] = stF32[i * 4];
          this.vTh[i] = stF32[i * 4 + 2];
        }
        this.rateHz.set(new Float32Array(nrnRaw, nNeuron * 20 - nNeuron * 4, nNeuron));
        const spkU32 = new Uint32Array(nrnRaw, nNeuron * 20, nNeuron);
        for (let i = 0; i < nNeuron; i++) this.spikes[i] = spkU32[i] ? 1 : 0;
        const ctrs = new Uint32Array(nrnRaw, nNeuron * 24, 4);
        this.lastOutSpikes = ctrs[1];
        this.lastDwRew = ctrs[2] * 1e-6 * 256;
        this.lastDwTeach = ctrs[3] * 1e-6 * 256;
        this.bStageNeurons.unmap();

        const synRaw = this.bStageSynSlices.getMappedRange();
        const synSliceF32 = new Float32Array(synRaw, 0, 5 * this.sliceLen * 4);
        const trSliceF32 = new Float32Array(synRaw, 5 * this.sliceLen * 16, 5 * this.sliceLen);
        this.inspectorSlices = {
          sliceLen: this.sliceLen,
          synF32: new Float32Array(synSliceF32),
          traces: new Float32Array(trSliceF32),
        };
        this.bStageSynSlices.unmap();
        this._readbackInFlight = false;
        this._pendingMapPromise = null;
        if (this.onReadback) {
          this.onReadback({
            clock: readClock,
            outSpikes: this.lastOutSpikes,
            dwRew: this.lastDwRew,
            dwTeach: this.lastDwTeach,
          });
        }
      }).catch((e) => {
        this._readbackInFlight = false;
        this._pendingMapPromise = null;
        if (!this._destroyed) throw e;
      });
      this._pendingMapPromise = mapPromise;

      if (syncReadback) await mapPromise;
    } else {
      if (this._readbackInFlight) this._stepsSinceReadback++;
      d.queue.submit([enc.finish()]);
    }

    return {
      clock: this.clock,
      outSpikes: this.lastOutSpikes,
      rNorm,
      dopamine: this.dopamine,
      dwRew: this.lastDwRew,
      dwTeach: this.lastDwTeach,
    };
  }

  /**
   * Read full packed synapse buffer from GPU (for `model.bnn` checkpoint export or parity verification).
   */
  async readFullSynapseBuffer() {
    const d = this.device;
    const bytes = this.graph.nSynapses * 16;
    const stage = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bSyn, 0, stage, 0, bytes);
    d.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const copy = stage.getMappedRange().slice(0);
    stage.unmap();
    stage.destroy();
    return copy;
  }

  destroy() {
    this._destroyed = true;
    this.onReadback = null;
    for (const b of [
      this.bUniform, this.bSyn, this.bETrace, this.bNeuronState, this.bRateHz,
      this.bIAccum, this.bLastFired, this.bSpikes, this.bInput, this.bCounters,
      this.bStageNeurons, this.bStageSynSlices,
    ]) {
      b?.destroy();
    }
  }
}
