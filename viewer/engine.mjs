// Flat-buffer Spiking Neural Network, Three-Factor Dopamine & Apical Broadcast e-prop Engine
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
//   0: IN_OUT  (dense / structured direct afferent -> output motor/class readout; omitted when allowDirectSkip=false)
//   1: IN_HID  (topographic or dense afferent -> cortical excitatory sheet)
//   2: HID_EXC (2D inverse-square 1/(d^2 + 1) spatial cortical recurrent excitatory projections)
//   3: HID_INH (local inhibitory Basket/PV interneuron stabilization projections)
//   4: HID_OUT (cortical excitatory -> output readout projections; also carries top-down apical broadcast credit)

import {
  lif_step,
  izh_step,
  homeo_step,
  etrace_update,
  reward_stats_step,
  three_factor_step,
  eprop_neuron_step,
  readout_credit_step,
  apical_synapse_step,
} from './spiking.sel.mjs';
import { SPIKING_SEL_WGSL } from './spiking.wgsl.mjs';

export const RENORM_THRESHOLD = 4_000_000;
export const CURRENT_SCALE = 1024.0; // Fixed-point atomic i32 current accumulator scale (1 mV/nA = 1024 units)
export const FB_SCALE = 1_048_576.0; // Fixed-point atomic i32 apical dendritic feedback scale (2^20 = ~1e-6 LSB)

export const DEFAULT_CONFIG = {
  nInput: 256,
  nOutput: 64,
  nHidden: 4096, // 64x64 2D cortical sheet!
  nSynapses: 1_000_000,
  cpuFallbackSynapses: 65_536,
  creditMode: 'apical-eprop', // 'apical-eprop' | 'scalar-stdp'
  allowDirectSkip: true,
  denseTwoLayer: false,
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
  // Three-factor dopamine, Broadcast e-prop & Blanket PV Inhibition
  etaRewardOut: 0.12,
  etaRewardHid: 0.08,
  etaTeachOut: 0.045,
  apicalHidGain: 6.8,
  psiMax: 1.0,
  dvSurrOut: 14.5,
  dvSurrHid: 5.5,
  alphaPre: 0.25,
  alphaFast: 0.22,
  wBalOut: 0.26,
  wBalHid: 0.38,
  iBaseOut: 1.75,
  iBaseHid: 1.24,
  targetProbScale: 0.30,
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
 * Compute matched synaptic current gains for both legacy `scalar-stdp` and balanced `apical-eprop`.
 */
export function computeSynapticGains(graph, cfg) {
  const { nNeuron, nInput, nOutput, nHidden, nHidExc, nSynapses, groups } = graph;
  if (cfg.creditMode === 'scalar-stdp') {
    const fanInOut = Math.max(16, nSynapses / Math.max(1, nNeuron));
    const synGainHid = 28.0 / Math.sqrt(fanInOut);
    const synGainOut = 14.0 / Math.sqrt(Math.max(8, nInput * 0.35));
    return { synGainOut, synGainInHid: synGainHid, synGainRecHid: synGainHid };
  }
  const nInOut = Math.max(0, groups[0].end - groups[0].start);
  const nInHid = Math.max(0, groups[1].end - groups[1].start);
  const nHidOut = Math.max(0, groups[4].end - groups[4].start);
  const nRec = Math.max(0, nSynapses - nInOut - nInHid - nHidOut);

  const outFanIn = Math.max(4.0, (nInOut + nHidOut) / Math.max(1, nOutput));
  const inHidFanIn = Math.max(2.0, nInHid / Math.max(1, nHidExc));
  const recFanIn = Math.max(8.0, nRec / Math.max(1, nHidden));

  return {
    synGainOut: 8.5 / Math.sqrt(outFanIn * 0.22),
    synGainInHid: 5.2 / Math.sqrt(inHidFanIn * 0.25),
    synGainRecHid: 14.0 / Math.sqrt(recFanIn),
  };
}

/**
 * Build flat 16-byte packed synaptic graph (`ArrayBuffer` of length `nSyn * 16`)
 * with dense `input -> output` projections (when `allowDirectSkip !== false`)
 * plus `1/(d^2 + 1)` 2D cortical sheet spatial connectivity.
 */
export function buildCorticalGraph(cfg, seed = 1337) {
  const { nInput, nOutput, nHidden, nSynapses } = cfg;
  const allowDirectSkip = cfg.allowDirectSkip !== false;
  const denseTwoLayer = Boolean(cfg.denseTwoLayer);
  const nHidExc = denseTwoLayer ? nHidden : Math.floor(nHidden * 0.8);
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

  // Group 0: Dense Input -> Output readout projections (omitted when allowDirectSkip === false)
  const g0Start = idx;
  if (allowDirectSkip) {
    for (let i = 0; i < nInput && idx < nSynapses; i++) {
      for (let o = 0; o < nOutput && idx < nSynapses; o++) {
        writeSyn(i, nInput + o, 0.18 + 0.16 * uni(), 1.0);
      }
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

  const hidStart = nInput + nOutput;
  const inhStart = hidStart + nHidExc;

  let g1Start = idx, g1End = idx;
  let g2Start = idx, g2End = idx;
  let g3Start = idx, g3End = idx;
  let g4Start = idx, g4End = idx;

  if (denseTwoLayer) {
    const wBalH = cfg.wBalHid ?? 0.35;
    const wBalO = cfg.wBalOut ?? 0.35;
    g1Start = idx;
    for (let i = 0; i < nInput && idx < nSynapses; i++) {
      for (let h = 0; h < nHidExc && idx < nSynapses; h++) {
        const w = Math.max(0.02, Math.min(0.98, wBalH + (uni() - 0.5) * 0.60));
        writeSyn(i, hidStart + h, w, 1.0);
      }
    }
    g1End = idx;
    g2Start = idx;
    g2End = idx;
    g3Start = idx;
    g3End = idx;
    g4Start = idx;
    for (let h = 0; h < nHidExc && idx < nSynapses; h++) {
      for (let o = 0; o < nOutput && idx < nSynapses; o++) {
        const w = Math.max(0.02, Math.min(0.98, wBalO + (uni() - 0.5) * 0.50));
        writeSyn(hidStart + h, nInput + o, w, 1.0);
      }
    }
    while (idx < nSynapses) {
      const preLocal = nextU32() % Math.max(1, nHidExc);
      const outIdx = nextU32() % Math.max(1, nOutput);
      const w = Math.max(0.02, Math.min(0.98, wBalO + (uni() - 0.5) * 0.50));
      writeSyn(hidStart + preLocal, nInput + outIdx, w, 1.0);
    }
    g4End = idx;
  } else {
    const remaining = Math.max(0, nSynapses - idx);
    const inHidShare = allowDirectSkip ? 0.12 : 0.30;
    const hidOutShare = allowDirectSkip ? 0.10 : 0.25;
    const nInHid = Math.min(remaining, Math.floor(remaining * inHidShare));
    const nHidOut = Math.min(remaining - nInHid, Math.floor(remaining * hidOutShare));
    const nRecurrent = remaining - nInHid - nHidOut;
    const nHidExcSyn = Math.floor(nRecurrent * 0.80);
    const nHidInhSyn = nRecurrent - nHidExcSyn;

    // Group 1: Topographic Input -> Hidden Excitatory projections (1/(d^2 + 0.10) receptive fields)
    g1Start = idx;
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
        writeSyn(pre, hidStart + postLocal, 0.22 + 0.32 * uni(), 1.0);
      }
    }
    g1End = idx;

    // Group 2: Hidden Excitatory -> Hidden (1/(d^2 + 1) spatial law matching brain-engine.cpp!)
    g2Start = idx;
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
    g2End = idx;

    // Group 3: Hidden Inhibitory -> Hidden Local Surround Inhibition
    g3Start = idx;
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
    g3End = idx;

    // Group 4: Hidden Excitatory -> Output Motor/Class Readout
    g4Start = idx;
    while (idx < g4Start + nHidOut && idx < nSynapses) {
      const preLocal = nextU32() % nHidExc;
      const outIdx = nextU32() % nOutput;
      writeSyn(hidStart + preLocal, nInput + outIdx, 0.14 + 0.24 * uni(), 1.0);
    }
    g4End = idx;
  }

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
    this.preTrace = new Float32Array(nNeuron);
    this.psi = new Float32Array(nNeuron);
    this.fastRate = new Float32Array(nNeuron);
    this.outActTrace = new Float32Array(nOutput);
    this.outRlSig = new Float32Array(nOutput);
    this.outTeachSig = new Float32Array(nOutput);
    this.fbRlAccum = new Int32Array(nNeuron);
    this.fbTeachAccum = new Int32Array(nNeuron);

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

  resetEpisodeTraces() {
    this.v.fill(this.cfg.vRest);
    this.u.fill(this.cfg.izhB * this.cfg.vRest);
    this.refrac.fill(0);
    this.preTrace.fill(0);
    this.psi.fill(0);
    this.fastRate.fill(0);
    this.eTrace.fill(0);
    this.outActTrace.fill(0);
    this.outRlSig.fill(0);
    this.outTeachSig.fill(0);
    this.iAccum.fill(0);
    this.fbRlAccum.fill(0);
    this.fbTeachAccum.fill(0);
    this.spikes.fill(0);
    this.dopamine = 0.0;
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

  step(afferentSpikes, expectedOut = null, externalReward = 0.0) {
    this.renormalizeClockIfNeeded();
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nSynapses } = this.graph;
    const now = ++this.clock;
    this.passCount++;

    const isApical = cfg.creditMode !== 'scalar-stdp';
    this.dopamine = this.dopamine * 0.88 + externalReward;
    const effectiveReward = this.dopamine * this.kGain;
    const doRewardMod = Math.abs(effectiveReward) > 1e-5;
    const hasTeacher = Boolean(expectedOut && cfg.teacherRate > 0.001);

    const [rNorm, nextRBar, nextRVar] = reward_stats_step(
      effectiveReward, this.rBar, this.rVar, cfg.alphaRBar, cfg.alphaRVar
    );

    // 1. Afferent spike injection strictly within [0, nInput)
    this.spikes.fill(0);
    const inLen = afferentSpikes ? Math.min(nInput, afferentSpikes.length) : 0;
    for (let i = 0; i < nInput; i++) {
      const spk = i < inLen && afferentSpikes[i] ? 1.0 : 0.0;
      if (spk > 0.5) {
        this.spikes[i] = 1;
        this.lastFired[i] = now;
        this.lastVisited[i]++;
      }
      const [rNext] = homeo_step(
        this.vTh[i], this.rateHz[i], spk, cfg.dtMs, cfg.tauRateMs,
        cfg.targetHz, 0.0, 0.0, cfg.vThMin, cfg.vThMax
      );
      this.rateHz[i] = rNext;
      const [epsNext, fastNext] = eprop_neuron_step(
        this.preTrace[i], this.fastRate[i], spk, cfg.vRest, this.vTh[i],
        cfg.alphaPre, cfg.alphaFast, cfg.psiMax, cfg.dvSurrHid
      );
      this.preTrace[i] = epsNext;
      this.fastRate[i] = fastNext;
      this.iAccum[i] = 0;
      this.fbRlAccum[i] = 0; this.fbTeachAccum[i] = 0;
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
      this.fbRlAccum[n] = 0; this.fbTeachAccum[n] = 0;

      if (isOut) {
        const o = n - nInput;
        if (isApical) iSyn += cfg.iBaseOut;
        iSyn = iSyn * this.gain[o] + this.bias[o];
        const uRand = (this.rng() / 4294967296.0) - 0.5;
        iSyn += uRand * cfg.exploreScale * (isApical ? 1.8 : 2.6);
        if (!isApical && hasTeacher) {
          const pTeach = Math.min(1.0, (expectedOut[o] || 0) * cfg.teacherRate);
          if ((this.rng() / 4294967296.0) < pTeach * 0.35) {
            iSyn += 2.8;
          }
        }
      } else {
        if (isApical) iSyn += cfg.iBaseHid;
        const uRand = (this.rng() / 4294967296.0) - (isApical ? 0.50 : 0.46);
        iSyn += uRand * cfg.exploreScale * (isApical ? 0.85 : 1.35);
      }

      let vNext, spike, refracNext, vSub, uNext = this.u[n];
      if (!isIzh) {
        [vNext, spike, refracNext, vSub] = lif_step(
          this.v[n], iSyn, this.refrac[n], this.vTh[n],
          cfg.dtMs, cfg.vRest, cfg.vReset, cfg.rM, cfg.tauM, cfg.tauRef
        );
      } else {
        const isInh = n >= nInput + nOutput + this.graph.nHidExc;
        const a = isInh ? 0.1 : cfg.izhA;
        const d = isInh ? 2.0 : cfg.izhD;
        [vNext, uNext, spike, vSub] = izh_step(
          this.v[n], this.u[n], iSyn * 7.5, cfg.izhPeak,
          cfg.dtMs, a, cfg.izhB, cfg.izhC, d
        );
        refracNext = 0;
      }

      if (spike > 0.5) {
        if (budgetRem <= 0 || (!isOut && budgetRem <= cfg.outCap)) {
          spike = 0.0;
          vNext = isIzh ? Math.min(vNext, cfg.izhPeak - 1.0) : (this.vTh[n] - 0.25);
        } else {
          budgetRem--;
          if (isOut) outSpikesCount++;
        }
      }

      const vThEff = isIzh ? cfg.izhPeak : this.vTh[n];
      const dvSurrEff = isIzh ? 45.0 : (isOut ? cfg.dvSurrOut : cfg.dvSurrHid);
      const [epsNext, fastNext, psiVal] = eprop_neuron_step(
        this.preTrace[n], this.fastRate[n], spike, vSub, vThEff,
        cfg.alphaPre, cfg.alphaFast, cfg.psiMax, dvSurrEff
      );
      this.preTrace[n] = epsNext;
      this.fastRate[n] = fastNext;
      this.psi[n] = psiVal;

      this.v[n] = vNext;
      this.u[n] = uNext;
      this.refrac[n] = refracNext;

      // In apical-eprop mode, homeostatic threshold adaptation stabilizes the recurrent cortical reservoir
      // without erasing learned readout selectivity on output neurons.
      const etaThEff = isApical && isOut ? 0.0 : cfg.etaTh;
      const thJumpEff = isApical && isOut ? 0.0 : cfg.thJump;
      const [rNext, thNext] = homeo_step(
        this.vTh[n], this.rateHz[n], spike, cfg.dtMs,
        cfg.tauRateMs, cfg.targetHz, etaThEff, thJumpEff, cfg.vThMin, cfg.vThMax
      );
      this.rateHz[n] = rNext;
      this.vTh[n] = thNext;

      if (spike > 0.5) {
        this.spikes[n] = 1;
        this.lastFired[n] = now;
        this.lastVisited[n]++;
      }
    }

    if (outSpikesCount > nOutput * 150) {
      cfg.exploreScale = Math.max(0.30, cfg.exploreScale * 0.85);
    }

    const { synGainOut, synGainInHid, synGainRecHid } = computeSynapticGains(this.graph, cfg);
    let dwRewAcc = 0.0;
    let dwTeachAcc = 0.0;

    if (!isApical) {
      // Legacy v0.2.0 Global Scalar 3-Factor R-STDP mode
      for (let s = 0; s < nSynapses; s++) {
        const base = s * 4;
        const src = this.synU32[base];
        const dst = this.synU32[base + 1];
        const w = this.synF32[base + 2];
        const sign = this.synF32[base + 3];

        const preSpiked = this.spikes[src] === 1;
        const postSpiked = this.spikes[dst] === 1;
        const isOutSyn = dst >= nInput && dst < nInput + nOutput ? 1.0 : 0.0;

        if (preSpiked) {
          const gain = isOutSyn > 0.5 ? synGainOut : synGainRecHid;
          this.iAccum[dst] += Math.round(w * sign * gain * CURRENT_SCALE);
        }

        let deltaT = 0.0;
        let coSpike = 0.0;
        if (preSpiked || postSpiked) {
          const tsPre = this.lastFired[src];
          const tsPost = this.lastFired[dst];
          if (tsPre > 0 && tsPost > 0) {
            const rawDt = (tsPost | 0) - (tsPre | 0);
            if (Math.abs(rawDt) <= 100) deltaT = rawDt * cfg.dtMs;
          }
          if (preSpiked && postSpiked) coSpike = 0.15;
          else if (preSpiked && isOutSyn > 0.5) coSpike = 0.04;
        }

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
    } else {
      // Stage 2b: Readout Competitive Innovation & Split AGREL (RL) / e-prop (Teacher) Credit Signals
      const instOutMean = outSpikesCount / Math.max(1, nOutput);
      const tieSign = (((now >>> 4) ^ (this.seed >>> 0)) & 1) !== 0 ? 1.0 : -1.0;
      // AGREL surprise (1 - pi_win) natively centers positive rewards without rBar sign-inversion!
      const rewardEff = doRewardMod ? Math.max(-2.0, Math.min(2.0, effectiveReward)) : 0.0;
      const etaRewEff = doRewardMod ? cfg.etaRewardOut * 0.10 : 0.0;
      const teachRateEff = hasTeacher ? cfg.teacherRate : 0.0;
      const hasLearning = doRewardMod || hasTeacher;

      for (let o = 0; o < nOutput; o++) {
        const spk = this.spikes[nInput + o] ? 1.0 : 0.0;
        const actPrev = this.outActTrace[o];
        const actPreview = Math.max(-cfg.traceMax, Math.min(cfg.traceMax, actPrev * (1.0 - cfg.kTauE) + (spk - instOutMean)));
        const choiceDir = actPreview > 1e-6 ? 1.0 : (actPreview < -1e-6 ? -1.0 : (o * 2 < nOutput ? tieSign : -tieSign));
        const targetProb = hasTeacher ? (expectedOut[o] || 0) * cfg.targetProbScale : 0.0;
        const [actNext, lRl, lTeach] = readout_credit_step(
          actPrev, cfg.kTauE, spk, instOutMean,
          choiceDir, rewardEff, this.fastRate[nInput + o], targetProb,
          teachRateEff, etaRewEff, cfg.etaTeachOut, cfg.traceMax
        );
        this.outActTrace[o] = actNext;
        this.outRlSig[o] = doRewardMod ? lRl : 0.0;
        this.outTeachSig[o] = hasTeacher ? lTeach : 0.0;
      }

      // Stage 3: Top-Down Apical Dendritic Broadcast across HID -> OUT synapses (associative fixed-point i32)
      const hidStart = nInput + nOutput;
      const g4 = this.graph.groups[4];
      if (hasLearning) {
        for (let s = g4.start; s < g4.end; s++) {
          const base = s * 4;
          const src = this.synU32[base];
          const dst = this.synU32[base + 1];
          if (src >= hidStart && dst >= nInput && dst < hidStart && this.synF32[base + 3] > 0.0) {
            const o = dst - nInput;
            const wDiff = this.synF32[base + 2] - cfg.wBalOut;
            if (doRewardMod) this.fbRlAccum[src] += Math.round(wDiff * this.outRlSig[o] * FB_SCALE);
            if (hasTeacher) this.fbTeachAccum[src] += Math.round(wDiff * this.outTeachSig[o] * FB_SCALE);
          }
        }
      }

      // Stage 4: Synaptic Traversal — Blanket-Inhibited Current Delivery, Forward e-prop Eligibility & Apical Weight Update
      const hidScale = cfg.apicalHidGain * (cfg.etaRewardHid / Math.max(0.01, cfg.etaRewardOut));
      const etaL2Eff = hasLearning ? cfg.etaL2 : 0.0;
      const invFbScale = 1.0 / FB_SCALE;

      for (let s = 0; s < nSynapses; s++) {
        const base = s * 4;
        const src = this.synU32[base];
        const dst = this.synU32[base + 1];
        const w = this.synF32[base + 2];
        const sign = this.synF32[base + 3];

        const isOutSyn = dst >= nInput && dst < hidStart ? 1.0 : 0.0;
        const isAffHid = src < nInput && isOutSyn < 0.5;
        const useBlanket = sign > 0.0 && (isOutSyn > 0.5 || isAffHid) ? 1.0 : 0.0;
        const wBal = isOutSyn > 0.5 ? cfg.wBalOut : cfg.wBalHid;

        let creditRl = 0.0;
        let creditTeach = 0.0;
        if (hasLearning && sign > 0.0) {
          if (isOutSyn > 0.5) {
            const o = dst - nInput;
            creditRl = this.outRlSig[o];
            creditTeach = this.outTeachSig[o];
          } else {
            creditRl = (this.fbRlAccum[dst] * invFbScale) * hidScale;
            creditTeach = (this.fbTeachAccum[dst] * invFbScale) * hidScale;
          }
        }

        const [wEff, traceNext, wNext, dw] = apical_synapse_step(
          w, this.eTrace[s], cfg.kTauE, this.psi[dst], this.preTrace[src],
          creditRl, creditTeach, wBal, sign, useBlanket, etaL2Eff, isOutSyn,
          cfg.traceMax, cfg.wMin, cfg.wMax
        );

        if (this.spikes[src] === 1) {
          const gain = isOutSyn > 0.5 ? synGainOut : (isAffHid ? synGainInHid : synGainRecHid);
          this.iAccum[dst] += Math.round(wEff * gain * CURRENT_SCALE);
        }

        this.eTrace[s] = traceNext;
        if (hasLearning && sign > 0.0) {
          this.synF32[base + 2] = wNext;
          if (doRewardMod) dwRewAcc += Math.abs(dw);
          else dwTeachAcc += Math.abs(dw);
        }
      }

      if (doRewardMod) {
        this.rBar = Math.max(-0.25, Math.min(0.25, nextRBar));
        this.rVar = nextRVar;
      }
    }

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
  synGainRecHid: f32,
  synGainOut: f32,

  creditMode: u32,
  hasTeacher: u32,
  hidOutStart: u32,
  hidOutCount: u32,

  synGainInHid: f32,
  wBalOut: f32,
  wBalHid: f32,
  etaTeachOut: f32,

  hidScale: f32,
  psiMax: f32,
  dvSurrOut: f32,
  dvSurrHid: f32,

  alphaPre: f32,
  alphaFast: f32,
  iBaseOut: f32,
  iBaseHid: f32,

  rewardEff: f32,
  tieSign: f32,
  targetProbScale: f32,
  padF: f32,
}

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<storage, read_write> syn: array<SynapsePacked>;
@group(0) @binding(2) var<storage, read_write> eTrace: array<f32>;
@group(0) @binding(3) var<storage, read_write> neuronState: array<vec4<f32>>; // (v, u, vTh, refrac)
// Packed per-neuron & readout trace storage (stays within 9 storage bindings!):
//   [0 .. nNeuron): rateHz
//   [nNeuron .. 2*nNeuron): preTrace (eps_pre)
//   [2*nNeuron .. 3*nNeuron): psi
//   [3*nNeuron .. 4*nNeuron): fastRate
//   [4*nNeuron .. 4*nNeuron + nOutput): outActTrace
//   [4*nNeuron + nOutput .. 4*nNeuron + 2*nOutput): outLearnSig
@group(0) @binding(4) var<storage, read_write> rateHz: array<f32>;
// Packed atomic i32 accumulators:
//   [0 .. nNeuron): somatic synaptic input current iAccum
//   [nNeuron .. 2*nNeuron): apical dendritic feedback fbAccum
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

  let offPre = P.nNeuron;
  let offPsi = 2u * P.nNeuron;
  let offFast = 3u * P.nNeuron;
  let isApical = P.creditMode == 1u;

  atomicStore(&iAccum[P.nNeuron + n], 0);
  atomicStore(&iAccum[2u * P.nNeuron + n], 0);

  if (n < P.nInput) {
    let spk = select(0.0, 1.0, afferentAndExpected[n] > 0.5);
    spikes[n] = select(0u, 1u, spk > 0.5);
    if (spk > 0.5) {
      lastFired[n] = P.clock;
    }
    let h = homeo_step(neuronState[n].z, rateHz[n], spk, P.dtMs, P.tauRateMs, P.targetHz, 0.0, 0.0, P.vThMin, P.vThMax);
    rateHz[n] = h[0];
    let ep = eprop_neuron_step(rateHz[offPre + n], rateHz[offFast + n], spk, P.vRest, neuronState[n].z, P.alphaPre, P.alphaFast, P.psiMax, P.dvSurrHid);
    rateHz[offPre + n] = ep[0];
    rateHz[offFast + n] = ep[1];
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
    if (isApical) {
      iSyn += P.iBaseOut;
    }
    iSyn = iSyn * g + b;
    let uRand = rand01(n + P.seed, P.clock) - 0.5;
    iSyn += uRand * P.exploreScale * select(2.6, 1.8, isApical);
    if (!isApical && P.teacherRate > 0.001) {
      let expVal = afferentAndExpected[P.nInput + o];
      let pTeach = min(1.0, expVal * P.teacherRate);
      if (rand01(n ^ 0x55aa55aau, P.clock + P.seed) < pTeach * 0.35) {
        iSyn += 2.8;
      }
    }
  } else {
    if (isApical) {
      iSyn += P.iBaseHid;
    }
    let uRand = rand01(n + P.seed, P.clock) - select(0.46, 0.50, isApical);
    iSyn += uRand * P.exploreScale * select(1.35, 0.85, isApical);
  }

  var st = neuronState[n];
  var vNext = st.x;
  var uNext = st.y;
  var spike = 0.0;
  var refracNext = st.w;
  var vSub = st.x;

  if (P.membraneMode == 0u) {
    let res = lif_step(st.x, iSyn, st.w, st.z, P.dtMs, P.vRest, P.vReset, P.rM, P.tauM, P.tauRef);
    vNext = res[0];
    spike = res[1];
    refracNext = res[2];
    vSub = res[3];
  } else {
    let isInh = n >= (P.nInput + P.nOutput + P.nHidExc);
    let a = select(P.izhA, 0.1, isInh);
    let d = select(P.izhD, 2.0, isInh);
    let res = izh_step(st.x, st.y, iSyn * 7.5, P.izhPeak, P.dtMs, a, P.izhB, P.izhC, d);
    vNext = res[0];
    uNext = res[1];
    spike = res[2];
    vSub = res[3];
    refracNext = 0.0;
  }

  if (spike > 0.5) {
    let oldRem = atomicSub(&counters[0], 1u);
    if (oldRem == 0u || oldRem > P.maxSpikes || (!isOut && oldRem <= P.outCap)) {
      spike = 0.0;
      vNext = select(st.z - 0.25, min(vNext, P.izhPeak - 1.0), P.membraneMode == 1u);
    } else if (isOut) {
      atomicAdd(&counters[1], 1u);
    }
  }

  let vThEff = select(st.z, P.izhPeak, P.membraneMode == 1u);
  let dvSurrEff = select(select(P.dvSurrHid, P.dvSurrOut, isOut), 45.0, P.membraneMode == 1u);
  let ep = eprop_neuron_step(rateHz[offPre + n], rateHz[offFast + n], spike, vSub, vThEff, P.alphaPre, P.alphaFast, P.psiMax, dvSurrEff);
  rateHz[offPre + n] = ep[0];
  rateHz[offFast + n] = ep[1];
  rateHz[offPsi + n] = ep[2];

  let etaThEff = select(P.etaTh, 0.0, isApical && isOut);
  let thJumpEff = select(P.thJump, 0.0, isApical && isOut);
  let hm = homeo_step(st.z, rateHz[n], spike, P.dtMs, P.tauRateMs, P.targetHz, etaThEff, thJumpEff, P.vThMin, P.vThMax);
  rateHz[n] = hm[0];
  neuronState[n] = vec4<f32>(vNext, uNext, hm[1], refracNext);

  if (spike > 0.5) {
    spikes[n] = 1u;
    lastFired[n] = P.clock;
  } else {
    spikes[n] = 0u;
  }
}

@compute @workgroup_size(64)
fn compute_readout_credit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= P.nOutput || P.creditMode == 0u) { return; }

  let offFast = 3u * P.nNeuron;
  let offAct = 4u * P.nNeuron;
  let offRl = 4u * P.nNeuron + P.nOutput;
  let offTeach = 4u * P.nNeuron + 2u * P.nOutput;

  let outSpkTotal = atomicLoad(&counters[1]);
  let instOutMean = f32(outSpkTotal) / f32(max(1u, P.nOutput));
  let spk = select(0.0, 1.0, spikes[P.nInput + o] == 1u);
  let actPrev = rateHz[offAct + o];
  let actPreview = clamp(actPrev * (1.0 - P.kTauE) + (spk - instOutMean), -P.traceMax, P.traceMax);
  let fallbackSign = select(-P.tieSign, P.tieSign, (o * 2u) < P.nOutput);
  let choiceDir = select(select(fallbackSign, -1.0, actPreview < -1e-6), 1.0, actPreview > 1e-6);

  let doRew = P.doRewardMod == 1u;
  let hasTeach = P.hasTeacher == 1u;
  let etaRewEff = select(0.0, P.etaRewardOut * 0.10, doRew);
  let teachRateEff = select(0.0, P.teacherRate, hasTeach);
  let targetProb = select(0.0, afferentAndExpected[P.nInput + o] * P.targetProbScale, hasTeach);

  let rc = readout_credit_step(
    actPrev, P.kTauE, spk, instOutMean,
    choiceDir, select(0.0, P.rewardEff, doRew), rateHz[offFast + P.nInput + o], targetProb,
    teachRateEff, etaRewEff, P.etaTeachOut, P.traceMax
  );
  rateHz[offAct + o] = rc[0];
  rateHz[offRl + o] = select(0.0, rc[1], doRew);
  rateHz[offTeach + o] = select(0.0, rc[2], hasTeach);
}

@compute @workgroup_size(256)
fn broadcast_apical_feedback(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x + gid.y * (65535u * 256u);
  if (idx >= P.hidOutCount || P.creditMode == 0u) { return; }
  let s = P.hidOutStart + idx;

  let rec = syn[s];
  let hidStart = P.nInput + P.nOutput;
  if (rec.sign > 0.0 && rec.src >= hidStart && rec.dst >= P.nInput && rec.dst < hidStart) {
    let offRl = 4u * P.nNeuron + P.nOutput;
    let offTeach = 4u * P.nNeuron + 2u * P.nOutput;
    let o = rec.dst - P.nInput;
    let wDiff = rec.w - P.wBalOut;
    if (P.doRewardMod == 1u) {
      atomicAdd(&iAccum[P.nNeuron + rec.src], i32(round(wDiff * rateHz[offRl + o] * 1048576.0)));
    }
    if (P.hasTeacher == 1u) {
      atomicAdd(&iAccum[2u * P.nNeuron + rec.src], i32(round(wDiff * rateHz[offTeach + o] * 1048576.0)));
    }
  }
}

@compute @workgroup_size(256)
fn finalize_apical_feedback(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= P.nNeuron || P.creditMode == 0u) { return; }
  let offFbRl = 4u * P.nNeuron + 3u * P.nOutput;
  let offFbTeach = 5u * P.nNeuron + 3u * P.nOutput;
  let rawRl = atomicLoad(&iAccum[P.nNeuron + n]);
  let rawTeach = atomicLoad(&iAccum[2u * P.nNeuron + n]);
  rateHz[offFbRl + n] = (f32(rawRl) * (1.0 / 1048576.0)) * P.hidScale;
  rateHz[offFbTeach + n] = (f32(rawTeach) * (1.0 / 1048576.0)) * P.hidScale;
}

@compute @workgroup_size(256)
fn traverse_synapses(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let s = gid.x + gid.y * (65535u * 256u);
  if (s >= P.nSynapses) { return; }

  var rec = syn[s];
  let preSpiked = spikes[rec.src] == 1u;
  let postSpiked = spikes[rec.dst] == 1u;
  let hidStart = P.nInput + P.nOutput;
  let isOutSyn = select(0.0, 1.0, rec.dst >= P.nInput && rec.dst < hidStart);
  let doRew = P.doRewardMod == 1u;

  if (P.creditMode == 0u) {
    if (preSpiked) {
      let gain = select(P.synGainRecHid, P.synGainOut, isOutSyn > 0.5);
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
        if (doRew) { atomicAdd(&counters[2], scaled); }
        else { atomicAdd(&counters[3], scaled); }
      }
    }
    return;
  }

  // Apical Broadcast e-prop + Blanket PV Inhibition + AGREL Surprise Dopamine mode
  let offPre = P.nNeuron;
  let offPsi = 2u * P.nNeuron;
  let offRl = 4u * P.nNeuron + P.nOutput;
  let offTeach = 4u * P.nNeuron + 2u * P.nOutput;
  let offFbRl = 4u * P.nNeuron + 3u * P.nOutput;
  let offFbTeach = 5u * P.nNeuron + 3u * P.nOutput;
  let hasLearning = doRew || (P.hasTeacher == 1u);

  let isAffHid = (rec.src < P.nInput) && (isOutSyn < 0.5);
  let useBlanket = select(0.0, 1.0, rec.sign > 0.0 && (isOutSyn > 0.5 || isAffHid));
  let wBal = select(P.wBalHid, P.wBalOut, isOutSyn > 0.5);

  var creditRl = 0.0;
  var creditTeach = 0.0;
  if (hasLearning && rec.sign > 0.0) {
    if (isOutSyn > 0.5) {
      let o = rec.dst - P.nInput;
      creditRl = rateHz[offRl + o];
      creditTeach = rateHz[offTeach + o];
    } else {
      creditRl = rateHz[offFbRl + rec.dst];
      creditTeach = rateHz[offFbTeach + rec.dst];
    }
  }

  let etaL2Eff = select(0.0, P.etaL2, hasLearning);
  let ap = apical_synapse_step(
    rec.w, eTrace[s], P.kTauE, rateHz[offPsi + rec.dst], rateHz[offPre + rec.src],
    creditRl, creditTeach, wBal, rec.sign, useBlanket, etaL2Eff, isOutSyn,
    P.traceMax, P.wMin, P.wMax
  );

  if (preSpiked) {
    let gain = select(P.synGainRecHid, select(P.synGainInHid, P.synGainOut, isOutSyn > 0.5), isOutSyn > 0.5 || isAffHid);
    let cur = i32(round(ap[0] * gain * 1024.0));
    atomicAdd(&iAccum[rec.dst], cur);
  }

  eTrace[s] = ap[1];
  if (hasLearning && rec.sign > 0.0) {
    rec.w = ap[2];
    syn[s] = rec;
    if (lid.x == 0u) {
      let scaled = u32(abs(ap[3]) * 1000000.0);
      if (doRew) { atomicAdd(&counters[2], scaled); }
      else { atomicAdd(&counters[3], scaled); }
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

export async function requestWebGpuDevice() {
  if (!globalThis.navigator?.gpu) return null;
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter());
  if (!adapter) return null;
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
  const info = adapter.info || {};
  const label = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'WebGPU Adapter';
  return { adapter, device, label };
}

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

    const { nNeuron, nOutput, nSynapses } = this.graph;
    this.v = new Float32Array(nNeuron).fill(this.cfg.vRest);
    this.vTh = new Float32Array(nNeuron).fill(this.cfg.vThBase);
    this.rateHz = new Float32Array(nNeuron);
    this.spikes = new Uint8Array(nNeuron);
    this.gain = new Float32Array(nOutput).fill(1.0);
    this.bias = new Float32Array(nOutput).fill(0.0);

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
    this._uniformBufData = new ArrayBuffer(288); // 72 * 4 bytes (18 * 16-byte aligned rows)
    this._uniformU32 = new Uint32Array(this._uniformBufData);
    this._uniformF32 = new Float32Array(this._uniformBufData);
    this._readbackInFlight = false;
  }

  async init() {
    const d = this.device;
    const U = GPUBufferUsage;
    const { nNeuron, nInput, nOutput, nSynapses, synBuffer } = this.graph;

    const code = buildWgslShaderSource();
    d.pushErrorScope('validation');
    const module = d.createShaderModule({ code });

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

    const [pIntegrate, pReadoutCredit, pBroadcast, pFinalizeFb, pTraverse, pRenorm] = await Promise.all([
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'integrate_neurons' } }),
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'compute_readout_credit' } }),
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'broadcast_apical_feedback' } }),
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'finalize_apical_feedback' } }),
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'traverse_synapses' } }),
      d.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: 'renormalize_clock' } }),
    ]);
    const err = await d.popErrorScope();
    if (err) throw new Error(`WGSL validation failed: ${err.message}`);

    this.pIntegrate = pIntegrate;
    this.pReadoutCredit = pReadoutCredit;
    this.pBroadcast = pBroadcast;
    this.pFinalizeFb = pFinalizeFb;
    this.pTraverse = pTraverse;
    this.pRenorm = pRenorm;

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

    this.bUniform = mkBuf(288, U.UNIFORM | U.COPY_DST);
    this.bSyn = mkBuf(nSynapses * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC, synBuffer);
    this.bETrace = mkBuf(nSynapses * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bNeuronState = mkBuf(nNeuron * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC, initNeuronState);
    this.bRateHz = mkBuf((6 * nNeuron + 3 * nOutput) * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bIAccum = mkBuf(3 * nNeuron * 4, U.STORAGE | U.COPY_DST);
    this.bLastFired = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST);
    this.bSpikes = mkBuf(nNeuron * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bInput = mkBuf((nInput + 3 * nOutput) * 4, U.STORAGE | U.COPY_DST);
    this.bCounters = mkBuf(16, U.STORAGE | U.COPY_DST | U.COPY_SRC);

    this.neuronReadBytes = nNeuron * (16 + 4 + 4) + 16;
    this.bStageNeurons = mkBuf(this.neuronReadBytes, U.MAP_READ | U.COPY_DST);

    this.sliceLen = Math.min(256, Math.floor(nSynapses / 5) || nSynapses);
    this.bStageSynSlices = mkBuf(5 * this.sliceLen * 20, U.MAP_READ | U.COPY_DST);

    this.bindGroup = d.createBindGroup({
      layout: bgl,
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

  _writeUniforms(effectiveReward, rNorm, doRewardMod, hasTeacher) {
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nHidExc, nSynapses } = this.graph;
    const u = this._uniformU32;
    const f = this._uniformF32;

    const { synGainOut, synGainInHid, synGainRecHid } = computeSynapticGains(this.graph, cfg);
    const isApical = cfg.creditMode !== 'scalar-stdp';
    const hidScale = cfg.apicalHidGain * (cfg.etaRewardHid / Math.max(0.01, cfg.etaRewardOut));
    const tieSign = (((this.clock >>> 4) ^ (this.seed >>> 0)) & 1) !== 0 ? 1.0 : -1.0;
    const rewardEff = doRewardMod ? Math.max(-2.0, Math.min(2.0, effectiveReward)) : 0.0;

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
    f[46] = synGainRecHid;
    f[47] = synGainOut;

    const g4 = this.graph.groups[4];
    u[48] = isApical ? 1 : 0;
    u[49] = hasTeacher ? 1 : 0;
    u[50] = g4.start >>> 0;
    u[51] = Math.max(0, g4.end - g4.start) >>> 0;

    f[52] = synGainInHid;
    f[53] = cfg.wBalOut;
    f[54] = cfg.wBalHid;
    f[55] = cfg.etaTeachOut;

    f[56] = hidScale;
    f[57] = cfg.psiMax;
    f[58] = cfg.dvSurrOut;
    f[59] = cfg.dvSurrHid;

    f[60] = cfg.alphaPre;
    f[61] = cfg.alphaFast;
    f[62] = cfg.iBaseOut;
    f[63] = cfg.iBaseHid;

    f[64] = rewardEff;
    f[65] = tieSign;
    f[66] = cfg.targetProbScale;
    f[67] = 0.0;

    this.device.queue.writeBuffer(this.bUniform, 0, this._uniformBufData);
  }

  async step(afferentSpikes, expectedOut = null, externalReward = 0.0, syncReadback = false) {
    const d = this.device;
    const cfg = this.cfg;
    const { nNeuron, nInput, nOutput, nSynapses } = this.graph;

    if (this.clock > RENORM_THRESHOLD) {
      this._writeUniforms(0.0, 0.0, false, false);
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
    const isApical = cfg.creditMode !== 'scalar-stdp';
    this.dopamine = this.dopamine * 0.88 + externalReward;
    const effectiveReward = this.dopamine * this.kGain;
    const doRewardMod = Math.abs(effectiveReward) > 1e-5;
    const hasTeacher = Boolean(expectedOut && cfg.teacherRate > 0.001);

    const [rNorm, nextRBar, nextRVar] = reward_stats_step(
      effectiveReward, this.rBar, this.rVar, cfg.alphaRBar, cfg.alphaRVar
    );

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
    this._writeUniforms(effectiveReward, rNorm, doRewardMod, hasTeacher);

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();

    pass.setPipeline(this.pIntegrate);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(nNeuron / 256));

    const totalWg = Math.ceil(nSynapses / 256);
    if (isApical) {
      pass.setPipeline(this.pReadoutCredit);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(nOutput / 64));

      if (doRewardMod || hasTeacher) {
        const g4 = this.graph.groups[4];
        const fbCount = Math.max(0, g4.end - g4.start);
        if (fbCount > 0) {
          const fbWg = Math.ceil(fbCount / 256);
          pass.setPipeline(this.pBroadcast);
          pass.setBindGroup(0, this.bindGroup);
          if (fbWg <= 65535) pass.dispatchWorkgroups(fbWg, 1);
          else pass.dispatchWorkgroups(65535, Math.ceil(fbWg / 65535));
        }
        pass.setPipeline(this.pFinalizeFb);
        pass.setBindGroup(0, this.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(nNeuron / 256));
      }
    }

    pass.setPipeline(this.pTraverse);
    pass.setBindGroup(0, this.bindGroup);
    if (totalWg <= 65535) {
      pass.dispatchWorkgroups(totalWg, 1);
    } else {
      pass.dispatchWorkgroups(65535, Math.ceil(totalWg / 65535));
    }
    pass.end();

    if (!isApical) {
      this.rBar = nextRBar;
      this.rVar = nextRVar;
    } else if (doRewardMod) {
      this.rBar = Math.max(-0.25, Math.min(0.25, nextRBar));
      this.rVar = nextRVar;
    }

    if (syncReadback && this._pendingMapPromise) {
      await this._pendingMapPromise;
    }
    const wantRead = !this._readbackInFlight && (syncReadback || true);
    if (wantRead) {
      this._readbackInFlight = true;
      let off = 0;
      enc.copyBufferToBuffer(this.bNeuronState, 0, this.bStageNeurons, off, nNeuron * 16);
      off += nNeuron * 16;
      enc.copyBufferToBuffer(this.bRateHz, 0, this.bStageNeurons, off, nNeuron * 4);
      off += nNeuron * 4;
      enc.copyBufferToBuffer(this.bSpikes, 0, this.bStageNeurons, off, nNeuron * 4);
      off += nNeuron * 4;
      enc.copyBufferToBuffer(this.bCounters, 0, this.bStageNeurons, off, 16);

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
        this.rateHz.set(new Float32Array(nrnRaw, nNeuron * 16, nNeuron));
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
      }).catch((e) => {
        this._readbackInFlight = false;
        this._pendingMapPromise = null;
        if (!this._destroyed) throw e;
      });
      this._pendingMapPromise = mapPromise;

      if (syncReadback) await mapPromise;
    } else {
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
    for (const b of [
      this.bUniform, this.bSyn, this.bETrace, this.bNeuronState, this.bRateHz,
      this.bIAccum, this.bLastFired, this.bSpikes, this.bInput, this.bCounters,
      this.bStageNeurons, this.bStageSynSlices,
    ]) {
      b?.destroy();
    }
  }
}
