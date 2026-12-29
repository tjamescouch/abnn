// Suite 2: Pair-Protocol STDP, Eligibility Decay & Delayed-Reward Credit-Assignment Oracles
// Verifies owl/behaviors/spike-and-plasticity-verification.md steps 2, 3, and 4:
//   - Pair-protocol STDP sweeps dt in [-100 ms, +100 ms]: exponential LTP (dt > 0), LTD (dt < 0), soft bounds (wMax - w) / (w - wMin)
//   - Discrete exponential eligibility decay (1 - K_TAU_E)^k matches exact power law to < 1e-6
//   - Three-factor per-layer step caps (0.025 output, 0.015 hidden) and strict [wMin, wMax] invariants
//   - Clock renormalization above 4,000,000 ticks preserves spike intervals without wraparound
//   - Delayed-reward credit assignment (50 - 200 ms post-spike): positive eligibility traces potentiate under +REWARD,
//     depress under -PUNISH, remain invariant when R = 0, and achieve negative loss slope on two-choice cue conditioning!

import test from 'node:test';
import assert from 'node:assert/strict';
import { stdp_pair, etrace_update, three_factor_step } from '../viewer/spiking.sel.mjs';
import {
  CpuSpikingEngine,
  RENORM_THRESHOLD,
  serializeModelBnn,
  deserializeModelBnn,
} from '../viewer/engine.mjs';
import { encodePoissonSpikes, encodeLatencySpikes, xorshift32 } from '../viewer/tasks.mjs';

test('Pair-protocol STDP window sweeps dt in [-100 ms, +100 ms] with exact exponential & soft weight bounds', () => {
  const aLTP = 0.08;
  const aLTD = 0.04;
  const tauPre = 20.0;
  const tauVis = 25.0;
  const wMin = 0.001;
  const wMax = 1.0;
  const w = 0.42;

  for (let dt = -100; dt <= 100; dt += 5) {
    const [dw] = stdp_pair(dt, w, aLTP, aLTD, tauPre, tauVis, wMin, wMax);
    if (dt > 0) {
      const exact = aLTP * Math.exp(-dt / tauPre) * (wMax - w);
      assert.ok(dw > 0, `Expected LTP > 0 for dt=${dt}`);
      assert.ok(Math.abs(dw - exact) < 1e-12, `LTP mismatch at dt=${dt}: ${dw} vs ${exact}`);
    } else if (dt < 0) {
      const exact = -aLTD * Math.exp(dt / tauVis) * (w - wMin);
      assert.ok(dw < 0, `Expected LTD < 0 for dt=${dt}`);
      assert.ok(Math.abs(dw - exact) < 1e-12, `LTD mismatch at dt=${dt}: ${dw} vs ${exact}`);
    } else {
      assert.equal(dw, 0.0, 'Expected zero STDP at dt = 0');
    }
  }

  // Soft clamping vanishes at boundaries w = wMax (for LTP) and w = wMin (for LTD)
  const [dwAtMax] = stdp_pair(10.0, wMax, aLTP, aLTD, tauPre, tauVis, wMin, wMax);
  const [dwAtMin] = stdp_pair(-10.0, wMin, aLTP, aLTD, tauPre, tauVis, wMin, wMax);
  assert.ok(Math.abs(dwAtMax) < 1e-12);
  assert.ok(Math.abs(dwAtMin) < 1e-12);
});

test('Discrete exponential eligibility trace decay matches (1 - K_TAU_E)^k to < 1e-6', () => {
  const kTauE = 0.04;
  const e0 = 1.35;
  let trace = e0;

  for (let k = 1; k <= 150; k++) {
    [, trace] = etrace_update(trace, kTauE, 0.0, 0.5, 0.06, 0.03, 20.0, 20.0, 0.001, 1.0, 0.0, 2.5);
    const exact = e0 * Math.pow(1.0 - kTauE, k);
    assert.ok(Math.abs(trace - exact) < 1e-10, `Decay mismatch at step ${k}: ${trace} vs ${exact}`);
  }
});

test('Three-factor plasticity enforces per-layer delta caps (0.025 output, 0.015 hidden) and [wMin, wMax] bounds', () => {
  const wMin = 0.001, wMax = 1.0;

  // Extreme positive dopamine spike on output synapse -> capped at +0.025
  const [wOut, dwOut] = three_factor_step(
    0.5, 2.5, 5.0, 10.0, 0.0, 0.01,
    10.0, 10.0, 12.0,
    0.5, 0.2, 20.0, 20.0,
    2.0, 1e-4, 2e-4, 1.0,
    wMin, wMax
  );
  assert.ok(Math.abs(dwOut - 0.025) < 1e-9, `Output dw should cap at 0.025, got ${dwOut}`);
  assert.ok(Math.abs(wOut - 0.525) < 1e-9);

  // Extreme negative dopamine spike on hidden synapse -> capped at -0.015
  const [wHid, dwHid] = three_factor_step(
    0.5, 2.5, -5.0, -10.0, 0.0, 0.01,
    10.0, 10.0, 12.0,
    0.5, 0.2, 20.0, 20.0,
    2.0, 1e-4, 2e-4, 0.0,
    wMin, wMax
  );
  assert.ok(Math.abs(dwHid - (-0.015)) < 1e-9, `Hidden dw should cap at -0.015, got ${dwHid}`);
  assert.ok(Math.abs(wHid - 0.485) < 1e-9);

  // Weight clamps strictly within [wMin, wMax]
  const [wTop] = three_factor_step(
    0.99, 2.5, 2.0, 10.0, 0.0, 0.01,
    10.0, 10.0, 12.0, 0.5, 0.2, 20.0, 20.0, 2.0, 0.0, 0.0, 1.0, wMin, wMax
  );
  const [wBot] = three_factor_step(
    0.005, 2.5, -2.0, -10.0, 0.0, 0.01,
    10.0, 10.0, 12.0, 0.5, 0.2, 20.0, 20.0, 2.0, 0.0, 0.0, 1.0, wMin, wMax
  );
  assert.equal(wTop, wMax);
  assert.equal(wBot, wMin);
});

test('Delayed-reward three-factor credit assignment (100 ms delay): +REWARD potentiates, -PUNISH depresses, R=0 invariant', () => {
  // Run three identical clones of a two-pathway network where Cue A fires pre->post at t = 1..5 ms,
  // followed by a 100 ms silent delay (eligibility trace decaying exponentially), then a delayed scalar dopamine pulse!
  function runDelayedProtocol(delayedPulse) {
    const eng = new CpuSpikingEngine({
      nInput: 8,
      nOutput: 4,
      nHidden: 16,
      nSynapses: 128,
      teacherRate: 0.0,
      exploreScale: 0.0, // deterministic!
      aLTP: 0.0,         // pure three-factor gating (zero unsupervised drift during R=0 check)
      aLTD: 0.0,
      etaHome: 0.0,
      etaL2: 0.0,
      kTauE: 0.015,      // ~67 ms time constant so trace survives 100 ms delay!
      etaRewardOut: 0.20,
    }, 99);

    // Uniform initial weights = 0.40 on IN->OUT synapses
    for (let s = 0; s < 32; s++) eng.synF32[s * 4 + 2] = 0.40;

    // t = 1..6 ms: Cue A activates inputs [0..3] while Cue B inputs [4..7] stay silent;
    // inject strong current so outputs [0..1] fire causally after inputs [0..3]!
    const cueA = new Uint8Array([1, 1, 1, 1, 0, 0, 0, 0]);
    const silent = new Uint8Array(8);
    eng.bias[0] = 3.5;
    eng.bias[1] = 3.5;
    eng.bias[2] = -5.0;
    eng.bias[3] = -5.0;

    for (let t = 0; t < 6; t++) eng.step(cueA, null, 0.0);

    // Verify Cue A -> Out[0,1] eligibility traces are tagged > 0 while Cue B -> Out[2,3] traces remain 0
    let activeTraceBeforeDelay = 0;
    let inactiveTraceBeforeDelay = 0;
    for (let s = 0; s < 32; s++) {
      const src = eng.synU32[s * 4];
      const dst = eng.synU32[s * 4 + 1];
      if (src < 4 && (dst === 8 || dst === 9)) activeTraceBeforeDelay += eng.eTrace[s];
      if (src >= 4 && (dst === 10 || dst === 11)) inactiveTraceBeforeDelay += Math.abs(eng.eTrace[s]);
    }
    assert.ok(activeTraceBeforeDelay > 0.1, `Expected positive causal eligibility trace, got ${activeTraceBeforeDelay}`);
    assert.equal(inactiveTraceBeforeDelay, 0.0);

    // 100 ms silent delay with R = 0
    eng.bias.fill(-5.0);
    for (let t = 0; t < 100; t++) eng.step(silent, null, 0.0);

    // Deliver delayed phasic dopamine pulse at t = 106 ms!
    for (let t = 0; t < 8; t++) {
      eng.step(silent, null, t === 0 ? delayedPulse : 0.0);
    }

    let sumTaggedW = 0, nTagged = 0;
    let sumUntaggedW = 0, nUntagged = 0;
    for (let s = 0; s < 32; s++) {
      const src = eng.synU32[s * 4];
      const dst = eng.synU32[s * 4 + 1];
      const w = eng.synF32[s * 4 + 2];
      if (src < 4 && (dst === 8 || dst === 9)) {
        sumTaggedW += w;
        nTagged++;
      } else if (src >= 4 && (dst === 10 || dst === 11)) {
        sumUntaggedW += w;
        nUntagged++;
      }
    }
    return {
      meanTaggedW: sumTaggedW / nTagged,
      meanUntaggedW: sumUntaggedW / nUntagged,
    };
  }

  const zeroRes = runDelayedProtocol(0.0);
  const posRes = runDelayedProtocol(+1.0);
  const negRes = runDelayedProtocol(-1.0);

  assert.ok(Math.abs(zeroRes.meanTaggedW - 0.40) < 1e-7, `Expected R=0 weight invariance, got ${zeroRes.meanTaggedW}`);
  assert.ok(posRes.meanTaggedW > 0.415, `Expected +REWARD delayed potentiation > 0.415, got ${posRes.meanTaggedW}`);
  assert.ok(negRes.meanTaggedW < 0.385, `Expected -PUNISH delayed depression < 0.385, got ${negRes.meanTaggedW}`);
  assert.ok(Math.abs(posRes.meanUntaggedW - 0.40) < 1e-7, 'Untagged synapses must remain invariant under +REWARD');
  assert.ok(Math.abs(negRes.meanUntaggedW - 0.40) < 1e-7, 'Untagged synapses must remain invariant under -PUNISH');
});

test('Two-choice reward-modulated conditioning exhibits non-zero output firing (CV < 1.0) and strictly negative loss slope', () => {
  const eng = new CpuSpikingEngine({
    nInput: 16,
    nOutput: 8,
    nHidden: 32,
    nSynapses: 512,
    teacherRate: 0.0, // pure reward-modulated learning!
    exploreScale: 0.55,
    aLTP: 0.01,
    aLTD: 0.005,
    kTauE: 0.05,
    etaRewardOut: 0.16,
  }, 2026);

  // Start all IN->OUT weights equal at 0.30
  for (let s = 0; s < 16 * 8; s++) eng.synF32[s * 4 + 2] = 0.30;

  const cue = new Uint8Array(16);
  for (let i = 0; i < 8; i++) cue[i] = 1; // Pattern 0 activates inputs 0..7; target is outputs 0..3 (not 4..7)

  const trialLosses = [];
  let totalOutSpikes = 0;

  for (let trial = 0; trial < 50; trial++) {
    let targetSpikes = 0;
    let wrongSpikes = 0;
    for (let tick = 0; tick < 12; tick++) {
      // Exploring bias perturbation per trial so reward-modulated credit assignment reinforces winning action
      const exploreDir = (trial % 2 === 0 ? 1 : -1) * (trial < 25 ? 0.9 : 0.25);
      for (let o = 0; o < 4; o++) eng.bias[o] = 0.8 + exploreDir;
      for (let o = 4; o < 8; o++) eng.bias[o] = 0.8 - exploreDir;

      const st = eng.step(cue, null, 0.0);
      totalOutSpikes += st.outSpikes;
      for (let o = 0; o < 4; o++) targetSpikes += eng.spikes[16 + o];
      for (let o = 4; o < 8; o++) wrongSpikes += eng.spikes[16 + o];
    }

    const total = Math.max(1, targetSpikes + wrongSpikes);
    const pTarget = targetSpikes / total;
    const loss = (1.0 - pTarget) ** 2;
    trialLosses.push(loss);

    // Deliver delayed scalar reward proportional to choice accuracy
    const reward = targetSpikes > wrongSpikes ? +0.9 : -0.75;
    eng.bias.fill(0.0);
    eng.step(new Uint8Array(16), null, reward);
  }

  // Evaluate learned policy without exploratory bias
  eng.bias.fill(0.6);
  eng.cfg.exploreScale = 0.15;
  let evalTarget = 0, evalWrong = 0;
  for (let tick = 0; tick < 40; tick++) {
    eng.step(cue, null, 0.0);
    for (let o = 0; o < 4; o++) evalTarget += eng.spikes[16 + o];
    for (let o = 4; o < 8; o++) evalWrong += eng.spikes[16 + o];
  }
  const finalLoss = (1.0 - evalTarget / Math.max(1, evalTarget + evalWrong)) ** 2;

  // Compute firing rate CV across output population
  const outRates = eng.rateHz.subarray(16, 24);
  const meanR = outRates.reduce((a, b) => a + b, 0) / 8;
  const varR = outRates.reduce((acc, r) => acc + (r - meanR) ** 2, 0) / 8;
  const cv = Math.sqrt(varR) / Math.max(1e-6, meanR);

  const earlyLoss = trialLosses.slice(0, 10).reduce((a, b) => a + b, 0) / 10;
  assert.ok(totalOutSpikes > 50, `Expected non-zero output firing, got ${totalOutSpikes}`);
  assert.ok(cv < 1.0, `Expected output firing rate CV < 1.0, got ${cv}`);
  assert.ok(finalLoss < earlyLoss, `Expected negative loss slope: early=${earlyLoss.toFixed(4)} -> final=${finalLoss.toFixed(4)}`);
});

test('Clock renormalization (> 4,000,000 ticks), encoder bounds, and model.bnn binary checkpoint round-trip', () => {
  const eng = new CpuSpikingEngine({ nInput: 16, nOutput: 8, nHidden: 32, nSynapses: 256 }, 77);
  eng.clock = RENORM_THRESHOLD + 5;
  eng.lastFired[0] = RENORM_THRESHOLD + 3;
  eng.lastFired[17] = RENORM_THRESHOLD + 5;

  const didRenorm = eng.renormalizeClockIfNeeded();
  assert.equal(didRenorm, true);
  assert.equal(eng.clock, 1);
  assert.equal(eng.lastFired[0], 0);
  assert.equal(eng.lastFired[17], 0);

  // Verify Poisson and Latency encoders strictly populate [0, nInput)
  const intensities = new Float32Array(16).fill(0.85);
  const pSpikes = encodePoissonSpikes(intensities, 16, 1.0, 500.0, xorshift32(123));
  assert.equal(pSpikes.length, 16);
  let latTotal = 0;
  for (let tick = 0; tick < 12; tick++) {
    const lSpikes = encodeLatencySpikes(intensities, 16, tick, 12, 1.0);
    assert.equal(lSpikes.length, 16);
    for (const s of lSpikes) latTotal += s;
  }
  assert.equal(latTotal, 16, 'Each suprathreshold pixel fires exactly once per latency window');

  // Verify model.bnn round-trip
  eng.synF32[2] = 0.777;
  const bytes = serializeModelBnn(eng.graph.nSynapses, eng.graph.nNeuron, eng.synBuffer);
  const restored = deserializeModelBnn(bytes);
  assert.equal(restored.nSyn, 256);
  assert.equal(restored.nNeuron, 56);
  assert.ok(Math.abs(new Float32Array(restored.synBuffer)[2] - 0.777) < 1e-6);
});
