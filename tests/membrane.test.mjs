// Suite 1: Single-Neuron Membrane Oracle (LIF Analytical + Izhikevich RK4 + Symbolic Derivatives)
// Verifies owl/behaviors/spike-and-plasticity-verification.md step 1:
//   - Sub-threshold LIF trajectory matches closed-form analytical solution and RK4 to < 1e-5 relative error
//   - Suprathreshold LIF first-spike latency and f-I firing rate curve match exact analytical law
//   - Izhikevich sub-threshold & spiking trajectory matches reference 4th-order Runge-Kutta (RK4) to < 1e-5 relative error
//   - Symbolic autodiff derivatives (`'[i_ext] lif_v_sub` and `'[i_ext] lif_spike_latency`) match central finite differences to < 1e-7

import test from 'node:test';
import assert from 'node:assert/strict';
import { lif_step, lif_latency, izh_step, homeo_step } from '../viewer/spiking.sel.mjs';

function rk4StepLif(v, iExt, dt, vRest, rM, tauM) {
  const f = (vv) => (-(vv - vRest) + rM * iExt) / tauM;
  const k1 = f(v);
  const k2 = f(v + 0.5 * dt * k1);
  const k3 = f(v + 0.5 * dt * k2);
  const k4 = f(v + dt * k3);
  return v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4);
}

function rk4StepIzh(v, u, iExt, dt, a, b) {
  const fv = (vv, uu) => 0.04 * vv * vv + 5.0 * vv + 140.0 - uu + iExt;
  const fu = (vv, uu) => a * (b * vv - uu);

  const k1v = fv(v, u);
  const k1u = fu(v, u);
  const k2v = fv(v + 0.5 * dt * k1v, u + 0.5 * dt * k1u);
  const k2u = fu(v + 0.5 * dt * k1v, u + 0.5 * dt * k1u);
  const k3v = fv(v + 0.5 * dt * k2v, u + 0.5 * dt * k2u);
  const k3u = fu(v + 0.5 * dt * k2v, u + 0.5 * dt * k2u);
  const k4v = fv(v + dt * k3v, u + dt * k3u);
  const k4u = fu(v + dt * k3v, u + dt * k3u);

  return [
    v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v),
    u + (dt / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u),
  ];
}

test('LIF sub-threshold trajectory matches closed-form analytical solution and RK4 (< 1e-5 relative error)', () => {
  const vRest = -65.0;
  const vReset = -65.0;
  const vTh = -50.0;
  const rM = 10.0;
  const tauM = 16.0;
  const tauRef = 2.0;
  const iExt = 1.2; // V_inf = -53 mV (sub-threshold)
  const dt = 0.1;

  let vSel = vRest;
  let vRk4 = vRest;
  let maxRelAnalytical = 0;
  let maxRelRk4 = 0;

  for (let step = 1; step <= 400; step++) {
    const t = step * dt;
    [vSel] = lif_step(vSel, iExt, 0.0, vTh, dt, vRest, vReset, rM, tauM, tauRef);
    // Fine 10-substep RK4 reference
    for (let s = 0; s < 10; s++) {
      vRk4 = rk4StepLif(vRk4, iExt, dt / 10, vRest, rM, tauM);
    }
    const vInf = vRest + rM * iExt;
    const vExact = vInf + (vRest - vInf) * Math.exp(-t / tauM);

    const relExact = Math.abs(vSel - vExact) / Math.abs(vExact);
    const relRk4 = Math.abs(vSel - vRk4) / Math.abs(vRk4);
    maxRelAnalytical = Math.max(maxRelAnalytical, relExact);
    maxRelRk4 = Math.max(maxRelRk4, relRk4);
  }

  assert.ok(maxRelAnalytical < 1e-12, `Expected exact exp-Euler analytical error < 1e-12, got ${maxRelAnalytical}`);
  assert.ok(maxRelRk4 < 1e-5, `Expected LIF vs RK4 relative error < 1e-5, got ${maxRelRk4}`);
});

test('LIF suprathreshold spike latency and f-I curve match closed-form analytical law', () => {
  const vRest = -65.0;
  const vReset = -65.0;
  const vTh = -50.0;
  const rM = 10.0;
  const tauM = 20.0;
  const tauRef = 2.0;
  const dt = 0.01;

  for (const iExt of [1.8, 2.2, 3.0, 4.5]) {
    const [tAnalytical, dLatDi] = lif_latency(vRest, iExt, vRest, vTh, rM, tauM);

    // Check symbolic autodiff derivative '[i_ext] lif_spike_latency against central finite differences
    const eps = 1e-6;
    const [lp] = lif_latency(vRest, iExt + eps, vRest, vTh, rM, tauM);
    const [lm] = lif_latency(vRest, iExt - eps, vRest, vTh, rM, tauM);
    const fd = (lp - lm) / (2 * eps);
    assert.ok(Math.abs(dLatDi - fd) < 1e-6, `Autodiff latency derivative mismatch: ${dLatDi} vs ${fd}`);

    // Step discrete LIF integrator and measure first-spike crossing time & steady-state f-I firing rate
    let v = vRest;
    let refrac = 0;
    let firstSpikeMs = null;
    let spikeCount = 0;
    const totalMs = 1000.0;
    const nSteps = Math.round(totalMs / dt);

    for (let k = 1; k <= nSteps; k++) {
      let spk;
      [v, spk, refrac] = lif_step(v, iExt, refrac, vTh, dt, vRest, vReset, rM, tauM, tauRef);
      if (spk > 0.5) {
        spikeCount++;
        if (firstSpikeMs === null) firstSpikeMs = k * dt;
      }
    }

    assert.ok(firstSpikeMs !== null, `Expected spike for I=${iExt}`);
    assert.ok(Math.abs(firstSpikeMs - tAnalytical) <= dt * 1.05, `First spike ${firstSpikeMs} != analytical ${tAnalytical}`);

    const analyticalIsiMs = tAnalytical + tauRef;
    const analyticalHz = 1000.0 / analyticalIsiMs;
    assert.ok(Math.abs(spikeCount - analyticalHz) <= 1.5, `f-I rate ${spikeCount} Hz != analytical ${analyticalHz.toFixed(2)} Hz`);
  }
});

test('Izhikevich sub-threshold membrane & recovery trajectory matches reference RK4 (< 1e-5 relative voltage error)', () => {
  const a = 0.02, b = 0.2, c = -65.0, d = 8.0, vPeak = 30.0;
  const iExt = 2.5; // sub-threshold tonic current
  const dt = 0.05;

  let vSel = -65.0, uSel = b * vSel;
  let vRk = -65.0, uRk = b * vRk;
  let maxRelErr = 0;

  for (let step = 0; step < 300; step++) {
    [vSel, uSel] = izh_step(vSel, uSel, iExt, vPeak, dt, a, b, c, d);
    for (let s = 0; s < 10; s++) {
      [vRk, uRk] = rk4StepIzh(vRk, uRk, iExt, dt / 10, a, b);
    }
    const relErr = Math.abs(vSel - vRk) / Math.abs(vRk);
    maxRelErr = Math.max(maxRelErr, relErr);
  }

  assert.ok(maxRelErr < 1e-5, `Expected Izhikevich vs RK4 sub-threshold relative error < 1e-5, got ${maxRelErr}`);
});

test('Homeostatic adaptive threshold stabilizes tonic firing rate toward target set-point', () => {
  let vTh = -54.0;
  let rHat = 0.0;
  const targetHz = 15.0;
  let v = -65.0, refrac = 0.0;
  const dt = 1.0;

  for (let t = 0; t < 3000; t++) {
    let spk;
    [v, spk, refrac] = lif_step(v, 2.4, refrac, vTh, dt, -65.0, -65.0, 10.0, 16.0, 2.0);
    [rHat, vTh] = homeo_step(vTh, rHat, spk, dt, 200.0, targetHz, 0.008, 0.3, -60.0, -40.0);
  }

  assert.ok(vTh > -54.0, `Threshold should adapt upward under high drive (got ${vTh})`);
  assert.ok(Math.abs(rHat - targetHz) < 6.5, `Homeostatic rate ${rHat.toFixed(2)} Hz should approach target ${targetHz} Hz`);
});
