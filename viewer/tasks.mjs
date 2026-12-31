// Sensory spike encoders (Poisson rate + first-spike latency) and zero-blob sensorimotor tasks:
//   1. DrawingPadTask   — Interactive 2D 16x16 sensory drawing pad with Poisson & first-spike latency encoding + teacher/dopamine conditioning
//   2. CorticalPongTask — Embodied closed-loop sensory-motor Cortical Pong Reflex Arena learning live from phasic +REWARD / -PUNISH dopamine pulses
//   3. ForagingArenaTask — Closed-loop 2D embodied chemotaxis / foraging arena steered by motor population spikes
//   4. MicroMnistTask   — Compact quantized 16x16 Micro-MNIST pattern stream (< 64 KB, zero 56 MB binary fetches)
//   5. WaveformTask     — Deterministic / phase-swept FunctionalDataset sinusoid matching native macOS ABNN

import { loadMicroMnist } from './micro-mnist.mjs';
import { lif_latency, readout_filter_step } from './spiking.sel.mjs';

export function xorshift32(seed) {
  let s = (seed >>> 0) || 0x9e3779b9;
  return function next() {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296.0;
  };
}

/**
 * Poisson rate-coded afferent spike encoder.
 * Emits spikes strictly within [0, nInput) and never mutates hidden or output state.
 */
export function encodePoissonSpikes(intensities, nInput, dtMs, maxRateHz, rng, outSpikes) {
  const target = outSpikes || new Uint8Array(nInput);
  const scale = (maxRateHz * dtMs) / 1000.0;
  const len = Math.min(nInput, intensities.length);
  for (let i = 0; i < nInput; i++) {
    if (i < len) {
      const val = Math.max(0, Math.min(1, intensities[i]));
      target[i] = rng() < val * scale ? 1 : 0;
    } else {
      target[i] = 0;
    }
  }
  return target;
}

/**
 * First-spike latency encoder derived symbolically from sel/spiking.sel `lif_latency`.
 * Maps normalized pixel/sensor intensity x in (0, 1] to suprathreshold current and fires
 * at a single exact discrete phase bin within [0, windowTicks) strictly inside [0, nInput).
 */
export function encodeLatencySpikes(intensities, nInput, tickInWindow, windowTicks, dtMs = 1.0, outSpikes) {
  const target = outSpikes || new Uint8Array(nInput);
  const winMs = Math.max(dtMs, windowTicks * dtMs);
  const curMs = (tickInWindow % Math.max(1, windowTicks)) * dtMs;
  const len = Math.min(nInput, intensities.length);
  for (let i = 0; i < nInput; i++) {
    if (i >= len || intensities[i] <= 0.04) {
      target[i] = 0;
      continue;
    }
    const x = Math.max(0.04, Math.min(1.0, intensities[i]));
    // Suprathreshold current I in [1.65, 6.0] -> exact LIF first-spike latency from sel/spiking.sel
    const iExt = 1.65 + 4.85 * x;
    const [latMs] = lif_latency(-65.0, iExt, -65.0, -50.0, 10.0, 12.0);
    const clampedMs = Math.max(0, Math.min(winMs - dtMs, latMs));
    const fireBin = Math.floor(clampedMs / dtMs);
    target[i] = fireBin === (tickInWindow % Math.max(1, windowTicks)) ? 1 : 0;
  }
  return target;
}

/**
 * Output firing-rate filter & adaptive Z-score tanh rescaler matching abnn/src/core/output-filter/rate-filter.h
 * and BrainEngine::run_one_pass, powered by `readout_filter_step` lowered from sel/spiking.sel.
 */
export class OutputRateFilter {
  constructor(nOutput, tauSec = 0.025, firSize = 12) {
    this.nOutput = nOutput;
    this.tauSec = tauSec;
    this.firSize = firSize;
    this.iir = new Float32Array(nOutput);
    this.smooth = new Float32Array(nOutput);
    this.rescaled = new Float32Array(nOutput);
    this.gain = new Float32Array(nOutput).fill(1.0);
    this.bias = new Float32Array(nOutput).fill(0.0);
    this.firRing = Array.from({ length: firSize }, () => new Float32Array(nOutput));
    this.firCursor = 0;
    this.firCount = 0;
    this.mu = 0.05;
    this.sigma2 = 0.02;
  }

  reset() {
    this.iir.fill(0);
    this.smooth.fill(0);
    this.rescaled.fill(0);
    this.gain.fill(1.0);
    this.bias.fill(0.0);
    for (const f of this.firRing) f.fill(0);
    this.firCursor = 0;
    this.firCount = 0;
    this.mu = 0.05;
    this.sigma2 = 0.02;
  }

  process(rawSpikes, expected, dtSec = 0.001, calibrate = true) {
    const n = this.nOutput;
    const slot = this.firRing[this.firCursor];
    for (let i = 0; i < n; i++) {
      const raw = rawSpikes[i] ? 1.0 : 0.0;
      const [rNext] = readout_filter_step(
        this.iir[i], raw, dtSec, this.tauSec,
        this.mu, this.sigma2, 1.0,
        this.gain[i], this.bias[i], expected ? expected[i] : 0.0, 1e-4, 1e-4
      );
      this.iir[i] = rNext;
      slot[i] = rNext;
    }
    this.firCursor = (this.firCursor + 1) % this.firSize;
    if (this.firCount < this.firSize) this.firCount++;

    let mean = 0;
    const invCount = 1.0 / Math.max(1, this.firCount);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let k = 0; k < this.firCount; k++) acc += this.firRing[k][i];
      const sm = acc * invCount;
      this.smooth[i] = sm;
      mean += sm;
    }
    mean /= Math.max(1, n);

    let variance = 0;
    for (let i = 0; i < n; i++) {
      const d = this.smooth[i] - mean;
      variance += d * d;
    }
    variance /= Math.max(1, n);

    const zAlpha = 0.02;
    this.mu = (1.0 - zAlpha) * this.mu + zAlpha * mean;
    this.sigma2 = (1.0 - zAlpha) * this.sigma2 + zAlpha * variance;

    for (let i = 0; i < n; i++) {
      const expVal = expected ? expected[i] : 0.0;
      const [, mapped, gNext, bNext] = readout_filter_step(
        this.smooth[i], 0.0, dtSec, this.tauSec,
        this.mu, this.sigma2, 1.0,
        this.gain[i], this.bias[i], expVal, calibrate ? 2.5e-4 : 0.0, calibrate ? 2.5e-4 : 0.0
      );
      this.rescaled[i] = mapped;
      if (calibrate && expected) {
        this.gain[i] = gNext;
        this.bias[i] = bNext;
      }
    }
    return this.rescaled;
  }
}

// Built-in crisp 16x16 procedural glyphs (0..9 + geometric primitives) for Drawing Pad presets
export function makeProceduralGlyph16(kind = 0) {
  const g = new Float32Array(256);
  const put = (x, y, val = 1.0) => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix >= 0 && ix < 16 && iy >= 0 && iy < 16) {
      g[iy * 16 + ix] = Math.max(g[iy * 16 + ix], val);
    }
  };
  const brush = (x, y, r = 1.15) => {
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const d = Math.hypot(dx, dy);
        if (d <= r + 0.6) put(x + dx, y + dy, Math.max(0, Math.min(1, 1.15 - d / (r + 0.55))));
      }
    }
  };
  const seg = (x0, y0, x1, y1, steps = 18) => {
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      brush(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 1.05);
    }
  };

  switch (kind % 10) {
    case 0: // Ring / '0'
      for (let a = 0; a < 36; a++) {
        const th = (a / 36) * Math.PI * 2;
        brush(7.5 + 4.3 * Math.cos(th), 7.5 + 5.2 * Math.sin(th), 1.0);
      }
      break;
    case 1: // Vertical bar / '1'
      seg(7.5, 2.5, 7.5, 13.0);
      seg(5.5, 4.2, 7.5, 2.5, 8);
      seg(5.2, 13.0, 10.0, 13.0, 10);
      break;
    case 2: // '2'
      seg(4.0, 4.0, 11.0, 3.5);
      seg(11.0, 3.5, 11.0, 7.2);
      seg(11.0, 7.2, 4.0, 12.8);
      seg(4.0, 12.8, 11.8, 12.8);
      break;
    case 3: // '3'
      seg(4.2, 3.2, 11.0, 3.2);
      seg(11.0, 3.2, 11.0, 12.8);
      seg(5.2, 7.8, 11.0, 7.8);
      seg(4.2, 12.8, 11.0, 12.8);
      break;
    case 4: // '4'
      seg(4.2, 3.0, 4.2, 8.5);
      seg(4.2, 8.5, 11.8, 8.5);
      seg(10.2, 3.0, 10.2, 13.0);
      break;
    case 5: // '5'
      seg(11.2, 3.0, 4.2, 3.0);
      seg(4.2, 3.0, 4.2, 7.6);
      seg(4.2, 7.6, 11.0, 7.6);
      seg(11.0, 7.6, 11.0, 12.6);
      seg(4.2, 12.6, 11.0, 12.6);
      break;
    case 6: // '6'
      seg(10.5, 3.0, 4.2, 7.5);
      seg(4.2, 7.5, 4.2, 12.6);
      seg(4.2, 12.6, 11.0, 12.6);
      seg(11.0, 12.6, 11.0, 8.2);
      seg(11.0, 8.2, 4.2, 8.2);
      break;
    case 7: // '7'
      seg(3.8, 3.2, 11.8, 3.2);
      seg(11.8, 3.2, 6.2, 13.0);
      break;
    case 8: // '8'
      for (let a = 0; a < 28; a++) {
        const th = (a / 28) * Math.PI * 2;
        brush(7.5 + 3.4 * Math.cos(th), 5.0 + 2.4 * Math.sin(th), 0.95);
        brush(7.5 + 3.8 * Math.cos(th), 10.4 + 2.7 * Math.sin(th), 0.95);
      }
      break;
    case 9: // '9'
      seg(11.0, 7.6, 4.2, 7.6);
      seg(4.2, 7.6, 4.2, 3.2);
      seg(4.2, 3.2, 11.0, 3.2);
      seg(11.0, 3.2, 11.0, 12.8);
      break;
  }
  return g;
}

/**
 * 1. Interactive 2D Sensory Drawing Pad (16x16 = 256 afferent channels -> 10 class populations mapped across nOutput).
 */
export class DrawingPadTask {
  constructor(nInput = 256, nOutput = 64) {
    this.id = 'pad';
    this.name = '2D Sensory Drawing Pad';
    this.nInput = nInput;
    this.nOutput = nOutput;
    this.pixels = makeProceduralGlyph16(3);
    this.targetClass = 3;
    this.numClasses = 10;
    this.inputBuf = new Float32Array(nInput);
    this.expectedBuf = new Float32Array(nOutput);
    this.classScores = new Float32Array(10);
    this.predictedClass = 0;
    this.stepCount = 0;
  }

  clear() {
    this.pixels.fill(0);
  }

  loadPresetGlyph(digit) {
    this.targetClass = ((digit % 10) + 10) % 10;
    this.pixels.set(makeProceduralGlyph16(this.targetClass));
  }

  loadFromMicroMnist(sampleIndex = 0) {
    const ds = loadMicroMnist();
    const idx = ((sampleIndex % ds.count) + ds.count) % ds.count;
    this.targetClass = ds.labels[idx];
    this.pixels.set(ds.images.subarray(idx * 256, (idx + 1) * 256));
  }

  paintNormalized(nx, ny, radius = 0.095, erase = false) {
    const cx = nx * 15;
    const cy = ny * 15;
    const rGrid = Math.max(0.85, radius * 16);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const d = Math.hypot(x - cx, y - cy);
        if (d <= rGrid + 0.75) {
          const idx = y * 16 + x;
          if (erase) {
            this.pixels[idx] = 0;
          } else {
            const strength = Math.max(0, Math.min(1, 1.15 - d / (rGrid + 0.6)));
            this.pixels[idx] = Math.min(1.0, Math.max(this.pixels[idx], strength));
          }
        }
      }
    }
  }

  step(outputRates) {
    this.stepCount++;
    this.inputBuf.fill(0);
    for (let i = 0; i < Math.min(256, this.nInput); i++) {
      this.inputBuf[i] = this.pixels[i];
    }

    // Partition nOutput into 10 class subpopulations
    this.expectedBuf.fill(0.04);
    const perClass = Math.max(1, Math.floor(this.nOutput / this.numClasses));
    const cStart = this.targetClass * perClass;
    const cEnd = Math.min(this.nOutput, cStart + perClass);
    for (let o = cStart; o < cEnd; o++) this.expectedBuf[o] = 0.95;

    let bestC = 0;
    let bestVal = -1;
    for (let c = 0; c < this.numClasses; c++) {
      let sum = 0;
      const s0 = c * perClass;
      const s1 = Math.min(this.nOutput, s0 + perClass);
      for (let o = s0; o < s1; o++) sum += outputRates ? outputRates[o] : 0;
      const avg = sum / Math.max(1, s1 - s0);
      this.classScores[c] = avg;
      if (avg > bestVal) {
        bestVal = avg;
        bestC = c;
      }
    }
    this.predictedClass = bestC;
    // Slight tonic reward when predicted class matches target stroke (only if stroke has ink)
    let ink = 0;
    for (let i = 0; i < 256; i++) ink += this.pixels[i];
    const autoReward = ink > 3.0 ? (bestC === this.targetClass ? 0.06 : -0.02) : 0.0;
    return {
      input: this.inputBuf,
      expected: this.expectedBuf,
      rewardPulse: autoReward,
      predictedClass: this.predictedClass,
      targetClass: this.targetClass,
      classScores: this.classScores,
    };
  }
}

/**
 * 2. Embodied Cortical Pong Reflex Arena:
 * Sensory afferents encode 2D ball position (12x12 receptive grid = 144), ball velocity (32),
 * paddle Y receptive tuning curve (40), and relative vertical tracking error (40) = 256 channels.
 * Output motor neurons split into UP (first half) and DOWN (second half) populations.
 * Paddle hits emit phasic +REWARD (+1.0) dopamine bursts; misses emit -PUNISH (-0.85).
 */
export class CorticalPongTask {
  constructor(nInput = 256, nOutput = 64, seed = 42) {
    this.id = 'pong';
    this.name = 'Cortical Pong Reflex Arena';
    this.nInput = nInput;
    this.nOutput = nOutput;
    this.rng = xorshift32(seed);
    this.inputBuf = new Float32Array(nInput);
    this.expectedBuf = new Float32Array(nOutput);
    this.hits = 0;
    this.misses = 0;
    this.rally = 0;
    this.bestRally = 0;
    this.lastEvent = 'TRACKING';
    this.resetBall(true);
    this.paddleY = 0.5;
    this.paddleH = 0.24;
    this.trail = [];
  }

  resetBall(initial = false) {
    this.ballX = initial ? 0.35 : 0.22;
    this.ballY = 0.18 + 0.64 * this.rng();
    const angle = (this.rng() - 0.5) * 0.85;
    const speed = 0.0145;
    this.ballVx = Math.cos(angle) * speed;
    this.ballVy = Math.sin(angle) * speed;
    if (Math.abs(this.ballVy) < 0.003) this.ballVy = 0.0045;
  }

  step(outputSpikesOrRates) {
    const half = Math.floor(this.nOutput / 2);
    let upAct = 0;
    let downAct = 0;
    if (outputSpikesOrRates) {
      for (let i = 0; i < half; i++) upAct += outputSpikesOrRates[i];
      for (let i = half; i < this.nOutput; i++) downAct += outputSpikesOrRates[i];
    }
    const prevErrAbs = Math.abs(this.ballY - this.paddleY);
    const diff = (downAct - upAct) / Math.max(1, half);
    const move = Math.max(-0.028, Math.min(0.028, diff * 0.16));
    this.paddleY = Math.max(this.paddleH * 0.5, Math.min(1.0 - this.paddleH * 0.5, this.paddleY + move));
    const postMoveErrAbs = Math.abs(this.ballY - this.paddleY);

    // Advance ball
    this.ballX += this.ballVx;
    this.ballY += this.ballVy;

    // Top / bottom elastic walls
    if (this.ballY <= 0.03) {
      this.ballY = 0.03;
      this.ballVy = Math.abs(this.ballVy);
    } else if (this.ballY >= 0.97) {
      this.ballY = 0.97;
      this.ballVy = -Math.abs(this.ballVy);
    }

    // Left reflecting wall
    if (this.ballX <= 0.04) {
      this.ballX = 0.04;
      this.ballVx = Math.abs(this.ballVx);
    }

    let phasicReward = 0.0;
    // Policy-invariant potential-based shaping Phi(s') - Phi(s) = |e_y(t)| - |e_y(t+1)| (Ng, Harada & Russell 1999)
    // Rewards paddle motion toward incoming ball elevation without punishing corrective actions from far states.
    const errY = this.ballY - this.paddleY;
    if (this.ballVx > 0) {
      const aligned = Math.abs(errY) < this.paddleH * 0.38;
      phasicReward += aligned ? 0.02 : (prevErrAbs - postMoveErrAbs) * 4.5;
    }

    // Right paddle plane at x = 0.92
    if (this.ballX >= 0.91) {
      if (Math.abs(this.ballY - this.paddleY) <= this.paddleH * 0.58) {
        this.ballX = 0.91;
        const offset = (this.ballY - this.paddleY) / (this.paddleH * 0.58);
        const speed = Math.min(0.021, Math.hypot(this.ballVx, this.ballVy) * 1.02);
        const bounceAngle = offset * 0.85;
        this.ballVx = -Math.cos(bounceAngle) * speed;
        this.ballVy = Math.sin(bounceAngle) * speed;
        this.hits++;
        this.rally++;
        if (this.rally > this.bestRally) this.bestRally = this.rally;
        phasicReward = 1.0; // Phasic dopamine burst on cortical intercept!
        this.lastEvent = '+REWARD INTERCEPT';
      } else if (this.ballX >= 0.97) {
        this.misses++;
        this.rally = 0;
        phasicReward = -0.85; // Phasic punishment dip on miss!
        this.lastEvent = '-PUNISH MISS';
        this.resetBall(false);
      }
    }

    this.trail.push([this.ballX, this.ballY]);
    if (this.trail.length > 26) this.trail.shift();

    // Teacher target signal (used only during supervised warmup or optional coaching):
    // If ballY < paddleY -> activate UP population [0, half); if ballY > paddleY -> activate DOWN [half, nOutput)
    this.expectedBuf.fill(0.08);
    if (errY < -0.025) {
      const mag = Math.min(0.95, 0.35 + Math.abs(errY) * 2.2);
      for (let i = 0; i < half; i++) this.expectedBuf[i] = mag;
    } else if (errY > 0.025) {
      const mag = Math.min(0.95, 0.35 + Math.abs(errY) * 2.2);
      for (let i = half; i < this.nOutput; i++) this.expectedBuf[i] = mag;
    }

    // Encode 256-channel sensory cortical receptive field
    this.inputBuf.fill(0);
    // [0..144): 12x12 Gaussian place-cell receptive field for (ballX, ballY)
    for (let gy = 0; gy < 12; gy++) {
      const cy = (gy + 0.5) / 12;
      for (let gx = 0; gx < 12; gx++) {
        const cx = (gx + 0.5) / 12;
        const d2 = (this.ballX - cx) ** 2 + (this.ballY - cy) ** 2;
        const idx = gy * 12 + gx;
        if (idx < this.nInput) this.inputBuf[idx] = Math.exp(-d2 / (2 * 0.095 * 0.095));
      }
    }
    // [144..176): Velocity direction & approach urgency tuning
    for (let k = 0; k < 32 && 144 + k < this.nInput; k++) {
      const prefAngle = (k / 32) * Math.PI * 2 - Math.PI;
      const vAngle = Math.atan2(this.ballVy, this.ballVx);
      const cosSim = Math.cos(vAngle - prefAngle);
      this.inputBuf[144 + k] = Math.max(0, cosSim) ** 2;
    }
    // [176..216): Proprioceptive paddle Y place cells
    for (let k = 0; k < 40 && 176 + k < this.nInput; k++) {
      const py = (k + 0.5) / 40;
      this.inputBuf[176 + k] = Math.exp(-((this.paddleY - py) ** 2) / (2 * 0.06 * 0.06));
    }
    // [216..256): Signed vertical retinal slip (ballY - paddleY) tuning curve!
    // Left half [216..236) tuned to ball ABOVE paddle (errY < 0 -> UP reflex)
    // Right half [236..256) tuned to ball BELOW paddle (errY > 0 -> DOWN reflex)
    for (let k = 0; k < 20 && 216 + k < this.nInput; k++) {
      const center = -0.04 - (k / 20) * 0.65;
      this.inputBuf[216 + k] = errY < 0 ? Math.exp(-((errY - center) ** 2) / (2 * 0.14 * 0.14)) : 0;
    }
    for (let k = 0; k < 20 && 236 + k < this.nInput; k++) {
      const center = 0.04 + (k / 20) * 0.65;
      this.inputBuf[236 + k] = errY > 0 ? Math.exp(-((errY - center) ** 2) / (2 * 0.14 * 0.14)) : 0;
    }

    return {
      input: this.inputBuf,
      expected: this.expectedBuf,
      rewardPulse: phasicReward,
      upAct,
      downAct,
    };
  }
}

/**
 * 3. Embodied 2D Chemotaxis / Foraging Reflex Arena:
 * Agent navigates a 2D field with nutrient beacons (+REWARD) and noxious hazards (-PUNISH)
 * using 4 motor subpopulations (N, S, W, E) driven by directional scent gradient receptors.
 */
export class ForagingArenaTask {
  constructor(nInput = 256, nOutput = 64, seed = 108) {
    this.id = 'forage';
    this.name = 'Embodied Foraging Arena';
    this.nInput = nInput;
    this.nOutput = nOutput;
    this.rng = xorshift32(seed);
    this.inputBuf = new Float32Array(nInput);
    this.expectedBuf = new Float32Array(nOutput);
    this.agentX = 0.5;
    this.agentY = 0.5;
    this.collected = 0;
    this.hazardsHit = 0;
    this.food = Array.from({ length: 3 }, () => [0.15 + 0.7 * this.rng(), 0.15 + 0.7 * this.rng()]);
    this.hazards = Array.from({ length: 2 }, () => [0.2 + 0.6 * this.rng(), 0.2 + 0.6 * this.rng()]);
    this.trail = [];
  }

  step(outputRates) {
    const q = Math.max(1, Math.floor(this.nOutput / 4));
    let nAct = 0, sAct = 0, wAct = 0, eAct = 0;
    if (outputRates) {
      for (let i = 0; i < q; i++) nAct += outputRates[i];
      for (let i = q; i < 2 * q; i++) sAct += outputRates[i];
      for (let i = 2 * q; i < 3 * q; i++) wAct += outputRates[i];
      for (let i = 3 * q; i < this.nOutput; i++) eAct += outputRates[i];
    }
    const vx = Math.max(-0.022, Math.min(0.022, ((eAct - wAct) / q) * 0.14));
    const vy = Math.max(-0.022, Math.min(0.022, ((sAct - nAct) / q) * 0.14));

    // Nearest nutrient beacon
    let bestFood = this.food[0];
    let bestDist = Infinity;
    let bestIdx = 0;
    for (let i = 0; i < this.food.length; i++) {
      const d = Math.hypot(this.food[i][0] - this.agentX, this.food[i][1] - this.agentY);
      if (d < bestDist) {
        bestDist = d;
        bestFood = this.food[i];
        bestIdx = i;
      }
    }

    const prevDist = bestDist;
    this.agentX = Math.max(0.05, Math.min(0.95, this.agentX + vx));
    this.agentY = Math.max(0.05, Math.min(0.95, this.agentY + vy));
    const newDist = Math.hypot(bestFood[0] - this.agentX, bestFood[1] - this.agentY);

    let phasicReward = (prevDist - newDist) * 1.8;
    if (newDist < 0.075) {
      this.collected++;
      phasicReward = 1.0;
      this.food[bestIdx] = [0.12 + 0.76 * this.rng(), 0.12 + 0.76 * this.rng()];
    }

    for (let h = 0; h < this.hazards.length; h++) {
      const hd = Math.hypot(this.hazards[h][0] - this.agentX, this.hazards[h][1] - this.agentY);
      if (hd < 0.07) {
        this.hazardsHit++;
        phasicReward = -0.9;
        this.hazards[h] = [0.15 + 0.7 * this.rng(), 0.15 + 0.7 * this.rng()];
      }
    }

    this.trail.push([this.agentX, this.agentY]);
    if (this.trail.length > 36) this.trail.shift();

    const dx = bestFood[0] - this.agentX;
    const dy = bestFood[1] - this.agentY;
    this.expectedBuf.fill(0.06);
    if (dy < -0.02) for (let i = 0; i < q; i++) this.expectedBuf[i] = 0.9;
    if (dy > 0.02) for (let i = q; i < 2 * q; i++) this.expectedBuf[i] = 0.9;
    if (dx < -0.02) for (let i = 2 * q; i < 3 * q; i++) this.expectedBuf[i] = 0.9;
    if (dx > 0.02) for (let i = 3 * q; i < this.nOutput; i++) this.expectedBuf[i] = 0.9;

    // 256-channel chemotactic & place-cell encoding
    this.inputBuf.fill(0);
    // [0..128): 64 food angular receptors + 64 hazard angular receptors
    const foodAngle = Math.atan2(dy, dx);
    const proximity = Math.exp(-bestDist * 2.2);
    for (let k = 0; k < 64 && k < this.nInput; k++) {
      const pref = (k / 64) * Math.PI * 2 - Math.PI;
      this.inputBuf[k] = Math.max(0, Math.cos(foodAngle - pref)) ** 2 * (0.35 + 0.65 * proximity);
    }
    let hazNear = this.hazards[0];
    let hazDist = Infinity;
    for (const hz of this.hazards) {
      const d = Math.hypot(hz[0] - this.agentX, hz[1] - this.agentY);
      if (d < hazDist) {
        hazDist = d;
        hazNear = hz;
      }
    }
    const hazAngle = Math.atan2(hazNear[1] - this.agentY, hazNear[0] - this.agentX);
    const hazProx = Math.exp(-hazDist * 3.5);
    for (let k = 0; k < 64 && 64 + k < this.nInput; k++) {
      const pref = (k / 64) * Math.PI * 2 - Math.PI;
      this.inputBuf[64 + k] = Math.max(0, Math.cos(hazAngle - pref)) ** 2 * hazProx;
    }
    // [128..256): 8x16 allocentric grid/place cells
    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 16; gx++) {
        const idx = 128 + gy * 16 + gx;
        if (idx < this.nInput) {
          const cx = (gx + 0.5) / 16;
          const cy = (gy + 0.5) / 8;
          const d2 = (this.agentX - cx) ** 2 + (this.agentY - cy) ** 2;
          this.inputBuf[idx] = Math.exp(-d2 / (2 * 0.11 * 0.11));
        }
      }
    }

    return {
      input: this.inputBuf,
      expected: this.expectedBuf,
      rewardPulse: phasicReward,
    };
  }
}

/**
 * 4. Compact Micro-MNIST Pattern Stream (< 64 KB quantized 16x16 digit corpus).
 */
export class MicroMnistTask {
  constructor(nInput = 256, nOutput = 64, holdTicks = 18) {
    this.id = 'mnist';
    this.name = 'Micro-MNIST Stream (320×16×16)';
    this.nInput = nInput;
    this.nOutput = nOutput;
    this.holdTicks = holdTicks;
    this.dataset = loadMicroMnist();
    this.cursor = 0;
    this.tickInSample = 0;
    this.inputBuf = new Float32Array(nInput);
    this.expectedBuf = new Float32Array(nOutput);
    this.classScores = new Float32Array(10);
    this.predictedClass = 0;
    this.correctHistory = [];
    this.rollingAccuracy = 0;
  }

  currentDigit() {
    return this.dataset.labels[this.cursor];
  }

  currentPixels() {
    return this.dataset.images.subarray(this.cursor * 256, (this.cursor + 1) * 256);
  }

  step(outputRates) {
    const label = this.dataset.labels[this.cursor];
    const pixels = this.currentPixels();

    this.inputBuf.fill(0);
    for (let i = 0; i < Math.min(256, this.nInput); i++) this.inputBuf[i] = pixels[i];

    const perClass = Math.max(1, Math.floor(this.nOutput / 10));
    this.expectedBuf.fill(0.04);
    const s0 = label * perClass;
    const s1 = Math.min(this.nOutput, s0 + perClass);
    for (let o = s0; o < s1; o++) this.expectedBuf[o] = 0.95;

    let bestC = 0;
    let bestVal = -1;
    for (let c = 0; c < 10; c++) {
      let sum = 0;
      const a0 = c * perClass;
      const a1 = Math.min(this.nOutput, a0 + perClass);
      for (let o = a0; o < a1; o++) sum += outputRates ? outputRates[o] : 0;
      const avg = sum / Math.max(1, a1 - a0);
      this.classScores[c] = avg;
      if (avg > bestVal) {
        bestVal = avg;
        bestC = c;
      }
    }
    this.predictedClass = bestC;

    let rewardPulse = 0.0;
    this.tickInSample++;
    if (this.tickInSample >= this.holdTicks) {
      const hit = bestC === label ? 1 : 0;
      this.correctHistory.push(hit);
      if (this.correctHistory.length > 60) this.correctHistory.shift();
      this.rollingAccuracy = this.correctHistory.reduce((a, b) => a + b, 0) / this.correctHistory.length;
      rewardPulse = hit ? 0.55 : -0.30;
      this.tickInSample = 0;
      this.cursor = (this.cursor + 1) % this.dataset.count;
    }

    return {
      input: this.inputBuf,
      expected: this.expectedBuf,
      rewardPulse,
      label,
      predictedClass: this.predictedClass,
      rollingAccuracy: this.rollingAccuracy,
    };
  }
}

/**
 * 5. Continuous Phase-Swept Sinusoid Waveform Task (mirrors native macOS `FunctionalDataset`).
 */
export class WaveformTask {
  constructor(nInput = 256, nOutput = 64) {
    this.id = 'wave';
    this.name = 'Phase-Shifted Sinusoid (Native ABNN)';
    this.nInput = nInput;
    this.nOutput = nOutput;
    this.passCtr = 0;
    this.sweepLen = 400;
    this.phase = 0;
    this.inputBuf = new Float32Array(nInput);
    this.expectedBuf = new Float32Array(nOutput);
  }

  step(outputRates) {
    this.phase = (4.0 * Math.PI * (this.passCtr % this.sweepLen)) / this.sweepLen;
    this.passCtr++;
    for (let i = 0; i < this.nInput; i++) {
      const x = i / this.nInput;
      this.inputBuf[i] = 0.5 * (Math.sin(2.0 * Math.PI * x + this.phase) + 1.0);
    }
    let mse = 0;
    for (let o = 0; o < this.nOutput; o++) {
      const x = o / this.nOutput;
      // Phase-shifted harmonic target wave
      const target = 0.5 * (Math.cos(2.0 * Math.PI * x + this.phase) + 1.0);
      this.expectedBuf[o] = target;
      if (outputRates) {
        const e = outputRates[o] - target;
        mse += e * e;
      }
    }
    mse /= Math.max(1, this.nOutput);
    const rewardPulse = outputRates ? Math.max(-0.5, Math.min(0.5, (0.14 - mse) * 2.5)) : 0.0;
    return {
      input: this.inputBuf,
      expected: this.expectedBuf,
      rewardPulse,
      mse,
    };
  }
}
