# ABNN — Million-Synapse Reward-Modulated Spiking Cortical Arena

> [!WARNING]
> **Experimental Research Instrument — Scientific Honesty Notice.** This repository pairs an archival C++17 + Apple Metal event-driven spiking neural network prototype (`abnn/src/`) with a zero-backend Selection Calculus (`.sel`) to WebGPU browser spiking cortical arena (`viewer/index.html`). All loss curves, firing-rate `CV` statistics, synaptic weight histograms, and three-factor dopamine traces read live flat simulation buffers; no biological equivalence or production benchmark claims are asserted.

**[Open Live Browser Workbench (`tjamescouch.github.io/abnn`) →](https://tjamescouch.github.io/abnn/)**

<p align="center">
  <a href="https://tjamescouch.github.io/abnn/">
    <img src="viewer/hero.png" width="100%" alt="ABNN zero-backend browser workbench showing the 64x64 excitatory/inhibitory cortical voltage sheet, Cortical Pong reflex arena, and 64-channel phosphor spike-raster and dopamine oscilloscope">
  </a>
</p>

*Live headless-Chrome capture of `viewer/index.html`: 1,000,000 packed synapses across a `64 × 64` cortical voltage sheet (`IN 16×16` → `EXC/INH 64×64` → `OUT 8×8`), closed-loop Cortical Pong reflex arena, and `10 × 8` phosphor spike-raster & phasic dopamine oscilloscope.*

---

## 1 · Architecture

ABNN combines two flat-buffer GPU execution targets sharing the same `16`-byte packed `SynapsePacked` data model (`src`, `dst`, `w`, `pad`):

1. **Zero-Backend `.sel`-to-WebGPU Browser Cortical Arena (`sel/spiking.sel` → `viewer/`)**
   - **Single Mathematical Source (`sel/spiking.sel`):** Leaky Integrate-and-Fire (LIF exact exponential Euler + analytical spike latency), Izhikevich two-stage RK2 membrane & recovery dynamics, adaptive homeostatic threshold drift, pair-based `Δt`-STDP with soft weight bounds, discrete exponential eligibility trace (`eTrace`) decay, and variance-normalized three-factor phasic dopamine updates (`Δw = η · R_norm · eTrace`) are written once in Selection Calculus and lowered via `sel2metal` (`scripts/lower_sel.mjs`) into `viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`.
   - **Million-Synapse WebGPU Compute + Web-Worker CPU Fallback (`viewer/engine.mjs`, `viewer/worker.mjs`):** Scales to `1,000,000` packed synapses across a `64 × 64` excitatory/inhibitory 2D cortical sheet (`1/(d² + 1)` spatial recurrent connectivity + dense afferent/readout projections) at 60 FPS on WebGPU, degrading automatically to a non-blocking `65,536`-synapse `Float32Array` Web Worker when WebGPU is unavailable (with a manual `WebGPU / CPU` toggle and binary `model.bnn` save/load in **SETTINGS**).
   - **Zero-Blob Sensory Encoders & Closed-Loop Tasks (`viewer/tasks.mjs`):**
     - **Cortical Pong Reflex Arena:** Closed-loop motor population spikes (`UP` / `DOWN`) steer the cortical paddle and trigger phasic `+REWARD` / `−PUNISH` dopamine pulses on ball intercepts and misses.
     - **Interactive 2D Sensory Drawing Pad (`16 × 16`):** Live pointer drawing with Poisson rate coding and `.sel`-derived first-spike latency coding.
     - **Embodied 2D Foraging Arena:** Four-quadrant chemotactic steering toward nutrient beacons (`+REWARD`) and away from noxious hazards (`−PUNISH`).
     - **Micro-MNIST Pattern Stream (`viewer/micro-mnist.mjs`, `< 56 KB`):** Quantized 4-bit `320 × 16 × 16` balanced digit stream (strictly excluding the `56 MB` archival `abnn/datasets/mnist/*-ubyte` binaries from GitHub Pages).
     - **Phase-Shifted Sinusoid (`FunctionalDataset`):** Continuous waveform tracking benchmark from the native macOS engine.
   - **Calibrated Monochrome Bench Instrument (`viewer/index.html`):** `#0a0a0a` ground, `64 × 64` cortical voltage sheet, `10 × 8` division phosphor spike-raster & dopamine oscilloscope, synaptic weight & eligibility matrix histograms, live **`+REWARD`** (`[R]`) and **`−PUNISH`** (`[P]`) neuromodulator buttons, shareable URL hash state, and keyboard-accessible `[data-population]` / `[data-synapse-group]` ARIA controls.

2. **Native macOS C++17 & Apple Metal Prototype (`abnn/src/`, `abnn.xcodeproj`)**
   - Event-driven Monte-Carlo synaptic traversal (`abnn/src/core/kernels/brain.metal`), `OUT_CAP` output spike reservation, `4,000,000`-tick clock renormalization, `RateFilter` output smoothing, and binary `model.bnn` persistence on Apple Silicon GPUs.

---

## 2 · Core Packed Buffer Layout

```c
struct SynapsePacked {   // 16 bytes (identical across Metal, WebGPU WGSL, and CPU ArrayBuffer)
    uint32_t src;
    uint32_t dst;
    float    w;          // clamped in [wMin, wMax] with per-layer |Δw| caps (0.025 out, 0.015 hid)
    float    pad;        // sign (+1.0 excitatory, -1.0 inhibitory) / flags
};
```

---

## 3 · Running & Verifying Locally

```bash
# Run analytical LIF/Izhikevich RK4, STDP window, delayed-reward credit-assignment,
# OWL specification link check, and headless Chrome WebGPU-vs-CPU parity suites:
npm test

# Re-lower sel/spiking.sel via sel2metal (optional; compiled .mjs modules are committed):
SEL2METAL=/path/to/sel2metal npm run lower

# Serve the static browser workbench locally:
npx serve .
# Then open http://localhost:3000/viewer/
```

Canonical system architecture and behavioral specifications live in [`owl/product.md`](owl/product.md).

---

## 4 · License

[MIT](LICENSE). Archival macOS third-party headers (`metal-cpp` under Apache-2.0, `fkYAML` under MIT) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
