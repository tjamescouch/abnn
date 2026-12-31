# ABNN — Million-Synapse Reward-Modulated & Apical-Broadcast Spiking Cortical Arena

> [!WARNING]
> **Experimental Research Instrument — Scientific Honesty Notice.** This repository pairs an archival C++17 + Apple Metal event-driven spiking neural network prototype (`abnn/src/`) with a zero-backend Selection Calculus (`.sel`) to WebGPU browser spiking cortical arena (`viewer/index.html`). All loss curves, firing-rate `CV` statistics, synaptic weight histograms, and dopamine/apical-broadcast credit traces read live flat simulation buffers; no biological equivalence or dense-backprop benchmark superiority claims are asserted.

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
   - **Single Mathematical Source (`sel/spiking.sel`):** Exact exponential-Euler LIF and two-stage RK2 Izhikevich membrane dynamics, adaptive homeostatic thresholds, feedforward PV blanket inhibition (`w - w_bal`), voltage-gated `e-prop` surrogate eligibility traces (Bellec et al., 2020), Schultz/AGREL surprise-modulated readout credit (Roelfsema & Ooyen, 2005), top-down apical dendritic broadcast plasticity, and legacy scalar three-factor pair-STDP are written once in Selection Calculus and lowered via `sel2metal` (`scripts/lower_sel.mjs`) into `viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`.
   - **Million-Synapse WebGPU Compute + Web-Worker CPU Fallback (`viewer/engine.mjs`, `viewer/worker.mjs`):** Executes `1,000,000` packed synapses across a `64 × 64` excitatory/inhibitory 2D cortical sheet at 60 FPS (`~0.6 ms/pass` on Apple M3 Ultra WebGPU with `max|Δw| < 1e-7` deterministic CPU parity via associative fixed-point `i32` somatic and apical accumulators), degrading automatically to a non-blocking `65,536`-synapse Web Worker when WebGPU is unavailable.
   - **Zero-Blob Sensory Encoders & Closed-Loop Tasks (`viewer/tasks.mjs`):**
     - **Cortical Pong Reflex Arena:** Closed-loop motor population spikes (`UP` / `DOWN`) steer the cortical paddle under policy-invariant potential-based progress shaping and phasic `+REWARD` / `−PUNISH` dopamine pulses.
     - **Interactive 2D Sensory Drawing Pad (`16 × 16`):** Live pointer drawing with Poisson rate coding and `.sel`-derived first-spike latency coding.
     - **Embodied 2D Foraging Arena:** Four-quadrant chemotactic steering toward nutrient beacons (`+REWARD`) and away from noxious hazards (`−PUNISH`).
     - **Micro-MNIST Pattern Stream (`viewer/micro-mnist.mjs`, `< 56 KB`):** Quantized 4-bit `320 × 16 × 16` balanced digit stream (strictly excluding the `56 MB` archival `abnn/datasets/mnist/*-ubyte` binaries from GitHub Pages).
     - **Phase-Shifted Sinusoid (`FunctionalDataset`):** Continuous waveform tracking benchmark from the native macOS engine.

2. **Native macOS C++17 & Apple Metal Prototype (`abnn/src/`, `abnn.xcodeproj`)**
   - Historical desktop archive implementing event-driven Monte-Carlo synaptic traversal (`abnn/src/core/kernels/brain.metal`), `OUT_CAP` output spike reservation, `4,000,000`-tick clock renormalization, `RateFilter` output smoothing, and binary `model.bnn` persistence.

---

## 2 · Selection Calculus (`.sel`) Mathematical Laws

Every membrane, surrogate-gradient, and synaptic update law lives in [`sel/spiking.sel`](sel/spiking.sel) and compiles through `sel2metal`'s C++20 SSA symbolic autodiff IR into both JavaScript and WebGPU WGSL.

### 2.1 Exact Exponential-Euler LIF & First-Spike Latency

```math
V_{\mathrm{sub}}(t + \Delta t) = V_\infty + \big(V(t) - V_\infty\big)\exp\!\left(-\frac{\Delta t}{\tau_m}\right), \qquad t_{\mathrm{lat}}(I) = \tau_m \ln\!\left(\frac{V_\infty - V_0}{\max(V_\infty - V_{\mathrm{th}},\,10^{-9})}\right), \quad V_\infty = V_{\mathrm{rest}} + R_m I
```

```sel
lif_v_sub(v, i_ext, dt, v_rest, r_m, tau_m) =
  v_inf + (v - v_inf) * exp((0.0 - dt) / tau_m)
  where v_inf = v_rest + r_m * i_ext

lif_spike_latency(v0, i_ext, v_rest, v_th, r_m, tau_m) =
  tau_m * log((v_inf - v0) / max(v_inf - v_th, 1e-9))
  where v_inf = v_rest + r_m * i_ext
```

### 2.2 Feedforward PV Blanket Inhibition & Voltage-Gated `e-prop` Eligibility

To preserve Dale's-law non-negative synaptic storage $w_{ij} \in [w_{\min}, w_{\max}]$ inside the 16-byte `SynapsePacked` layout while enabling signed opponent representations (required for non-monotone XOR and multi-class suppression), excitatory afferent and readout projections subtract feedforward PV blanket inhibition $w_{\mathrm{bal}}$, and accumulate voltage-gated surrogate eligibility traces:

```math
\tilde{w}_{ij} = w_{ij} - w_{\mathrm{bal}}, \qquad \psi_j(t) = S_j(t)\,\psi_{\max} + \big(1 - S_j(t)\big)\,\psi_{\max}\max\!\left(0,\;1 - \frac{\max(0,\,V_{\mathrm{th},j} - V_{\mathrm{sub},j})}{\Delta V_{\mathrm{surr}}}\right), \qquad e_{ij}(t) = \operatorname{clamp}\!\big((1 - k_{\tau_e})e_{ij}(t-1) + \psi_j(t)\epsilon_i(t),\,-e_{\max},\,+e_{\max}\big)
```

```sel
blanket_effective_w(w, w_bal, sign, use_blanket) =
  (sign > 0.0) * (use_blanket * (w - w_bal) + (1.0 - use_blanket) * w) +
  (sign <= 0.0) * (w * sign)

eprop_surrogate(v_sub, v_th, spike, psi_max, dv_surr) =
  spike * psi_max +
  (1.0 - spike) * (psi_max * max(0.0, 1.0 - max(0.0, v_th - v_sub) / max(dv_surr, 1e-6)))

eprop_etrace_step(trace, k_tau_e, psi_post, eps_pre, trace_max) =
  clamp_val(trace * (1.0 - k_tau_e) + psi_post * eps_pre, 0.0 - trace_max, trace_max)
```

### 2.3 Schultz/AGREL Surprise-Modulated Dopamine & Apical Dendritic Broadcast

Pure global scalar R-STDP ($\Delta w_{ij} = \eta R_{\mathrm{norm}} e_{ij}$) suffers $\Theta(N_{\mathrm{synapses}})$ gradient-estimator variance across hidden layers because every hidden neuron receives the same scalar regardless of its downstream readout projection. In `apical-eprop` mode, each readout neuron $o$ forms a signed local credit signal $L_o^{\mathrm{RL}}(t)$ gated by Schultz/AGREL confidence surprise $1 - \pi_{\mathrm{win}}(|a_o|)$ (or local readout error $L_o^{\mathrm{teach}}(t)$ when `teacherRate > 0`), and active `HID → OUT` synapses broadcast $L_h(t) = \sum_o (w_{ho} - w_{\mathrm{bal}}) L_o(t)$ top-down into associative fixed-point hidden apical accumulators:

```math
\pi_{\mathrm{win}}(a_o) = \frac{1}{1 + \exp(-0.8\,|a_o|)}, \qquad L_o^{\mathrm{RL}}(t) = \eta_{\mathrm{rew}}\,R(t)\,\Big(\mathbf{1}_{R>0}\max(0.05,\,1-\pi_{\mathrm{win}}) + \mathbf{1}_{R\le 0}\Big)\,\operatorname{dir}(a_o), \qquad L_h(t) = \sum_{o} (w_{ho} - w_{\mathrm{bal}})\,L_o(t)
```

```sel
agrel_surprise(act_trace, reward_eff) =
  (reward_eff > 0.0) * max(0.05, 1.0 - pi_win) + (reward_eff <= 0.0) * 1.0
  where pi_win = 1.0 / (1.0 + exp((0.0 - 0.8) * abs(act_trace)))

readout_rl_signal(act_trace, choice_dir, reward_eff, eta_rew) =
  eta_rew * reward_eff * agrel_surprise(act_trace, reward_eff) * choice_dir

apical_broadcast_dw(w, trace, psi_post, eps_pre, credit_rl, credit_teach, w_bal, eta_l2, is_out) =
  clamp_val(
    credit_rl * trace + credit_teach * psi_post * eps_pre - is_out * eta_l2 * (w - w_bal),
    0.0 - cap,
    cap
  )
  where cap = is_out * 0.025 + (1.0 - is_out) * 0.015
```

### 2.4 Spatial Credit-Assignment Benchmark (`scalar-stdp` vs `apical-eprop`)

| Benchmark (`CpuSpikingEngine` / `WebGpuSpikingEngine`) | Legacy Global Scalar R-STDP (`scalar-stdp`) | Apical Broadcast `e-prop` (`apical-eprop`) |
|---|---|---|
| **2-Layer Hidden-Only Spiking XOR** (`0` direct `IN→OUT` synapses, `teacherRate = 0` pure scalar dopamine `R ∈ {+1, -1}`, 5 seeds) | `50.0%` (coin-flip variance ceiling) | **`100.0%`** (`5/5` seeds, autonomous eval) |
| **10-Class Micro-MNIST Held-Out Unseen Digits** (train `[0..200)`, autonomous `teacherRate = 0` eval on unseen `[240..320)`) | `11.3%` (~10% random chance) | **`71.3%`** (`6.3×` unseen generalization) |
| **WebGPU WGSL vs CPU Deterministic Parity** (`1,000,000` packed 16-byte synapses on Apple M3 Ultra) | `max\|Δw\| = 5.96e-8` | **`max\|Δw\| = 2.98e-8`** (`0.61 ms/pass`) |

---

## 3 · Core Packed Buffer Layout

```c
struct SynapsePacked {   // 16 bytes (identical across Metal, WebGPU WGSL, and CPU ArrayBuffer)
    uint32_t src;
    uint32_t dst;
    float    w;          // clamped in [wMin, wMax] with per-layer |Δw| caps (0.025 out, 0.015 hid)
    float    pad;        // sign (+1.0 excitatory, -1.0 inhibitory) / flags
};
```

---

## 4 · Running & Verifying Locally

```bash
# Run analytical LIF/Izhikevich RK4, symbolic autodiff, STDP window, 100 ms delayed-reward,
# multi-layer hidden-only Spiking XOR & unseen Micro-MNIST credit-assignment, OWL/SEL->TeX check,
# and headless Chrome WebGPU-vs-CPU parity suites:
npm test

# Re-lower sel/spiking.sel via sel2metal (optional; compiled .mjs modules are committed):
SEL2METAL=/path/to/sel2metal npm run lower

# Serve the static browser workbench locally:
npx serve .
# Then open http://localhost:3000/viewer/
```

Canonical system architecture and behavioral specifications live in [`owl/product.md`](owl/product.md).

---

## 5 · License

[MIT](LICENSE). Archival macOS third-party headers (`metal-cpp` under Apache-2.0, `fkYAML` under MIT) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
