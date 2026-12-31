# ABNN — Million-Synapse WebGPU Cortical Arena & `sel2rtl` Lattice ECP5 Spiking Reflex Core

> [!WARNING]
> **Experimental Research Instrument — Scientific Honesty Notice.** Built within **Thoughtscape** (`https://github.com/tjamescouch/thoughtscape`), this repository pairs an archival C++17 + Apple Metal spiking prototype (`abnn/src/`) with a zero-backend Selection Calculus (`.sel`) to WebGPU browser cortical arena (`viewer/index.html`) and a formally verified `Q2.14` fixed-point `sel2rtl` Lattice ECP5 neuromorphic reflex core (`sel/spiking_fixed.sel` → `rtl/abnn_reflex_core.v`). All loss curves, firing-rate `CV` statistics, synaptic weight histograms, VCD waveforms, and ECP5 place-and-route timing figures read directly from live simulation buffers and synthesis logs; no biological equivalence or dense-backprop benchmark superiority claims are asserted.

**[Open Live Browser Workbench (`tjamescouch.github.io/abnn`) →](https://tjamescouch.github.io/abnn/)**

<p align="center">
  <a href="https://tjamescouch.github.io/abnn/">
    <img src="viewer/hero.png" width="100%" alt="ABNN zero-backend browser workbench showing the 64x64 excitatory/inhibitory cortical voltage sheet, Cortical Pong reflex arena, and 64-channel phosphor spike-raster and dopamine oscilloscope">
  </a>
</p>

*Live headless-Chrome capture of `viewer/index.html`: 1,000,000 packed synapses across a `64 × 64` cortical voltage sheet (`IN 16×16` → `EXC/INH 64×64` → `OUT 8×8`), closed-loop Cortical Pong reflex arena, and `10 × 8` phosphor spike-raster & phasic dopamine oscilloscope.*

---

## 1 · Architecture

ABNN lowers Selection Calculus (`.sel`) spiking and apical-broadcast `e-prop` laws across three execution substrates:

1. **Zero-Backend `.sel`-to-WebGPU Browser Cortical Arena (`sel/spiking.sel` → `viewer/`)**
   - **Single Mathematical Source (`sel/spiking.sel`):** Exact exponential-Euler LIF and two-stage RK2 Izhikevich membrane dynamics, adaptive homeostatic thresholds, feedforward PV blanket inhibition (`w - w_bal`), voltage-gated `e-prop` surrogate eligibility traces (Bellec et al., 2020), Schultz/AGREL surprise-modulated readout credit (Roelfsema & Ooyen, 2005), top-down apical dendritic broadcast plasticity, and legacy scalar three-factor pair-STDP are written once in Selection Calculus and lowered via `sel2metal` (`scripts/lower_sel.mjs`) into `viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`.
   - **Million-Synapse WebGPU Compute + Web-Worker CPU Fallback (`viewer/engine.mjs`, `viewer/worker.mjs`):** Executes `1,000,000` packed synapses across a `64 × 64` excitatory/inhibitory 2D cortical sheet at 60 FPS (`~0.5 ms/pass` on Apple M3 Ultra WebGPU with `max|Δw| < 1e-7` deterministic CPU parity via associative fixed-point `i32` somatic and apical accumulators), degrading automatically to a non-blocking `65,536`-synapse Web Worker when WebGPU is unavailable.
   - **Zero-Blob Sensory Encoders & Closed-Loop Tasks (`viewer/tasks.mjs`):** Cortical Pong reflex arena, interactive `16 × 16` 2D drawing pad (Poisson rate + `.sel` first-spike latency coding), embodied 2D chemotactic foraging, `< 56 KB` 4-bit Micro-MNIST digit stream, and phase-shifted sinusoid tracking.

2. **Synthesizable `Q2.14` `.sel`-to-Verilog Lattice ECP5 Spiking Reflex & USB-HS Anomaly Core (`sel/spiking_fixed.sel` → `sel2rtl` → `rtl/`)**
   - **Z3-Proved Fixed-Point Kernels (`sel/spiking_fixed.sel`):** Multiplier-free (`0` DSP) shift-decay LIF integration and piecewise-linear shift-clamp `e-prop` surrogate derivatives (`rtl/abnn_lif_eprop_q14.v`), feedforward PV blanket inhibition and apical three-factor weight updates (`rtl/abnn_synapse_eprop_q14.v`), and piecewise-linear Schultz/AGREL surprise credit (`rtl/abnn_readout_credit_q14.v`) compile via `sel2rtl` (`scripts/lower_sel_rtl.py`) with `yosys + z3` SMT2 emitter-equivalence proofs and `z3` formal no-overflow proofs across the entire `Q2.14` input domain.
   - **Streaming `DP16KD` Block-RAM Reflex Controller (`rtl/abnn_reflex_core.v`):** Wraps the untouched `sel2rtl` datapaths in a deterministic pipelined `512 × 48`-bit `DP16KD` Block-RAM controller with `i32` somatic and apical broadcast accumulators targeting `iCESugar-Pro` (`LFE5U-25F`) and `Cynthion` (`LFE5U-12F`/`25F` 480 Mbps USB-HS microframe packet-timing anomaly reflex).

3. **Native macOS C++17 & Apple Metal Prototype (`abnn/src/`, `abnn.xcodeproj`)**
   - Historical desktop archive implementing event-driven Monte-Carlo synaptic traversal (`abnn/src/core/kernels/brain.metal`), `OUT_CAP` output spike reservation, `4,000,000`-tick clock renormalization, `RateFilter` output smoothing, and binary `model.bnn` persistence.

---

## 2 · Selection Calculus (`.sel`) Mathematical Laws

Every floating-point membrane, surrogate-gradient, and synaptic update law lives in [`sel/spiking.sel`](sel/spiking.sel) (`sel2metal` → JS + WGSL), while its `Q2.14` hardware fixed-point counterpart lives in [`sel/spiking_fixed.sel`](sel/spiking_fixed.sel) (`sel2rtl` → Verilog RTL).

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

To preserve Dale's-law non-negative synaptic storage $w_{ij} \in [w_{\min}, w_{\max}]$ inside the 16-byte `SynapsePacked` and 48-bit `DP16KD` layouts while enabling signed opponent representations (required for non-monotone XOR and multi-class suppression), excitatory afferent and readout projections subtract feedforward PV blanket inhibition $w_{\mathrm{bal}}$, and accumulate voltage-gated surrogate eligibility traces:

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

### 2.4 Multiplier-Free `Q2.14` Hardware LIF & Shift-Clamp `e-prop` (`sel/spiking_fixed.sel` → `sel2rtl`)

For Lattice ECP5 silicon (`signed [15:0]` `Q2.14` over $[-2.0, +2.0)$, $1\text{ LSB} = 2^{-14}$), two-sided clamps decompose into non-negative ReLU projections so no intermediate subtraction can reach $+2.0$ and wrap `i16`, while membrane leak ($\alpha_m = 2^{-3}$), input conductance ($g_m = 2^{-1}$), EPSP trace decay ($\alpha_{\mathrm{pre}} = 2^{-2}$), and triangular surrogate sensitivity ($\Delta V_{\mathrm{surr}} = 2^{-1}$) compile with **`0` `MULT18X18D` DSP blocks**:

```math
V_{\mathrm{sub}}(t) = \operatorname{clamp}_{[-0.75,\,1.125]}\!\Big((1 - 2^{-3})V(t-1) + 2^{-1}I_{\mathrm{syn}}(t)\Big), \qquad \psi_j(t) = \begin{cases}1, & S_j(t) = 1 \\ 0, & r_j(t) > 0 \\ 1 - 2\operatorname{clamp}_+\!\big(V_{\mathrm{th}} - V_{\mathrm{sub}}(t),\,0.5\big), & \text{otherwise}\end{cases}
```

```sel
clamp_pos_q14(x, hi) = hi - relu(hi - relu(x))

clamp_neg_pos_q14(x, neg_mag, pos_mag) =
  clamp_pos_q14(x, pos_mag) - clamp_pos_q14(0.0 - x, neg_mag)

lif_v_sub_q14(v, i_syn) =
  clamp_neg_pos_q14((v - 0.125 * v) + 0.5 * i_syn, 0.75, 1.125)

eprop_surrogate_q14(v_sub, v_th, is_ref, fired) =
  select(
    fired > 0.0,
    1.0,
    select(is_ref > 0.0, 0.0, 1.0 - (gap + gap))
  )
  where gap = clamp_pos_q14(v_th - v_sub, 0.5)
```

### 2.5 Spatial Credit-Assignment & Silicon Verification Benchmarks

| Benchmark | Legacy Global Scalar R-STDP (`scalar-stdp`) | Apical Broadcast `e-prop` (`apical-eprop`) |
|---|---|---|
| **2-Layer Hidden-Only Spiking XOR — Float/WebGPU** (`0` direct `IN→OUT` synapses, `teacherRate = 0`, pure dopamine) | `50.0%` (coin-flip variance ceiling) | **`100.0%`** (`5/5` seeds, autonomous eval) |
| **2-Layer Hidden-Only Spiking XOR — `Q2.14` Verilog RTL** (`4 → 10 → 2`, `60` `DP16KD` synapses, `iverilog` + `owaveform`) | `50.0%` (coin-flip variance ceiling) | **`95.0%` mean / `100.0%` (`4/5` seeds)** (**`0`-LSB** RTL parity) |
| **480 Mbps USB-HS Packet-Jitter Online Regime-Flip Adaptation** (`Q2.14` Verilog RTL mid-stream anomaly shift) | `50.0%` at regime shift | **`100.0%`** pre-shift → **`100.0%`** post-adaptation |
| **10-Class Micro-MNIST Held-Out Unseen Digits** (train `[0..160)`, autonomous `teacherRate = 0` eval on unseen `[240..300)`) | `10.0%` (~10% random chance) | **`63.3%–71.3%`** (`>6×` unseen generalization) |
| **WebGPU WGSL vs CPU Deterministic Parity** (`1,000,000` packed 16-byte synapses on Apple M3 Ultra) | `max\|Δw\| = 5.96e-8` | **`max\|Δw\| = 2.98e-8`** (`0.48 ms/pass`) |

### 2.6 Lattice ECP5 Place-and-Route & Deterministic Latency (`rtl/ecp5_pnr_report.json`)

Offline `yosys` (`synth_ecp5`) + `yowasp-nextpnr-ecp5` (`CABGA256`) synthesis and static timing for `rtl/abnn_reflex_core.v` (`512 × 48`-bit `DP16KD` synapse BRAM capacity, `16` neurons with `i32` somatic & apical accumulators, and `Z3`-proved `Q2.14` `sel2rtl` datapaths):

| Lattice ECP5 Resource / Timing Metric | Bare Core (`yosys synth_ecp5`) | Placed & Routed (`LFE5U-25F-6` `CABGA256`, `iCESugar-Pro`) | Placed & Routed (`CABGA256` Speed `-8`, `Cynthion` Grade) |
|---|---|---|---|
| **Logic (`LUT4` / `TRELLIS_COMB`)** | `6,624` `LUT4` (`257` in `0`-DSP LIF kernel) | `9,246 / 24,288` (`38.1%`, incl. 224-bit test harness) | `9,246 / 24,288` (`38.1%`) |
| **Registers (`TRELLIS_FF`)** | `3,283` | `3,505 / 24,288` (`14.4%`) | `3,505 / 24,288` (`14.4%`) |
| **Block RAM (`DP16KD`)** | `2` (`512 × 48`-bit synapse table) | **`2 / 56` (`3.6%`)** | **`2 / 56` (`3.6%`)** |
| **DSP Slices (`MULT18X18D`)** | `5` (`0` LIF, `2` synapse, `2` credit, `1` scale) | **`5 / 28` (`17.9%`)** | **`5 / 28` (`17.9%`)** |
| **Static Timing `Fmax`** | — | **`22.94 MHz`** median (`23.53 MHz` peak, 3 seeds) | **`30.26 MHz`** |
| **1 Spiking + `e-prop` Tick (`152` clocks, `60` synapses)** | `152` clocks | **`6.626 µs`** (`6,626 ns`) | **`5.023 µs`** (`5,023 ns`) |
| **1 Online Apical `e-prop` Learn Pass (`75` clocks)** | `75` clocks | **`3.269 µs`** (`3,269 ns`) | **`2.479 µs`** (`2,479 ns`) |
| **Streaming 1-Tick Inference + Online Learn (`227` clocks)** | `227` clocks | **`9.895 µs`** (`12.6×` inside `125 µs` USB-HS microframe) | **`7.502 µs`** (`16.7×` inside `125 µs` microframe) |
| **5-Tick Burst Inference + Online Learn (`835` clocks)** | `835` clocks | **`36.399 µs`** (`33.13 µs` inference + `3.27 µs` learn) | **`27.594 µs`** |

---

## 3 · Core Packed Buffer Layouts

```c
// Browser WebGPU / CPU / Metal flat 16-byte synapse record:
struct SynapsePacked {
    uint32_t src;
    uint32_t dst;
    float    w;          // clamped in [0.001, 1.0] with per-layer |Δw| caps (0.025 out, 0.015 hid)
    float    pad;        // sign (+1.0 excitatory, -1.0 inhibitory) / flags
};

// Lattice ECP5 DP16KD 48-bit synchronous Block-RAM synapse word (rtl/abnn_reflex_core.v):
// { 2'b00, sign_inh, is_out, 4'b0000, dst[3:0], src[3:0], w_q14[15:0], etrace_q14[15:0] }
```

---

## 4 · Running & Verifying Locally

```bash
# Run all 20 suites: analytical LIF/Izhikevich RK4, symbolic autodiff, STDP window,
# 100 ms delayed-reward, 2-layer hidden-only Spiking XOR & unseen Micro-MNIST,
# Dual-Oracle sel2rtl + Icarus Verilog + owaveform (VCD & kernel) + ologic RTL parity,
# OWL/SEL->TeX verification, and headless Chrome WebGPU-vs-CPU parity:
npm test

# Re-lower sel/spiking.sel -> JS + WGSL via sel2metal:
SEL2METAL=/path/to/sel2metal npm run lower

# Re-lower sel/spiking_fixed.sel -> Q2.14 Verilog RTL + Z3 formal proofs via sel2rtl:
SEL2RTL=/path/to/sel2rtl npm run lower:rtl

# Run offline Lattice ECP5 synthesis & multi-seed nextpnr-ecp5 static timing:
npm run synth:ecp5

# Serve the static browser workbench locally:
npx serve .
```

Canonical system architecture and behavioral specifications live in [`owl/product.md`](owl/product.md).

---

## 5 · License

[MIT](LICENSE). Archival macOS third-party headers (`metal-cpp` under Apache-2.0, `fkYAML` under MIT) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
