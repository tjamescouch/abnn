# constraints

global mathematical-source, flat-buffer, asset-budget, and accessibility invariants for abnn.

## single source of spiking and plasticity dynamics

> write membrane differential equations (lif and izhikevich), homeostatic threshold adaptation, stdp timing kernels, feedforward pv blanket inhibition, voltage-gated `e-prop` surrogate eligibility traces, and apical dendritic broadcast credit laws once in `sel/spiking.sel`; compile them into committed standalone modules (`viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`) rather than hand-duplicating shader math across javascript and wgsl.

- precede every fenced `.sel` block in `README.md` and `owl/` directly with its rendered `math` TeX equation block:

```math
\Delta w_{ij}(t) = \operatorname{clamp}\!\Big(L_j^{\mathrm{RL}}(t)\,e_{ij}(t) + L_j^{\mathrm{teach}}(t)\,\psi_j(t)\,\epsilon_i(t) - \mathbf{1}_{\mathrm{out}}\,\eta_{L_2}(w_{ij} - w_{\mathrm{bal}}),\;-\Delta_{\max},\;+\Delta_{\max}\Big)
```

```sel
apical_broadcast_dw(w, trace, psi_post, eps_pre, credit_rl, credit_teach, w_bal, eta_l2, is_out) =
  clamp_val(
    credit_rl * trace + credit_teach * psi_post * eps_pre - is_out * eta_l2 * (w - w_bal),
    0.0 - cap,
    cap
  )
  where cap = is_out * 0.025 + (1.0 - is_out) * 0.015
```

- store all neuron and synapse state in flat, contiguous, GPU-aligned typed buffers (`16`-byte packed synapse records of `uint32 src`, `uint32 dst`, `float32 weight`, `float32 sign/flags` plus contiguous `Float32Array`, `Int32Array`, and `Uint32Array` state vectors) with zero per-neuron heap objects or pointer chasing

## zero-backend browser and asset budget

- run the entire web workbench (`viewer/index.html`) client-side from static files on GitHub Pages with zero runtime server, Python backend, or build-step requirement at page load
- never load or fetch the `56 MB` raw `abnn/datasets/mnist/*-ubyte` binary blobs in the browser; use procedural stimuli (`2`D drawing pad, waveforms, foraging and pong arenas) or quantized micro-MNIST shards under `64 KB` (`< 1 MB` total Pages bundle)
- execute `1,000,000`-synapse `16`-byte WebGPU compute passes in under `1 ms/pass` (`60 FPS` cortical sheet and phosphor raster rendering) on WebGPU-capable desktop GPUs, and provide an automatic `65,536`-synapse Web Worker CPU fallback when WebGPU is unavailable

## archival macos metal prototype

- retain the legacy C++17 and `metal-cpp` macOS source tree (`abnn/src/`, `abnn.xcodeproj`, `metal-cpp/`) only as a historical desktop archive rather than extending new features on it

## scientific honesty and accessibility

- present experimental loss, firing-rate `CV`, weight distributions, and reward-correlation metrics transparently from live simulation buffers without claiming unproven biological equivalence
- maintain a high-contrast bench-instrument aesthetic (`#0a0a0a` ground, calibrated phosphor graticule, monospace telemetry) with keyboard-operable population, synapse-group, credit-rule, and `+REWARD / -PUNISH` ARIA controls
- license all original code, `.sel` specifications, and documentation under MIT (`LICENSE`) while preserving third-party notices (`THIRD_PARTY_NOTICES.md`)
