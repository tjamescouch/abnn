# spiking-membrane-and-stdp

flat-buffer spiking neuron and plastic synapse engine pairing an event-driven c++17 and apple metal monte-carlo kernel with symbolic `.sel` leaky-integrate-and-fire and izhikevich dynamics lowered to webgpu wgsl compute shaders.

## state

- flat 16-byte packed synapse array (`src`, `dst`, `w`, `pad`) and per-synapse exponentially decaying eligibility trace buffer (`eTrace`)
- per-neuron spike timestamp (`lastFired`), dendritic visit count (`lastVisited`), and per-output affine calibration parameters (`gain`, `bias`)
- continuous membrane voltage, recovery variable, and adaptive homeostatic firing threshold buffers across excitatory and inhibitory neuron populations [not-implemented: webgpu browser spiking workbench]
- global atomic tick clock, per-pass spike budget counter, scalar reward register, and running reward baseline mean and variance (`rBar`, `rVar`)

## capabilities

- traverse sparse directed synaptic graphs (`1/(d^2 + 1)` spatial hidden connectivity plus dense input-to-output projections) via parallel event-driven monte-carlo gpu passes bounded by an atomic per-pass spike budget and refractory window
- compute timing-dependent pair stdp (`+aLTP * exp(-dt / tau_pre) * (1 - w)` for pre-before-post and `-aLTD * exp(dt / tau_vis) * w` for post-before-pre), homeostatic rate drift toward a target firing set-point, output l2 decay, and variance-normalized three-factor reward updates (`eta * ((R - rBar) / sqrt(rVar + eps)) * trace`)
- renormalize the global tick clock and per-neuron spike timestamps once the clock exceeds `4,000,000` ticks so unsigned timestamp differences never wrap
- serialize and restore binary flat-buffer network checkpoints (`model.bnn`) containing neuron count, synapse count, and packed synaptic records
- express leaky-integrate-and-fire (lif) and izhikevich membrane differential equations, adaptive homeostatic threshold dynamics, synaptic eligibility decay, and scalar dopamine modulation symbolically in `sel/spiking.sel` and lower them to both webgpu wgsl compute shaders (`viewer/spiking.wgsl.mjs`) and c++17 / metal kernels [not-implemented: webgpu browser spiking workbench]

## interfaces

exposes:
- c++17 host engine (`Brain`, `BrainEngine`) and apple metal compute kernels (`monte_carlo_traversal`, `renormalise_clock_and_times` in `abnn/src/core/kernels/brain.metal`)
- compiled `.sel` membrane and plasticity modules (`viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`) for browser webgpu execution [not-implemented: webgpu browser spiking workbench]

depends on:
- apple metal (`metal-cpp`) on macos for native flat-buffer compute passes
- `sel2metal` compiler toolchain and browser webgpu / cpu fallback runtime for `.sel`-derived wgsl shaders [not-implemented: webgpu browser spiking workbench]

## invariants

- every synaptic weight remains clamped within `[wMin, wMax]` and every single-step weight delta is bounded by its per-layer cap (`0.025` for output synapses, `0.015` for hidden synapses)
- output synapses reserve `OUT_CAP` spikes from the shared pass budget so hidden-layer bursts cannot starve output firing during reward exploration
- `.sel` membrane and three-factor stdp laws are the single mathematical source for both wgsl browser shaders and reference evaluators once compiled [not-implemented: webgpu browser spiking workbench]
