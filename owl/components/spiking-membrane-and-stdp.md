# spiking-membrane-and-stdp

flat-buffer spiking neuron and plastic synapse engine executing symbolic `.sel` leaky-integrate-and-fire and izhikevich dynamics, feedforward pv blanket inhibition, surrogate-gradient `e-prop` eligibility traces, and apical dendritic broadcast credit assignment on webgpu compute shaders.

## state

- flat `16`-byte packed synapse buffer (`1,000,000` records on WebGPU, `65,536` on CPU fallback: source index, destination index, clamped weight, excitatory/inhibitory sign) and per-synapse exponentially decaying eligibility trace buffer
- per-neuron spike timestamp, dendritic visit count, pre-synaptic EPSP trace, fast firing-rate estimate, voltage-gated surrogate sensitivity, associative fixed-point apical feedback accumulators, and per-output affine calibration parameters (`gain`, `bias`)
- continuous membrane voltage, recovery variable, and adaptive homeostatic firing threshold vectors across excitatory and inhibitory neuron populations
- global tick clock, per-pass spike budget counter, selectable credit-assignment mode (`apical-eprop` or `scalar-stdp`), phasic scalar dopamine reward register, and running reward baseline mean and variance

## capabilities

- express leaky-integrate-and-fire (LIF exact exponential Euler and analytical spike latency) and Izhikevich two-stage RK2 membrane equations, adaptive homeostatic threshold drift, feedforward PV blanket inhibition (`w - w_bal`), voltage-gated `e-prop` surrogate eligibility traces, Schultz/AGREL surprise-modulated readout credit, top-down apical dendritic broadcast updates, and legacy pair-based scalar three-factor STDP symbolically in `sel/spiking.sel` and lower them to WebGPU WGSL and standalone JavaScript modules
- execute `1,000,000`-synapse `16`-byte packed synaptic traversal, apical feedback broadcast, and membrane integration passes in under `1 ms/pass` on WebGPU across sparse spatial graphs (`1 / (d^2 + 1)` recurrent cortical connectivity plus optional direct afferent-readout and multi-layer hidden-readout projections) bounded by per-pass spike budgets and refractory windows
- broadcast signed readout learning signals (combining Schultz/AGREL surprise-gated phasic dopamine on competitive readout action traces with local `e-prop` readout error during supervised warmup) backward across active hidden-to-output synapses via associative fixed-point integer accumulation so multi-layer hidden representations converge without backpropagation-through-time
- renormalize the global tick clock and per-neuron spike timestamps once the clock exceeds `4,000,000` ticks so unsigned timestamp differences never wrap
- serialize and restore binary flat-buffer network checkpoints (`model.bnn`) containing neuron count, synapse count, and `16`-byte packed synaptic records
- run the native macOS C++17 and Apple Metal Monte-Carlo traversal harness (`abnn/src/`) [deprecated: superseded by zero-backend .sel-to-WebGPU spiking arena]
- propagate spikes through per-synapse axonal conduction-delay ring buffers (`1..20 ms` integer millisecond transmission delays) so reproducible polychronous spike-timing groups emerge under STDP [not-implemented: axonal conduction-delay ring buffers for polychronous spike-timing group emergence on WebGPU]
- lower fixed-point `.sel` LIF and Izhikevich membrane and STDP update rules through `sel2rtl` into synthesizable block-RAM neuromorphic cores targeting Lattice ECP5 silicon [not-implemented: sel2rtl fixed-point LIF/Izhikevich neuromorphic core synthesis for ECP5 silicon]

## interfaces

exposes:
- compiled `.sel` membrane, surrogate-gradient, and plasticity evaluators (`viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`)
- WebGPU and Web Worker CPU flat-buffer simulation engines (`viewer/engine.mjs`, `viewer/worker.mjs`) and binary `model.bnn` checkpoint codec

depends on:
- `sel2metal` compiler toolchain (`scripts/lower_sel.mjs`) for re-lowering `sel/spiking.sel`
- browser WebGPU runtime or typed-array Web Worker fallback

## invariants

- every synaptic weight remains clamped within `[wMin, wMax]` and every single-step weight delta is bounded by its per-layer cap (`0.025` for output synapses, `0.015` for hidden synapses), while feedforward PV blanket subtraction `w - w_bal` realizes signed effective excitation and inhibition without violating non-negative weight storage
- output projections reserve dedicated pass spike capacity so hidden-layer bursts cannot starve readout firing during reward exploration
- `sel/spiking.sel` is the single mathematical source for both WebGPU browser shaders and reference evaluators
