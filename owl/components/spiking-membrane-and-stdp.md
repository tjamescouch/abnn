# spiking-membrane-and-stdp

flat-buffer spiking neuron and plastic synapse engine executing symbolic `.sel` leaky-integrate-and-fire and izhikevich dynamics, stdp eligibility traces, and three-factor dopamine modulation on webgpu compute shaders.

## state

- flat `16`-byte packed synapse buffer (`1,000,000` records on WebGPU, `65,536` on CPU fallback: source index, destination index, clamped weight, excitatory/inhibitory sign) and per-synapse exponentially decaying eligibility trace buffer
- per-neuron spike timestamp, dendritic visit count, and per-output affine firing-rate calibration parameters (`gain`, `bias`)
- continuous membrane voltage, recovery variable, and adaptive homeostatic firing threshold vectors across excitatory and inhibitory neuron populations
- global tick clock, per-pass spike budget counter, phasic scalar dopamine reward register, and running reward baseline mean and variance

## capabilities

- express leaky-integrate-and-fire (LIF exact exponential Euler and analytical spike latency) and Izhikevich two-stage RK2 membrane equations, adaptive homeostatic threshold drift, pair-based STDP timing windows, eligibility decay, and variance-normalized three-factor dopamine updates symbolically in `sel/spiking.sel` and lower them to WebGPU WGSL and standalone JavaScript modules
- execute `1,000,000`-synapse `16`-byte packed synaptic traversal and membrane integration passes in `~0.18 ms/pass` on WebGPU across sparse spatial graphs (`1 / (d^2 + 1)` recurrent cortical connectivity plus dense afferent and readout projections) bounded by per-pass spike budgets and refractory windows
- compute timing-dependent pair STDP (exponential pre-before-post potentiation and post-before-pre depression with soft weight bounds), homeostatic threshold adaptation toward a target firing rate, output L2 decay, and baseline-normalized three-factor dopamine weight updates
- renormalize the global tick clock and per-neuron spike timestamps once the clock exceeds `4,000,000` ticks so unsigned timestamp differences never wrap
- serialize and restore binary flat-buffer network checkpoints (`model.bnn`) containing neuron count, synapse count, and `16`-byte packed synaptic records
- run the native macOS C++17 and Apple Metal Monte-Carlo traversal harness (`abnn/src/`) [deprecated: superseded by zero-backend .sel-to-WebGPU spiking arena]
- propagate spikes through per-synapse axonal conduction-delay ring buffers (`1..20 ms` integer millisecond transmission delays) so reproducible polychronous spike-timing groups emerge under STDP [not-implemented: axonal conduction-delay ring buffers for polychronous spike-timing group emergence on WebGPU]
- lower fixed-point `.sel` LIF and Izhikevich membrane and STDP update rules through `sel2rtl` into synthesizable block-RAM neuromorphic cores targeting Lattice ECP5 silicon [not-implemented: sel2rtl fixed-point LIF/Izhikevich neuromorphic core synthesis for ECP5 silicon]

## interfaces

exposes:
- compiled `.sel` membrane and plasticity evaluators (`viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`)
- WebGPU and Web Worker CPU flat-buffer simulation engines (`viewer/engine.mjs`, `viewer/worker.mjs`) and binary `model.bnn` checkpoint codec

depends on:
- `sel2metal` compiler toolchain (`scripts/lower_sel.mjs`) for re-lowering `sel/spiking.sel`
- browser WebGPU runtime or typed-array Web Worker fallback

## invariants

- every synaptic weight remains clamped within `[wMin, wMax]` and every single-step weight delta is bounded by its per-layer cap (`0.025` for output synapses, `0.015` for hidden synapses)
- output projections reserve dedicated pass spike capacity so hidden-layer bursts cannot starve readout firing during reward exploration
- `sel/spiking.sel` is the single mathematical source for both WebGPU browser shaders and reference evaluators
