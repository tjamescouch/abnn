# constraints

## single source of spiking & plasticity dynamics

> write membrane differential equations (lif and izhikevich), homeostatic threshold adaptation, stdp timing kernels, eligibility trace decay, and three-factor dopamine update laws once in `sel/spiking.sel` for the browser workbench; compile them into committed standalone modules (`viewer/spiking.sel.mjs` and `viewer/spiking.wgsl.mjs`) rather than hand-duplicating shader math across javascript and wgsl.

- keep all neuron and synapse state in flat, contiguous, gpu-aligned typed buffers (`16`-byte `SynapsePacked` records and contiguous `Float32Array` / `Uint32Array` state vectors) with zero per-neuron heap objects or pointer chasing.

## zero-backend browser & asset budget

- run the entire web workbench (`viewer/index.html`) client-side from static files on github pages with zero runtime server, python backend, or build-step requirement at page load.
- never load or fetch the `56 mb` raw `abnn/datasets/mnist/*-ubyte` binary blobs in the browser; use procedural stimuli (2d drawing pad, waveforms, foraging/pong arenas) or quantized micro-mnist shards under `1 mb` total transfer.
- sustain `60 fps` cortical sheet and phosphor raster rendering at `1,000,000` synapses on webgpu-capable desktop gpus, and provide a responsive web-worker cpu fallback when webgpu is unavailable.

## native macos archive compatibility

- preserve the existing c++17 + `metal-cpp` macos source tree (`abnn/src/`, `abnn.xcodeproj`, `metal-cpp/`) as the native apple silicon event-driven reference prototype alongside the browser workbench.

## scientific honesty & accessibility

- present experimental loss, firing-rate `CV`, weight distributions, and reward-correlation metrics transparently without claiming unproven biological equivalence or production benchmark guarantees.
- maintain a high-contrast bench-instrument aesthetic (`#0a0a0a` ground, calibrated phosphor graticule, monospace telemetry) with keyboard-operable `[data-population]`, `[data-synapse-group]`, and `+REWARD / -PUNISH` aria controls.
- license all original code, `.sel` specifications, and documentation under mit (`LICENSE.txt`).
