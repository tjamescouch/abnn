# spiking-workbench

zero-backend cortical bench instrument (`viewer/index.html`) rendering a 60 fps million-synapse cortical voltage sheet, phosphor spike-raster oscilloscope, synaptic weight inspector, live credit-assignment selector, and phasic dopamine triggers.

## state

- active network and task configuration (neuron populations, synapse groups, membrane mode, spatial credit-assignment mode `apical-eprop` or `scalar-stdp`, STDP time constants, homeostatic target rate, compute backend override, and selected sensory task), persisted in shareable URL hash fragments
- active spatial view (`CORTICAL SHEET`, `WEIGHT MATRIX`, `ELIGIBILITY & DOPAMINE FIELD`), active oscilloscope trace (`SPIKE RASTER`, `DOPAMINE & dW_rew TRACE`, `READOUT RATES & EMA LOSS`), focused population or synapse group, frame-paced telemetry counters, and phasic dopamine trace history

## capabilities

- render a `60 FPS` `1,000,000`-synapse `2`D cortical activity sheet (`64 x 64` excitatory/inhibitory hidden sheet flanked by `16 x 16` afferent and `8 x 8` readout sheets) on WebGPU showing live membrane potentials, travelling spike waves, and homeostatic thresholds
- render a calibrated `10 x 8`-division phosphor spike-raster and dopamine oscilloscope paired with an interactive synaptic weight-matrix and eligibility-trace histogram inspector
- switch live between Apical Broadcast `e-prop` and legacy Scalar 3-Factor R-STDP credit assignment while updating per-population and per-projection DOM telemetry (`Hz`, `CV`, mean weight, mean eligibility magnitude, pass timing, and `EMA` loss) with full keyboard focus and ARIA roles (`[data-population]`, `[data-synapse-group]`)
- trigger immediate phasic `+REWARD` (`[R]`) and `-PUNISH` (`[P]`) scalar neuromodulatory pulses into the active eligibility trace field while plotting the decaying dopamine and weight-update trace
- export and import binary `model.bnn` flat-buffer checkpoints and switch cleanly between WebGPU (`1,000,000` synapses) and Web Worker CPU fallback (`65,536` synapses) in Settings
- open the archival macOS `MTK::View` window and stream `.m` MATLAB scatter/loss scripts (`abnn.xcodeproj`) [deprecated: superseded by zero-backend .sel-to-WebGPU spiking arena]

## interfaces

exposes:
- static zero-backend browser workbench at `viewer/index.html` (`viewer/app.mjs`, `viewer/plot.mjs`) deployable directly to GitHub Pages
- Settings modal for `WebGPU / CPU` backend selection and binary `model.bnn` checkpoint save and load

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md)
- [sensory-encoders-and-tasks](sensory-encoders-and-tasks.md)

## invariants

- GPU compute dispatches and CPU worker stepping never block pointer drawing, `+REWARD / -PUNISH` actuation, or keyboard focus traversal across population and synapse-group controls
- every trace on the cortical sheet, spike raster, weight matrix, reward oscilloscope, and population ledger reads directly from live simulation buffers rather than decorative synthetic animations
