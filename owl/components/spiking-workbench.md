# spiking-workbench

zero-backend github pages cortical bench instrument (`viewer/index.html`) rendering a 60 fps million-synapse cortical activity sheet, phosphor spike-raster scope, synaptic weight-matrix inspector, aria population controls, and live dopamine reward triggers.

## state

- active network and task configuration (neuron populations, synapse groups, membrane mode, stdp time constants, homeostatic target rate, compute backend toggle, and selected sensory task), shareable via url hash fragments
- active inspection view (`CORTICAL SHEET`, `WEIGHT MATRIX`, `ELIGIBILITY & DOPAMINE FIELD`), active oscilloscope channel (`SPIKE RASTER`, `DOPAMINE & dW_rew TRACE`, `READOUT RATES & EMA LOSS`), hovered or keyboard-focused neuron population or synapse group, and live dopamine reward trace history
- native macos `MTK::View` window and matlab `.m` animation / loss trace logs (`abnn_pass.m`, `loss.m`) in the desktop prototype

## capabilities

- open a native macos metal window (`AppDelegate`, `ViewDelegate`) that runs `BrainEngine` asynchronously and streams animated target-versus-output scatter frames and ema-loss histories to matlab scripts (`Logger`)
- render a 60 fps `1,000,000`-synapse 2d cortical activity sheet (`64 x 64` hidden sheet flanked by `16 x 16` afferent and `8 x 8` readout sheets) on webgpu showing real-time membrane potentials, travelling spike waves, and homeostatic threshold readouts
- render a calibrated `10 x 8` division phosphor spike-raster and firing-rate scope paired with an interactive synaptic weight-matrix and eligibility-trace histogram inspector
- expose every neuron population (`[data-population]`) and projection group (`[data-synapse-group]`) as keyboard-focusable dom controls with full aria roles, labels, pressed states, and live telemetry readouts (`Hz`, `CV`, `mean w`, `|eTrace|`, `EMA loss`)
- provide live `+REWARD` and `-PUNISH` phasic dopamine buttons (plus `[R]` and `[P]` keyboard shortcuts) that inject immediate scalar neuromodulatory pulses into the active eligibility trace field while plotting the decaying dopamine and `dWrew` trace

## interfaces

exposes:
- static zero-backend browser workbench at `viewer/index.html` (`viewer/app.mjs`, `viewer/plot.mjs`) running client-side via es modules and webgpu compute shaders, with an automatic scaled cpu web-worker fallback (`65,536` synapses) and manual `WebGPU / CPU` settings toggle
- macos desktop application target (`abnn.xcodeproj`) and browser settings modal with binary `model.bnn` checkpoint save/load actions

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md) and [sensory-encoders-and-tasks](sensory-encoders-and-tasks.md)

## invariants

- gpu simulation dispatches and cpu fallback stepping never block pointer drawing, `+REWARD / -PUNISH` button actuation, or keyboard focus traversal on `[data-population]` and `[data-synapse-group]` controls
- what is drawn on the cortical sheet, spike raster, weight matrix, and reward trace reads directly from the active simulation buffers rather than synthetic decorative animations
