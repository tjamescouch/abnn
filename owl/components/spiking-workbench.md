# spiking-workbench

zero-backend github pages cortical bench instrument (`viewer/index.html`) rendering a 60 fps million-synapse cortical activity sheet, phosphor spike-raster scope, synaptic weight-matrix inspector, aria population controls, and live dopamine reward triggers.

## state

- active network and task configuration (neuron populations, synapse groups, membrane mode, stdp time constants, homeostatic target rate, and selected sensory task), shareable via url hash fragments [not-implemented: webgpu browser spiking workbench]
- active inspection view (`CORTICAL SHEET`, `SPIKE RASTER`, `WEIGHT MATRIX`, `ELIGIBILITY & DOPAMINE`), hovered or keyboard-focused neuron population or synapse group, and live dopamine reward trace history [not-implemented: webgpu browser spiking workbench]
- native macos `MTK::View` window and matlab `.m` animation / loss trace logs (`abnn_pass.m`, `loss.m`) in the desktop prototype

## capabilities

- open a native macos metal window (`AppDelegate`, `ViewDelegate`) that runs `BrainEngine` asynchronously and streams animated target-versus-output scatter frames and ema-loss histories to matlab scripts (`Logger`)
- render a 60 fps `1,000,000`-synapse 2d cortical activity sheet on webgpu showing real-time membrane potentials, travelling spike waves, and homeostatic threshold heatmaps [not-implemented: webgpu browser spiking workbench]
- render a calibrated `10 x 8` division phosphor spike-raster and firing-rate scope paired with an interactive synaptic weight-matrix and eligibility-trace inspector [not-implemented: webgpu browser spiking workbench]
- expose every neuron population (`[data-population]`) and projection group (`[data-synapse-group]`) as keyboard-focusable dom controls with full aria roles, labels, pressed states, and live telemetry readouts (`Hz`, `CV`, `mean w`, `|eTrace|`, `EMA loss`) [not-implemented: webgpu browser spiking workbench]
- provide live `+REWARD` and `-PUNISH` phasic dopamine buttons (plus keyboard shortcuts) that inject immediate scalar neuromodulatory pulses into the active eligibility trace field while plotting the decaying dopamine and `dWrew` trace [not-implemented: webgpu browser spiking workbench]

## interfaces

exposes:
- static zero-backend browser workbench at `viewer/index.html` running client-side via es modules and webgpu compute shaders (with a scaled cpu web-worker fallback when `navigator.gpu` is unavailable) [not-implemented: webgpu browser spiking workbench]
- macos desktop application target (`abnn.xcodeproj`) with save/load menu actions for `model.bnn`

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md) and [sensory-encoders-and-tasks](sensory-encoders-and-tasks.md)

## invariants

- gpu simulation dispatches and cpu fallback stepping never block pointer drawing, `+REWARD / -PUNISH` button actuation, or keyboard focus traversal on `[data-population]` and `[data-synapse-group]` controls [not-implemented: webgpu browser spiking workbench]
- what is drawn on the cortical sheet, spike raster, weight matrix, and reward trace reads directly from the active simulation buffers rather than synthetic decorative animations [not-implemented: webgpu browser spiking workbench]
