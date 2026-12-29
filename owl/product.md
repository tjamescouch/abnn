# abnn

reward-modulated million-synapse spiking neural network arena lowered from selection calculus (`.sel`) to webgpu compute shaders, paired with closed-loop sensorimotor tasks and an archival macos metal prototype.

## components

- [spiking-membrane-and-stdp](components/spiking-membrane-and-stdp.md) - 16-byte packed synaptic buffers, `.sel` lif and izhikevich membrane dynamics, stdp eligibility traces, homeostatic thresholds, and three-factor dopamine modulation
- [sensory-encoders-and-tasks](components/sensory-encoders-and-tasks.md) - poisson and first-spike latency encoders for 2d drawing pads, cortical pong, chemotactic foraging, waveforms, and streaming micro-mnist
- [spiking-workbench](components/spiking-workbench.md) - zero-backend cortical voltage sheet, phosphor spike-raster oscilloscope, synaptic weight inspector, live population telemetry, and phasic reward controls

## behaviors

- [reward-modulated-learning](behaviors/reward-modulated-learning.md) - encoding sensory spikes, traversing packed synaptic buffers, decaying eligibility traces, and gating three-factor weight updates with teacher or dopamine signals
- [spike-and-plasticity-verification](behaviors/spike-and-plasticity-verification.md) - holding membrane dynamics, stdp windows, eligibility decay, and reward-gated convergence against analytical laws and deterministic cpu oracles

## constraints

see [constraints.md](constraints.md)
