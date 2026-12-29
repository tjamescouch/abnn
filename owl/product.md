# abnn

reward-modulated spiking neural network combining an event-driven c++17 and apple metal flat-buffer synaptic engine with a zero-backend `.sel`-to-webgpu browser spiking cortical arena.

## components

- [spiking-membrane-and-stdp](components/spiking-membrane-and-stdp.md) - flat-buffer event-driven and lif / izhikevich membrane dynamics, stdp eligibility traces, homeostatic plasticity, and three-factor dopamine modulation
- [sensory-encoders-and-tasks](components/sensory-encoders-and-tasks.md) - poisson and latency spike encoders for waveform stimuli, character tokenizers, 2d drawing pads, foraging / pong tasks, and streaming micro-mnist
- [spiking-workbench](components/spiking-workbench.md) - zero-backend github pages cortical activity sheet, phosphor spike-raster scope, synaptic weight inspector, and live `+reward / -punish` dopamine controls

## behaviors

- [reward-modulated-learning](behaviors/reward-modulated-learning.md) - encoding sensory spikes, traversing flat synaptic buffers, decaying eligibility traces, and gating three-factor weight updates with teacher or dopamine signals
- [spike-and-plasticity-verification](behaviors/spike-and-plasticity-verification.md) - holding membrane dynamics, stdp windows, eligibility decay, and reward-gated convergence against analytical laws and cpu reference simulations

## constraints

see [constraints.md](constraints.md)
