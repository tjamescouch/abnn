# abnn

reward-modulated and apical-broadcast spiking neural network platform lowered from selection calculus (`.sel`) to both million-synapse webgpu compute shaders and a synthesizable lattice ecp5 block-ram neuromorphic reflex core (`sel2rtl`), paired with closed-loop sensorimotor tasks and an archival macos metal prototype.

## components

- [spiking-membrane-and-stdp](components/spiking-membrane-and-stdp.md) - 16-byte packed webgpu synaptic buffers and 48-bit `DP16KD` block-ram ecp5 synapse storage, `.sel` lif and izhikevich dynamics, feedforward pv blanket inhibition, surrogate-gradient `e-prop` eligibility traces, and apical dendritic broadcast credit assignment
- [sensory-encoders-and-tasks](components/sensory-encoders-and-tasks.md) - poisson and first-spike latency encoders for 2d drawing pads, potential-shaped cortical pong, chemotactic foraging, waveforms, and streaming micro-mnist
- [spiking-workbench](components/spiking-workbench.md) - zero-backend cortical voltage sheet, phosphor spike-raster oscilloscope, synaptic weight inspector, live credit-rule selector, and phasic reward controls

## behaviors

- [reward-modulated-learning](behaviors/reward-modulated-learning.md) - encoding sensory spikes, integrating balanced membranes, broadcasting surprise-modulated readout credit to hidden apical dendrites, and updating packed weights
- [spike-and-plasticity-verification](behaviors/spike-and-plasticity-verification.md) - holding membrane integrators, autodiff derivatives, multi-layer xor and usb-hs packet-jitter credit assignment, webgpu parity, and `sel2rtl` lattice ecp5 rtl against exact laws, formal z3 proofs, `iverilog`, `owaveform`, and `ologic`

## constraints

see [constraints.md](constraints.md)
