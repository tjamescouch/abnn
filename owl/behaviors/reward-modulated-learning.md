# reward-modulated-learning

end-to-end sensorimotor and neuromodulatory loop connecting sensory spike encoding, blanket-inhibited membrane integration, surrogate-gradient eligibility tagging, surprise-modulated readout credit, and apical dendritic broadcast plasticity.

## flow

1. [sensory-encoders-and-tasks](../components/sensory-encoders-and-tasks.md) samples the next stimulus frame (`2`D pad stroke, Cortical Pong ball/paddle state, `2`D foraging beacon field, sinusoid waveform, or micro-MNIST digit) and encodes afferent spikes into the input neuron slice.
2. [spiking-membrane-and-stdp](../components/spiking-membrane-and-stdp.md) integrates LIF or Izhikevich membranes across WebGPU (`< 1 ms/pass` at `1,000,000` synapses) or the CPU worker, enforcing refractory windows, reserving `OUT_CAP` readout spike capacity, adapting recurrent cortical homeostatic thresholds, and evaluating voltage-gated surrogate sensitivity `psi_j(t)` and pre-synaptic EPSP traces `eps_i(t)`.
3. readout spikes update competitive post-synaptic action-innovation traces `a_o(t)` and combine filtered firing rates with task feedback and user-triggered `+REWARD / -PUNISH` pulses in [spiking-workbench](../components/spiking-workbench.md).
4. in `apical-eprop` mode, each readout neuron computes a signed local learning signal combining Schultz/AGREL surprise-modulated phasic dopamine (`1 - pi_win` on positive reward, full reversal on punishment) with local `e-prop` readout error when `teacherRate > 0`, and active hidden-to-output synapses broadcast `(w_ho - w_bal) * L_o` backward into associative fixed-point hidden apical feedback accumulators.
5. synaptic traversal delivers blanket-inhibited currents (`w - w_bal` on excitatory afferent and readout projections), updates forward `e-prop` eligibility traces (or pair-STDP traces in legacy `scalar-stdp` mode), clamps single-step deltas (`0.025` output, `0.015` hidden) and `[wMin, wMax]`, and streams live cortical voltages, spike rasters, weight histograms, and telemetry to the workbench.

## failure modes

- runaway readout bursting during high-exploration reward passes: if readout spikes exceed `150` per readout neuron in a pass, the engine immediately damps exploration gain by `0.85x` (floored at `0.30`) to prevent epileptic saturation.
- reward-driven loss divergence (`baselineEMA > 1.15 * bestEmaLoss`): the reward gain guard-rail throttles neuromodulatory gain to `25%` for a cooldown window before restoring full gain.
- unsigned 32-bit clock wraparound over long sessions: clock renormalization shifts all neuron spike timestamps down by the current clock base and resets visit counters once `clock > 4,000,000`.
- browser lacks WebGPU (`navigator.gpu` absent or adapter request denied): [spiking-workbench](../components/spiking-workbench.md) degrades cleanly to the deterministic Web Worker CPU flat-buffer stepper at `65,536` synapses and displays an explicit compute-backend badge.
