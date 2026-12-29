# reward-modulated-learning

end-to-end sensorimotor and neuromodulatory loop connecting sensory spike encoding, 16-byte flat-buffer synaptic traversal, stdp eligibility tagging, homeostatic stabilization, and phasic dopamine gating.

## flow

1. [sensory-encoders-and-tasks](../components/sensory-encoders-and-tasks.md) samples the next stimulus frame (`2`D pad stroke, Cortical Pong ball/paddle state, `2`D foraging beacon field, sinusoid waveform, or micro-MNIST digit) and encodes afferent spikes into the input neuron slice.
2. during supervised warmup passes (`teacherRate >= 0.4`), the engine injects probabilistic teacher spikes into target readout neurons and anneals `teacherRate` monotonically toward `0.05` once variance and batch gates are satisfied.
3. [spiking-membrane-and-stdp](../components/spiking-membrane-and-stdp.md) executes the parallel `16`-byte synaptic traversal and LIF or Izhikevich membrane integration pass on WebGPU (`~0.18 ms/pass` at `1,000,000` synapses) or the CPU worker, enforcing refractory windows and reserving readout spike capacity.
4. co-active pre- and post-synaptic spikes increment per-synapse eligibility traces, apply pair-based STDP (`dt = t_post - t_pre`), and adapt homeostatic firing thresholds toward the target rate set-point.
5. readout spikes are filtered into smoothed firing rates to steer closed-loop arena actions or evaluate task targets—and combine with user-triggered `+REWARD / -PUNISH` pulses in [spiking-workbench](../components/spiking-workbench.md)—to produce a baseline-centered scalar dopamine signal.
6. the three-factor plasticity rule multiplies each decaying eligibility trace by the variance-normalized dopamine signal, clamps single-step deltas and `[wMin, wMax]`, and streams live cortical voltages, spike rasters, weight histograms, and frame-paced population telemetry to the workbench.

## failure modes

- runaway readout bursting during high-exploration reward passes: if readout spikes exceed `150` per readout neuron in a pass, the engine immediately damps exploration gain by `0.85x` (floored at `0.30`) to prevent epileptic saturation.
- reward-driven loss divergence (`baselineEMA > 1.15 * bestEmaLoss`): the reward gain guard-rail throttles neuromodulatory gain to `25%` for a cooldown window before restoring full gain.
- unsigned 32-bit clock wraparound over long sessions: clock renormalization shifts all neuron spike timestamps down by the current clock base and resets visit counters once `clock > 4,000,000`.
- browser lacks WebGPU (`navigator.gpu` absent or adapter request denied): [spiking-workbench](../components/spiking-workbench.md) degrades cleanly to the deterministic Web Worker CPU flat-buffer stepper at `65,536` synapses and displays an explicit compute-backend badge.
