# reward-modulated-learning

end-to-end sensorimotor and neuromodulatory loop connecting sensory spike encoding, sparse synaptic traversal, stdp eligibility tagging, homeostatic stabilization, and scalar reward or teacher gating.

## flow

1. [sensory-encoders-and-tasks](../components/sensory-encoders-and-tasks.md) samples the next stimulus frame (waveform, character token, 2d pad stroke, foraging/pong observation, or micro-mnist digit) and encodes afferent spikes into the input neuron slice.
2. during supervised warmup passes (`teacherRate >= 0.4`), the engine injects probabilistic teacher spikes into target output neurons and anneals `teacherRate` monotonically toward `TEACHER_RATE_FLOOR` (`0.05`) once variance and minimum batch gates are satisfied.
3. [spiking-membrane-and-stdp](../components/spiking-membrane-and-stdp.md) executes the parallel synaptic traversal and membrane integration pass on metal or webgpu, enforcing refractory windows and the global spike budget while reserving `OUT_CAP` for output neurons.
4. co-active pre- and post-synaptic spikes increment per-synapse eligibility traces (`eTrace`), apply pair-based stdp (`dt = t_post - t_pre`), and nudge weights via homeostatic firing-rate drift toward the target set-point.
5. output spikes are filtered into smoothed firing rates and compared against task targets or arena outcomes — or combined with user-triggered `+REWARD / -PUNISH` pulses in [spiking-workbench](../components/spiking-workbench.md) — to compute a baseline-centered, correlation-weighted scalar dopamine signal `R`.
6. the three-factor plasticity rule multiplies the decaying eligibility trace by the variance-normalized reward signal (`eta * Rnorm * trace`), clamps `dW` and `[wMin, wMax]`, updates per-output `gain` and `bias`, and streams live rasters, weight matrices, and loss telemetry to the workbench.

## failure modes

- runaway output bursting during high-exploration reward passes: if output spikes exceed `nOut * 150` in a pass, the engine immediately damps `exploreScale` by `0.85x` (floored at `0.30`) to prevent epileptic saturation while preserving stochastic exploration.
- reward-driven loss divergence (`baselineEMA > 1.15 * bestEmaLoss`): the reward gain guard-rail throttles `kGain` to `25%` for a `5,000`-window cooldown before restoring full neuromodulatory gain.
- unsigned 32-bit clock wraparound over long sessions: `renormalise_clock_and_times` shifts all `lastFired` timestamps down by the current clock base and resets visit counters once `clock > 4,000,000`.
- browser lacking webgpu (`navigator.gpu` absent or adapter request denied): [spiking-workbench](../components/spiking-workbench.md) degrades cleanly to a deterministic web-worker cpu flat-buffer stepper at a reduced synapse count (`65,536` synapses) and surfaces an explicit adapter banner [not-implemented: webgpu browser spiking workbench].
