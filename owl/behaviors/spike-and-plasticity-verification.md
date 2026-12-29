# spike-and-plasticity-verification

automated analytical and differential checks holding `.sel`-derived membrane integrators, stdp kernels, eligibility decay, homeostatic thresholds, and three-factor dopamine credit assignment against exact laws and deterministic cpu reference oracles.

## flow

1. single-neuron membrane verification (`tests/membrane.test.mjs`) integrates `.sel`-compiled LIF and Izhikevich steppers under constant and step-current injection and checks sub-threshold voltage trajectories, analytical spike latency, symbolic derivatives, and `f-I` firing rates against closed-form LIF solutions and fourth-order Runge-Kutta references (`< 1e-5` relative voltage error).
2. pair-protocol STDP and eligibility verification (`tests/plasticity.test.mjs`) sweeps signed spike-timing intervals `dt in [-100 ms, +100 ms]` and verifies exponential potentiation (`dt > 0`), depression (`dt < 0`), soft weight-bound scaling, and discrete exponential eligibility trace decay to `< 1e-6`.
3. WebGPU-vs-CPU flat-buffer parity verification (`tests/browser.test.mjs`, `tests/harness.html`) runs seeded synaptic graphs across both the `.sel`-compiled WGSL compute shader and the deterministic single-threaded CPU stepper, verifying matching membrane voltages and weights, strict `[wMin, wMax]` bounds, zero `NaN`/`Inf` values, clock renormalization invariance, and `1,000,000`-synapse compute pass throughput.
4. delayed-reward credit-assignment verification (`tests/plasticity.test.mjs`) presents a two-choice temporal cue followed by a `100 ms`-delayed `+REWARD` or `-PUNISH` pulse and verifies that eligibility-tagged synapses selectively potentiate under `+REWARD`, depress under `-PUNISH`, remain unchanged when reward is zero, and produce strictly negative loss slope across conditioning trials.
5. workbench and specification integrity verification (`tests/browser.test.mjs`, `tests/owl.test.mjs`) loads `viewer/index.html` in headless Chrome—asserting zero console errors, `< 1 MB` Pages transfer without raw `56 MB` MNIST blobs, live canvas updates, frame-paced population telemetry updates across odd and even ticks, keyboard/ARIA population controls, and immediate dopamine trace excursion—and validates `0` broken links or orphan files under `owl/`.

## failure modes

- parallel GPU atomic ordering differences across stochastic passes: parity checks run deterministic zero-noise passes directly (`< 1e-4` maximum weight difference) and enforce strict `[wMin, wMax]` and non-`NaN` invariants on stochastic passes.
- silent readout collapse (`0` readout spikes) masking trivial zero-update passes: verification requires non-zero readout firing rates (`CV < 1.0`) and strictly negative loss slope across reward-gated credit-assignment fixtures.
