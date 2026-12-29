# spike-and-plasticity-verification

automated analytical and differential checks holding `.sel`-derived membrane integrators, stdp kernels, eligibility decay, homeostatic thresholds, and three-factor dopamine credit assignment against exact laws and deterministic cpu reference oracles.

## flow

1. single-neuron membrane oracle (`tests/membrane.test.mjs`) integrates `.sel`-compiled lif and izhikevich steppers under constant and step-current injection and checks sub-threshold voltage trajectories, spike latency, symbolic autodiff derivatives, and f-i curve firing rates against closed-form lif analytical solutions and reference fourth-order runge-kutta traces (`< 1e-5` relative voltage error).
2. pair-protocol stdp & eligibility oracle (`tests/plasticity.test.mjs`) sweeps signed spike-timing intervals `dt in [-100 ms, +100 ms]` and verifies exponential potentiation (`dt > 0`), depression (`dt < 0`), weight-bound soft clamping `(wMax - w)` / `(w - wMin)`, and discrete exponential eligibility trace decay `(1 - K_TAU_E)^k` to `< 1e-6`.
3. gpu-vs-cpu flat-buffer parity check (`tests/browser.test.mjs`, `tests/harness.html`) runs seeded synaptic graphs across both the `.sel`-compiled wgsl shader and the single-threaded deterministic cpu stepper, verifying matching membrane voltages and weights, strict `[wMin, wMax]` bounds, non-nan buffers, clock renormalization invariance, and `1,000,000`-synapse compute pass throughput.
4. delayed-reward credit-assignment test (`tests/plasticity.test.mjs`) presents a two-choice temporal cue followed by a delayed scalar `+REWARD` or `-PUNISH` pulse (`100 ms` post-spike) and verifies that synapses tagged by positive eligibility traces selectively potentiate under `+REWARD`, depress under `-PUNISH`, remain invariant when `R = 0`, and produce strictly negative loss slope under trial conditioning.
5. workbench dom & accessibility test (`tests/browser.test.mjs`) loads `viewer/index.html` in headless chrome and verifies zero console/page errors, `< 1 mb` pages bundle budget without raw `56 mb` mnist fetches, live canvas frame updates, `[data-population]` and `[data-synapse-group]` keyboard/aria attributes, and immediate reward-trace excursion upon clicking `+REWARD` and `-PUNISH`.

## failure modes

- stochastic floating-point atomic ordering differences across parallel gpu warps: parity tests compare deterministic zero-noise passes directly (`< 1e-4` max weight difference) and check invariant bounds (`w in [wMin, wMax]`, zero `NaN`/`Inf`).
- silent output collapse (`outSpikes == 0`) masking trivial zero-update passes: verification requires non-zero output firing rates (`CV < 1.0`) and strictly negative loss slope across reward-gated credit-assignment fixtures.
