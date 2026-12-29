# spike-and-plasticity-verification

automated analytical and differential checks holding `.sel`-derived membrane integrators, stdp kernels, eligibility decay, homeostatic thresholds, and three-factor dopamine credit assignment against exact laws and deterministic cpu reference oracles.

## flow

1. single-neuron membrane oracle integrates `.sel`-compiled lif and izhikevich steppers under constant and step-current injection and checks sub-threshold voltage trajectories, spike latency, and f-i curve firing rates against closed-form lif analytical solutions and reference fourth-order runge-kutta traces (`< 1e-5` relative voltage error) [not-implemented: webgpu browser spiking workbench].
2. pair-protocol stdp & eligibility oracle sweeps signed spike-timing intervals `dt in [-100 ms, +100 ms]` and verifies exponential potentiation (`dt > 0`), depression (`dt < 0`), weight-bound soft clamping `(1 - w)` / `w`, and discrete exponential eligibility trace decay `(1 - K_TAU_E)^k` to `< 1e-6` [not-implemented: webgpu browser spiking workbench].
3. gpu-vs-cpu flat-buffer parity check runs seeded synaptic graphs across both the `.sel`-compiled wgsl shader (or metal kernel) and a single-threaded deterministic reference stepper, verifying identical weight bounds `[wMin, wMax]`, non-nan buffers, clock renormalization invariance, and matching population firing-rate moments [not-implemented: webgpu browser spiking workbench].
4. delayed-reward credit-assignment test presents a two-choice temporal cue followed by a delayed scalar `+REWARD` or `-PUNISH` pulse (`50 - 200 ms` post-spike) and verifies that synapses tagged by positive eligibility traces selectively potentiate under `+REWARD`, depress under `-PUNISH`, and remain invariant when `R = 0` [not-implemented: webgpu browser spiking workbench].
5. workbench dom & accessibility test loads `viewer/index.html` headlessly and verifies zero broken module imports, live canvas frame updates, `[data-population]` and `[data-synapse-group]` keyboard/aria attributes, and immediate reward-trace excursion upon clicking `+REWARD` and `-PUNISH` [not-implemented: webgpu browser spiking workbench].

## failure modes

- stochastic floating-point atomic ordering differences across parallel gpu warps: parity tests compare deterministic single-synapse / non-overlapping subgraph updates exactly and compare full parallel monte-carlo passes via seeded population rate distributions and invariant bounds (`w in [wMin, wMax]`, zero `NaN`/`Inf`).
- silent output collapse (`outSpikes == 0`) masking trivial zero-update passes: verification requires non-zero output firing rates (`CV < 1.0`) and strictly negative loss slope across reward-gated credit-assignment fixtures.
