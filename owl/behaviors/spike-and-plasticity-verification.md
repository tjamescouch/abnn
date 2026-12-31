# spike-and-plasticity-verification

automated analytical, autodiff, and differential checks holding `.sel`-derived membrane integrators, surrogate-gradient `e-prop` kernels, apical broadcast credit assignment, and WebGPU shaders against exact laws and deterministic CPU reference oracles.

## flow

1. single-neuron membrane and autodiff verification (`tests/membrane.test.mjs`, `tests/credit-assignment.test.mjs`) checks sub-threshold LIF and Izhikevich trajectories, analytical spike latency, and symbolic derivatives (`'[i_ext] lif_v_sub`, `'[i_ext] lif_spike_latency`, `'[v_sub] eprop_surrogate`, and `'[credit_rl] apical_synapse_dw_step`) against closed-form solutions, RK4, and central finite differences (`< 1e-5` relative voltage error, `< 1e-7` derivative error).
2. pair-protocol STDP, eligibility decay, and delayed-reward verification (`tests/plasticity.test.mjs`) sweeps signed spike-timing intervals `dt in [-100 ms, +100 ms]`, verifies discrete exponential decay to `< 1e-6`, and confirms `100 ms`-delayed `+REWARD` potentiation, `-PUNISH` depression, and `R = 0` invariance.
3. multi-layer spatial credit-assignment verification (`tests/credit-assignment.test.mjs`) runs a 2-layer hidden-only Spiking XOR network (`allowDirectSkip = false`, zero `IN -> OUT` skip synapses, `teacherRate = 0` pure scalar dopamine) and held-out unseen 10-class Micro-MNIST evaluation (`teacherRate = 0` at test time) head-to-head across legacy `scalar-stdp` and `apical-eprop`, verifying that `apical-eprop` breaks past the ~50% scalar REINFORCE ceiling to `>= 90%` XOR accuracy and `>= 60%` unseen Micro-MNIST accuracy.
4. WebGPU-vs-CPU flat-buffer parity verification (`tests/browser.test.mjs`, `tests/harness.html`) runs seeded synaptic graphs across both the `.sel`-compiled WGSL compute pipeline and the deterministic CPU stepper, verifying matching membrane voltages (`< 1e-3`) and weights (`< 1e-4`), strict `[wMin, wMax]` bounds, zero `NaN`/`Inf` values, and `1,000,000`-synapse throughput.
5. workbench and specification integrity verification (`tests/browser.test.mjs`, `tests/owl.test.mjs`) loads `viewer/index.html` in headless Chrome—asserting zero console errors, `< 1 MB` Pages transfer, live canvas ink, ARIA controls, and dopamine trace excursion—and validates `0` broken links, `0` orphan files, and strict `SEL -> TeX` (`math` block immediately above every `.sel` block) across `README.md` and `owl/`.

## failure modes

- parallel GPU atomic ordering differences across stochastic passes: associative `i32` fixed-point accumulators (`CURRENT_SCALE = 1024`, `FB_SCALE = 1048576`) guarantee deterministic zero-noise parity (`< 1e-4` maximum weight difference) while stochastic passes enforce strict `[wMin, wMax]` and non-`NaN` invariants.
- blind global scalar reward plateauing at coin-flip accuracy on multi-layer non-linear tasks: differential credit-assignment tests assert that `apical-eprop` exceeds legacy `scalar-stdp` by at least `+35` percentage points on hidden-only Spiking XOR and `3x` on unseen held-out Micro-MNIST digits.
