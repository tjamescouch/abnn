ABNN – Reward‑Modulated Spiking Neural Network

> [!WARNING]
> **Experimental Research Archive — Nothing Is Proven Here.** This repository contains early, exploratory prototypes shared strictly for curiosity and historical context. No mathematical, empirical, or production claims are proven or guaranteed, and the code is not actively maintained.

A biologically inspired SNN written in modern C++17 and Metal

ABNN (Artificial Biological Neural Network) learns via event‑driven Monte‑Carlo traversal, per‑synapse STDP, homeostatic plasticity, and a scalar reward signal.  All data live in flat GPU‑friendly buffers so the same binary can run on a Mac laptop or crunch millions of synaptic events per second on an M‑series desktop GPU.

⸻

1 · Why ABNN?

Feature	Rationale
Sparse, event‑driven	Only the synapse visited in a step is read or written – ≈10‑100× fewer memory ops than frame‑based SNNs.
GPU‑first	Kernels are Metal; every Mac has the hardware to participate.
Hackable	Plasticity, reward, exploration, and connectivity are each < 300 LOC in the host or kernel – easy to prototype new rules.


⸻

2 · High‑level design

Aspect	Current implementation
Computation	Event‑driven Monte‑Carlo traversal
Topology	Sparse directed graph (neurons ⇄ nodes, synapses ⇄ edges)
State	w, lastFired, lastVisited per element
Plasticity	Pair‑based STDP + optional reward modulation
Targets	Metal‑CPP (GPU) or single‑thread CPU prototype

Data lay‑out and traversal pseudocode are unchanged from the original sketch (see §6 and §7 below).

⸻

3 · Current status (verified 2024‑07‑06)
	•	Teacher‑forced windows keep the network around 0.012 – 0.15 EMA‑loss.
	•	Reward‑only windows plateau at 0.17 despite >1 900 spikes/pass and 6‑8 output spikes.  Extensive gain and gating tweaks have not lowered error.

The bottleneck is now believed to be the two‑factor STDP + scalar‑reward rule; upcoming experiments add eligibility traces and three‑factor gating.

⸻

4 · Building the project

Run in Xcode.


⸻

5 · Running an experiment (EXP 9 example)

Run in Xcode with appropriate magic numbers. The program generates a matlab output file.

⸻

6 · Core data model

All arrays are flat, contiguous, 64‑bit aligned so they can be copied straight into Metal buffers.

struct HeaderPacked {           // 16 bytes
    uint32_t N_SYN;
    uint32_t N_NRN;
    uint64_t _pad;              // keep arrays 16‑byte aligned
};

struct SynapsePacked {          // 16 bytes
    uint32_t src;
    uint32_t dst;
    float    w;
    float    pad;               // reserved for flags / pruning
};

Per‑neuron arrays lastFiredNS[] and lastVisitedNS[] track spike times and dendritic visits.

⸻

7 · Traversal kernel (Metal)

kernel void monteCarloTraversal(
    device SynapsePacked*    syns      [[buffer(0)]],
    device uint64_t*         lastF     [[buffer(1)]],
    device uint64_t*         lastV     [[buffer(2)]],
    device atomic_uint64_t&  nowNS     [[buffer(3)]],
    uint                     gid       [[thread_position_in_grid]])
{
    uint edgeIdx = pcg32(&rngState) % N_SYN;
    SynapsePacked s = syns[edgeIdx];
    // … evaluateFire, fire(), plasticity …
    atomic_fetch_add_explicit(&nowNS, 1u, memory_order_relaxed);
}

Atomic increments avoid global‑clock races; launching many small kernels minimises GPU fence time.

⸻

8 · Constants & hyper‑parameters

// CPU side (constants.h)
constexpr uint32_t NUM_INPUTS  = 256;
constexpr uint32_t NUM_OUTPUTS = 256;
constexpr uint32_t NUM_HIDDEN  = 5'000'000;
constexpr float    INPUT_RATE_HZ = 1'000.0f;
constexpr float    aLTP = 0.04f, aLTD = 0.02f;

/* brain.metal build‑time knobs */
#define BASE_SCALE   0.8f
#define REFRACTORY   2u
#define MAX_SPIKES 128u   // per kernel pass
#define TARGET_RATE_HZ 1000.0f


⸻

9 · Directory layout

NA


⸻

10 · Experiments log & roadmap

The full ablation diary lives in experiments/EXP....  The latest entry (EXP 11, 2024‑07‑06) adds noise‑weighted reward and sets the stage for eligibility traces and three‑factor gating.

Upcoming milestones –

 # 	Goal	Success criterion
 12	Eligibility traces	dWrew ≥10× baseline, EMA‑Loss < 0.15
 13	Three‑factor dopamine gating	Negative loss slope during reward windows
 14	Homeostatic firing target	Output CV < 0.5, loss not rising
 15	OU exploration noise	Higher dWrew variance, smoother reward curves


⸻

11 · Contributing
	1.	Fork → feature branch.
	2.	Keep PRs ≤ 100 LOC and reference an experiment number.
	3.	Run ./scripts/lint.sh && ctest before pushing.

⸻

12 · License

MIT.

⸻

Happy spiking!
