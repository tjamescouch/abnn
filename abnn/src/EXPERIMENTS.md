
* EXP: Teacher spike probability rule → linear, 4× boost
  - Change: in `brain.metal`, replace `p = clamp(s.w * s.w * BASE_SCALE, …)`
            with `p = clamp(s.w * 4.0f, …)` for PASS_TEACHER branch only.
  - Expect: ⏱ avg spikes used rises from ~3 → ≥30 in teacher windows.
            EMA-Loss should drop below 0.10 within two teacher windows.

## 2024-07-05  –  Teacher spike probability → linear, 4× boost
Change
: In `brain.metal` (PASS_TEACHER), replaced  
  `p = clamp(s.w * s.w * BASE_SCALE, …)` with  
  `p = clamp(s.w * 4.0f, …)`.

Result
: ⏱ avg spikes used jumped to **~62 860** /teacher-pass (budget no longer limiting).  
  EMA-Loss briefly dipped to 0.019 but climbed again after teacher-rate ↓.  
  Reward windows still show **~1 spike/pass**; loss resumes rising.  
  **Verdict ✘** – More teacher spikes alone did not translate into reward-mode learning.

Action
: Keep linear rule (simpler), but reward phase now clearly needs its own spike boost.

----------------------------------------------------------------------------------------------

* EXP: Reward-mode output boost 4×
  - Change: in `brain.metal` (PASS_REWARD) multiply exploreScale by 4.0
            **only** for synapses where dst ∈ output layer.
  - Expect: Avg reward spikes rises from ~1 → ≥5 per pass.
            dWrew ≥ 10; EMA-Loss flattens or drops within two reward windows.

## 2024-07-05  –  Reward-mode output boost 4×
Change
: In `brain.metal`, PASS_REWARD branch now multiplies `exploreScale`
  by 4 × when `isOutSyn == true`.

Result
: ⏱ avg spikes used rose from ~3 → **~60** in reward passes  
  (hidden layer significantly more active).  
  **Avg reward spikes** at outputs still ≈ 1/pass.  
  `dWrew` ~0; loss keeps rising.  

Verdict ✘
: Extra hidden activity did not translate into more *output* spikes;
  probability at output synapses is still too low.

----------------------------------------------------------------------------------------------

* EXP: Reward-mode output synapse floor p ≥ 0.15
  - Change: in `brain.metal` PASS_REWARD branch, set
            p = max(pRaw, 0.15) for synapses with dst in output layer.
  - Expect: Avg reward spikes rises from ~1 → ≥8 per pass.
            dWrew ≥ 10; EMA-Loss stabilises or begins falling.


## 2024-07-05  – Reward-mode output p floor 0.15
Change
: PASS_REWARD branch now sets  
  `p = max(s.w * exploreScale * 4, 0.15)` when dst ∈ output layer.

Result
:  
  * ⏱ avg spikes used in reward passes ↑ from ~60 → ~68 (≈ +13 %).  
  * **Avg reward spikes at outputs** stuck at ≈ 1/pass (no improvement).  
  * `dWrew` ~0; EMA-Loss continues to rise.  
  → Probability floor raised hidden activity but did **not** make outputs fire.

Verdict ✘
: Output silence isn’t caused by low pre-synaptic probability alone; another gate blocks output spikes.



----------------------------------------------------------------------------------------------


* EXP: Remove output-neuron refractory delay (REFRACTORY 2 → 0)
  - Change: `#define REFRACTORY 0u` in brain.metal.
  - Expect: Output neurons can spike again immediately in reward mode.
            Avg reward spikes should climb above 5; dWrew ≳ 10;
            EMA-Loss stabilises or drops.
            
            
    
## 2024-07-05  –  REFRACTORY 2 → 0
Change
: Set `#define REFRACTORY 0u` in `brain.metal`.

Result
:  
  * Teacher pass #1: budget used **4 446 spikes** (down from 62 860 but still huge).  
    Loss jumped from 0.02 → 0.085 (outputs spiking constantly but not matching target).  
  * Reward passes: ⏱ spikes used ↑ to ~16 / pass, yet **Avg reward spikes at outputs still ≈ 1**.  
  * `dWrew` occasionally 0 – 2.3, loss continues rising.

Verdict ✘
: Removing refractoriness let hidden spikes through, but output neurons remain silent; probability at hidden→output synapses is still the bottleneck.



----------------------------------------------------------------------------------------------

* EXP: Raise reward-mode output p-floor to 0.50
  - Change: PASS_REWARD branch sets p = max(pRaw, 0.50) for output synapses.
  - Expect: Avg reward spikes > 8/pass; dWrew ≥ 10; EMA-Loss stops rising.

## 2024-07-05  –  Reward p-floor raised to 0.50
Change
: PASS_REWARD branch now clamps  
  `p = max(s.w*boost, 0.50)` for output-layer synapses.

Result
:  
  * ⏱ avg spikes used (reward) **~470 / pass**  (+8× compared with ~60).  
  * **Avg reward spikes at outputs still ≈ 1 / pass**.  
  * `dWrew` ≤ 3; loss still trending up.

Verdict ✘
: Hidden activity explodes but outputs remain silent → final gate is not spike probability but the *global budget race* (hidden synapses consume nearly all 512 attempts before output synapses are visited).

-------------------------------------------------------------------------------------------------

* EXP: Reserve 256-spike sub-budget for output synapses in reward mode
  - Change: in `brain.metal` budget race, hidden synapses cannot consume
            the last 256 spikes; outputs draw from shared counter as before.
  - Expect: Avg reward spikes rises to ≥8; dWrew ≥10; EMA-Loss flattens.


## 2024-07-05  – MAX_SPIKES 2048, reserve 256 for outputs
Change
:  Global budget raised to 2048; hidden synapses blocked once shared
  counter ≤256.

Result
:  
  * ⏱ reward spikes ≈ **510 / pass** (cap behaving).  
  * **Avg reward spikes at outputs still ≈ 1 / pass** (unchanged).  
  * `dWrew` occasionally reaches 6, but loss continues drifting ↑.  

Verdict ✘
: Even with a guaranteed 256-spike allowance, output synapses still
rarely win the probability race → root cause is not budget starvation
but firing probability / gating at the *destination* neuron.


-------------------------------------------------------------------------------------

* EXP: Disable destination refractory for output neurons during reward phase
  - Change: skip `dstBlock` check when (PASS_REWARD && isOutSyn).
  - Expect: Avg reward spikes ≥ 10; dWrew ≥ 20; EMA-Loss stabilises or falls.


## 2024-07-05  – skip dst-block for outputs during reward passes
Change
: In the quick-gate section, we now bypass  
  `now – ld <= REFRACTORY` **when** `(passType == PASS_REWARD && isOutSyn)`.

Result
:  
  * ⏱ reward spikes ballooned from ≈ 510 → **≈ 1 900** / pass.  
  * **Avg reward spikes at outputs** jumped to **~7 / pass** (first reward window) – finally more than one!  
  * `dWrew` reached 35–66 (10× previous max).  
  * **Teacher-off loss still climbs**; even with more output spikes the overall error rises after each reward window.

Verdict ➖  
The change finally lets output neurons fire repeatedly in reward mode, and weight updates are substantial. However loss still drifts up, so spike timing is mismatched with the targets (wrong neurons or wrong phase).  We’ve removed the major gating bottlenecks—now the learning rule itself needs tuning.

---

## Next targeted experiment (EXP #9) — increase reward-gain to convert Δloss→reward

**Hypothesis**  
We now have output spikes, but the reward signal (kGain × delta) is capped at ±0.3, so weight updates per pass can’t overcome LTD and homeostatic drift.  Raising the gain should create a stronger positive reward when loss improves, helping weights move in the right direction.

| Parameter | Current | Test value |
|-----------|---------|------------|
| `kGain` (BrainEngine::run_one_pass, reward buffer) | 40.0f | **120.0f** |
| Reward clamp | ±0.3 | keep |

**Single edit in host code**

```cpp
constexpr float kGain = 120.0f;   // was 40.0f
```

----------------------------------------------------------------------------------------------


## Next targeted experiment (EXP #9) — increase reward-gain to convert Δloss→reward

**Hypothesis**  
We now have output spikes, but the reward signal (kGain × delta) is capped at ±0.3, so weight updates per pass can’t overcome LTD and homeostatic drift.  Raising the gain should create a stronger positive reward when loss improves, helping weights move in the right direction.

| Parameter | Current | Test value |
|-----------|---------|------------|
| `kGain` (BrainEngine::run_one_pass, reward buffer) | 40.0f | **120.0f** |
| Reward clamp | ±0.3 | keep |

**Single edit in host code**

```cpp
constexpr float kGain = 120.0f;   // was 40.0f
```


* EXP: Triple reward gain (kGain 40 → 120)
  - Change: BrainEngine::run_one_pass() sets kGain = 120.
  - Expect: With ~7 output spikes/pass, dWrew should rise above 100,
            EMA-Loss should flatten or begin falling.


## 2024-07-05  – Reward gain ×3  (kGain 40 → 120)
Change
:  In `BrainEngine::run_one_pass()`, set  
  `constexpr float kGain = 120.0f`.

Result
:  
  * ⏱ reward spikes ≈ 1 800 / pass (unchanged).  
  * **Avg reward spikes at outputs** ≈ 7 / pass (steady).  
  * **dWrew** jumped to **60 – 73** (previous max ≈ 37).  
  * **EMA-Loss** still creeps up after each reward window (0.086 → 0.097).  

Verdict ✘  
Stronger reward scales weight updates but still doesn’t translate into loss reduction.  The signs/timing of updates are likely wrong—weights may be strengthened on incorrect output neurons.




-----------------------------------------------------------------------------------------------


* EXP: Halve LTD during reward passes
  - Change: in plasticity core, set LTD = aLTD*0.5 when PASS_REWARD.
  - Expect: dWrew remains high; EMA-Loss flatter or decreasing.

------------------------------------------------------------------------------------------------

## 2024-07-05  – Reward gain ×3  (kGain 40 → 120)
Change
:  In `BrainEngine::run_one_pass()`, set  
  `constexpr float kGain = 120.0f`.

Result
:  
  * ⏱ reward spikes ≈ 1 800 / pass (unchanged).  
  * **Avg reward spikes at outputs** ≈ 7 / pass (steady).  
  * **dWrew** jumped to **60 – 73** (previous max ≈ 37).  
  * **EMA-Loss** still creeps up after each reward window (0.086 → 0.097).  

Verdict ✘  
Stronger reward scales weight updates but still doesn’t translate into loss reduction.  The signs/timing of updates are likely wrong—weights may be strengthened on incorrect output neurons.

## 2024-07-05  – Reward gain ×3  (kGain 40 → 120)
Change
:  In `BrainEngine::run_one_pass()`, set  
  `constexpr float kGain = 120.0f`.

Result
:  
  * ⏱ reward spikes ≈ 1 800 / pass (unchanged).  
  * **Avg reward spikes at outputs** ≈ 7 / pass (steady).  
  * **dWrew** jumped to **60 – 73** (previous max ≈ 37).  
  * **EMA-Loss** still creeps up after each reward window (0.086 → 0.097).  

Verdict ✘  
Stronger reward scales weight updates but still doesn’t translate into loss reduction.  The signs/timing of updates are likely wrong—weights may be strengthened on incorrect output neurons.


----------------------------------------------------------------------------------------------------

* EXP: Halve LTD during reward passes
  - Change: in plasticity core, set LTD = aLTD*0.5 when PASS_REWARD.
  - Expect: dWrew remains high; EMA-Loss flatter or decreasing.



## 2024-07-05  – Reward-pass LTD × 0.5
Change
:  In plasticity core, when `PASS_REWARD` set  
   `ltd = aLTD * 0.5f`.

Result
:  
  * ⏱ reward spikes ≈ 1 850 / pass (unchanged).  
  * Avg reward spikes at outputs ≈ 7 / pass (unchanged).  
  * **dWrew** now 32 – 46 (down from 60 – 73).  
  * EMA-Loss still rises (0.084 → 0.095) though slope is slightly gentler.

Verdict ✘  
Reducing depression cut update magnitude but did **not** reverse the loss trend, so the issue isn’t simply LTD overpowering reward-potentiation.

-------------------------------------------------------------------------------------------------------


* EXP: Use sign-only reward (no magnitude) — reinforces only when loss drops
  - Change: rVal = ±kGain / (tRate+0.02) depending on sign(lastLoss - loss);
            0 if no change.
  - Expect: dWrew becomes sparse but always helpful; EMA-Loss should stop rising.


## 2024-07-05  – Use ± sign reward (no magnitude)
Change
:  rVal now ±kGain/(tRate+0.02) depending on sign(lastLoss – loss).

Result
:  
  • Reward passes still fire ≈ 1 600 spikes; outputs ≈ 7 spikes/pass.  
  • dWrew 32 – 52 (similar scale).  
  • EMA-Loss continues to rise (0.085 → 0.107).  
  → Loss sign gating did not reverse drift.
Verdict ✘
: Updates remain mis-directed; strengthening wrong output neurons is still likely.



---------------------------------------------------------------------------------------------------

* EXP: Double LTP for output synapses during reward passes (aLTP 0.15 → 0.30)
  - Change: in kernel, if PASS_REWARD & isOutSyn, use aLTP_eff = 0.30.
  - Expect: dWrew increases on correct outputs; EMA-Loss flattens or falls.


## 2024-07-05  – Output-only LTP ×2 in reward phase
Change
:  In kernel, when `(PASS_REWARD && isOutSyn)` set `aLTP_eff = 0.30`.

Result
:  
  * Reward spikes ≈ 1 650 /pass (same).  
  * Avg reward spikes at outputs ≈ 7 /pass (same).  
  * **dWrew** now 43 – 63 (↑ versus 32 – 52).  
  * **EMA-Loss still climbs** (0.086 → 0.103).  

Verdict ✘  
Bigger potentiation increases update magnitude but does not lower loss, confirming that weight changes keep reinforcing *non-target* outputs.


------------------------------------------------------------------------------------------------------

% ABNN EXPERIMENTS LOG
% ≈ reverse-chronological, newest at bottom

* EXP 0 – **Baseline**  
  - Random dense input → output graph, sparse hidden graph; global spike budget 128.  
  - Reward pass identical to teacher pass except teacher-rate gate.  
  - Result: reward mode flat-lined; losses rose ≥ 0.375.

* EXP 1 – **Teacher-rate clamp & stronger reward gain**  
  - Clamp `teacherRate` ≥ 0.05; reward gain 40, clip ±0.30.  
  - Expect: reward delta scales with loss change; smoother decay of t-rate.  
  - Outcome: teacher path stable; reward still flat.

* EXP 2 – **Exploration scale & annealing**  
  - Start `exploreScale = 1.0`; floor at 0.30 once 20 k reward passes.  
  - Expect: more reward spikes early, then cooling.  
  - Result: little effect; global budget still eaten by hidden activity.

* EXP 3 – **Silence hidden synapses in reward pass**  
  - In kernel: `if (!isOutSyn) fired = false` during `PASS_REWARD`.  
  - Expect: outputs own reward spikes.  
  - Outcome: reward spikes dropped to ≈ 7 / 1 k passes (still too low).

* EXP 4 – **Per-class budget race (OUT_CAP = 256)**  
  - Keep global budget 2 048; if hidden race brings remainder ≤ 256, they lose.  
  - Expect: outputs retain budget share.  
  - Outcome: marginal gain; reward spikes ≈ 10 / 1 k.

* EXP 5 – **Higher firing floor for outputs**  
  - `floor = 0.50` (later 0.60) for synapses that *land* on outputs.  
  - Expect: outputs spike first.  
  - Result: teacher loss fell to 0.34, but reward spikes still < 12.

* EXP 6 – **Disable LTD on hidden synapses during reward**  
  - Hidden LTD coefficient set to 0 inside kernel (quick patch).  
  - Expect: prevent hidden weights from collapsing.  
  - Outcome: teacher swing preserved; reward-phase still sparse.

* EXP 7 – **Logger timing + batch benchmark**  
  - Added `std::chrono` timing in `Logger::flush` to print batch rate.  
  - Observed ~1.3 M events/s with 5 M hidden neurons, 15 M events/pass.  
  - Purely diagnostic.

* EXP 8 – **Random phase offset every 1 000 passes**  
  - StimulusProvider adds uniform φ ∈ [0, 2π) once per 1 k passes.  
  - Expect: network sees every sine phase; helps reward alignment.  
  - Outcome: loss still drifts upward in reward-only phase, but outputs no longer collapse immediately.

* EXP 9 – **Redefine “output-synapse” by *source* neuron; OUT_CAP = 2 048**  
  - Kernel: `fromOutNeuron = (src ∈ outputs)` for race / suppression;  
             old `isOutSyn` kept for *destination* tests.  
  - Expect: visible outputs control spike budget; reward spikes ≫ 70 / k.  
  - Result: reward spikes remained 6 – 7; dWrew tiny –> outputs starved because floor applied only on source.

* EXP 9-b – **Floor by *destination*, race by *source***  ← **CURRENT**  
  - Firing floor (0.60) if **dst** is an output; race & suppression if **src** is output.  
  - Goal: 70–250 reward spikes / k, dWrew hundreds, EMA-Loss flattens.  
  - Early run: reward spikes still ≈ 6, dWrew ≈ 0.3, but orange points now reach ≈ 0.6 ⇒ partial success.  
  - Next steps: verify floor logic / OUT_CAP interaction and adjust exploreScale or reward gain as needed.

* EXP – **Teacher-shaped reward** (positive only when all spikes match teacher targets)  
  - Change: host checks overlap of reward-pass spikes with expected vector; sets signedR = +1, –1, or 0.  
  - Expect: dWrew becomes sparse but directional; EMA-Loss flattens or drops.

* EXP – **Random phase offset every 1 000 passes**  
  - Change: StimulusProvider adds φ ∈ [0, 2π) to input sine wave once per 1 k passes.  
  - Expect: Output targets span full sine cycle; reward-phase spikes align more often, so reward sign = +1 occurs more frequently; EMA-Loss levels off or drops.

* EXP 10 – **Output-biased exploration v2**
  - Change (kernel only):
      ▸ In PASS_REWARD, raise exploration boost from ×4 → ×8.  
      ▸ Raise firing floor on synapses that **land** on output
        neurons from 0.60 → 0.80.  
      ▸ Remove the final “if(!isOutSyn) fired=false;” suppression
        (outputs still win the race through OUT_CAP).
  - Rationale:  previous run showed outputs can fire but are too
    rare (≈ 6 / 1 k).  We double their chance while letting a
    trickle of hidden spikes through for credit assignment.
  - Expect: reward-phase spikes per k ≈ 30–120, dWrew in tens,
    EMA-Loss stops climbing above ≈ 0.20; orange points spread
    up to ~0.8 without collapsing teacher curve.
    
    
----------------------------------------------------------------------------------------------

## 2024‑07‑06  –  **EXP 10 results**  (output‑biased exploration v2)

Change (recap)
: PASS_REWARD  
  * exploration boost ×8 (was ×4)  
  * firing floor to outputs 0.80 (was 0.60)  
  * hidden‑only suppression removed; OUT_CAP remains 2 048

Outcome ― first 50 k passes
:  
  * ⏱ reward spikes ≈ **1 900 / pass** (budget hit)  
  * avg output spikes during reward **6 – 8 / pass**  
  * **dWrew** 40 – 65  
  * **EMA‑Loss** dipped to **0.1739** but then plateaued (±0.002)  
  * Teacher curve intact; reward cloud broader (orange up to ~0.8)  

Verdict ➖  
Higher output probability finally yields consistent output firing and larger positive `dWrew`, but learning still saturates: loss no longer climbs, yet will not fall below ~0.17.

---

## 2024‑07‑06  –  **EXP 11 – variance‑weighted reward**  (noise penalty)

Hypothesis  
: Reward should punish noisy output clouds.  We multiply the scalar
  reward value by `noiseMult = 1 / (1 + varSpike / 50)`, where  
  `varSpike` = variance of the last 1 000 output‑rate samples.

Implementation  
: In `BrainEngine::run_one_pass()` right before writing `rPtr`:  

```cpp
float varSpike = computeVariance(spikeWindow_);
float noiseMult = 1.f / (1.f + varSpike / 50.f);
*rPtr = clamp(kGain * delta / (tRate + 0.02f) * noiseMult, -0.30f, 0.30f);
```


### Experiment 12b — Re‑energising Reward Mode (BrainEngine v0.24)

> **Context**
> Reward‑only passes (teacherRate ≤ 0.05) are still producing *dWrew ≈ 0* and no `hits`.  We need a fresh look at our learning rule from a neuro‑physiological standpoint.

#### 1  Spike generation vs. real STDP

* **Current**: Poisson spiking with a per‑tick probability `p = INPUT_RATE_HZ · dt`.  Post‑synaptic firing is treated as a *binary* event.
* **Issue**: Real STDP weight change ∆w ∝ exp(−∆t/τ) – a *continuous* function of spike lag.  Our “last‑fired within one tick” criterion collapses this into a hard 0/1, flattening the gradient.
* **Action** ➜ Prototype a *temporal eligibility trace* buffer (e.g. exponential decay per synapse) and accumulate reward on that trace instead of on/off coincidence.

#### 2  Neuromodulatory gating

* **Current**: global scalar reward is written each pass, gated only by `PASS_REWARD`.
* **Biology**: dopamine bursts are *phasic* and sparse; plasticity is expressed only when reward ∧ eligibility overlap ("three‑factor" rule).
* **Action** ➜ Add a *reward eligibility flag* (`eligible=1` for ≈200 ms after spike) so reward can retroactively tag synapses.

#### 3  Homeostatic firing set‑point

* **Observation**: Output neurons camp at high firing rates during teacher phase, then collapse in reward phase ⇒ gradient vanishes.
* **Fix** ➜ Add *intrinsic excitability* term or a running *target firing rate* (e.g. 5 Hz) and penalise deviations to stabilise activity.

#### 4  Exploration noise spectrum

* **Current**: white Bernoulli noise (`exploreScale × U(0,1)`).
* **Idea**: switch to *pink noise* (1⁄f) so bursts have structure; or use *Ornstein‑Uhlenbeck* process to model membrane noise.

#### 5  Credit‑assignment window

* **Parameter sweep**: extend `WIN_SIZE_` from 500 → 2 000 passes to integrate sparse reward; compare against sliding‑EMA to keep stability.

#### 6  Read‑outs / diagnostics

* Add online plotting of **eligibility trace histogram**, **effective learning‑rate** (|dw| per synapse), and **firing‑rate CV** to verify signal is getting through.

---

**Next steps**

1. Implement eligibility trace buffer (CPU only to start).
2. Gate reward update with trace × global R.
3. Run A/B with (trace, no‑trace) using identical seeds; monitor `dWrew` and EMA‑loss.

> *If trace variant shows > 10× dWrew within first 5 k reward passes → promote to Metal kernel.*

----------------------------------------------------------------------------------------------

## 2024‑07‑06 – Current status & roadmap toward biologically‑plausible learning

**State of the network**  
Loss has stabilised around **0.17 – 0.18** with sustained teacher performance, but reward‑only windows still fail to reduce error despite:

* output spike floor & refractoriness tweaks  
* 8 × exploration boost and dedicated output budget  
* reward gain ×3 and sign‑gated reward  
* LTP/LTD ratio experiments

Weight updates remain large yet mis‑aligned with targets – pointing to a limitation of the current two‑factor STDP + scalar reward rule.

### Next experiments (biology‑inspired)

| #  | Hypothesis                                       | Planned change                                                                                               | Success criteria                                               |
|----|--------------------------------------------------|--------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------|
| 12 | **Eligibility traces** enable temporal credit    | Add per‑synapse exponentially‑decaying trace (τ ≈ 200 ms); scale ∆w by trace · reward                          | `dWrew` ≥ 10 × baseline; EMA‑Loss < 0.15 within 5 k reward passes |
| 13 | **Three‑factor gating** (dopamine bursts)        | Apply reward only to synapses with `eligible == 1` set by recent pre/post coincidence                          | Negative loss slope; reward hits correlate with eligibility histogram |
| 14 | **Homeostatic firing target** stabilises output  | Penalise deviations from 5 Hz firing with loss term `λ · (f − fₜ)²`                                            | Output CV < 0.5; EMA‑Loss not rising                           |
| 15 | **Structured exploration via OU noise**          | Replace white Bernoulli noise with Ornstein‑Uhlenbeck process (τ ≈ 5 ms, σ ≈ 0.3)                              | Reward spikes show burst structure; higher `dWrew` variance; loss ↓ |
| 16 | **Longer credit window** captures sparse rewards | Extend `WIN_SIZE_` 500 → 2 000; retune EMA smoothing                                                          | Reward delta less noisy; smoother descending loss curve        |

> **Milestone** – If experiments 12‑14 achieve sustained EMA‑Loss ≤ 0.10, promote eligibility‑trace & gating logic to the Metal kernel for full‑speed training.
