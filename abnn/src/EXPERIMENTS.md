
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
