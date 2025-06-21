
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
