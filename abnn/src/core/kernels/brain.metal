// brain.metal  –  Monte-Carlo traversal with
//                 • global spike-budget
//                 • Hebbian STDP  (+/-)
//                 • homeostatic weight drift toward a target firing rate
//                 • reward-modulated plasticity (three-factor rule)

#include <metal_stdlib>
using namespace metal;

/* packed synapse record (identical layout on CPU) */
struct SynapsePacked { uint src, dst; float w, pad; };
/* ------------------------------------------------------------------ *
   Debug counters shared between CPU and GPU
   Size = 3 × 4 bytes = 12; round up to 16 for alignment safety.
 * ------------------------------------------------------------------ */
struct DBG
{
    atomic_uint rewardHits;   // reward‑phase kernel launches
    atomic_uint dwTeacher;    // Σ|Δw| teacher/self
    atomic_uint dwReward;     // Σ|Δw| reward
    atomic_uint outSpikes;    // spikes from synapses whose dst is output neuron
};

enum PassType : uint
{
    PASS_TEACHER = 0,
    PASS_REWARD  = 1
};

/* ------------------------------------------------------------
   RNG helper: 32-bit xorshift -> [0,1) float                */
inline float rand01(uint s)
{
    s ^= s << 13;  s ^= s >> 17;  s ^= s << 5;
    return (float)(s & 0xFFFFFF) * (1.0f / 16777216.0f);
}

/* ------------- build-time knobs --------------------------- */
#define BASE_SCALE     2.f
#define REFRACTORY      1u       /* dst silent window [ticks]           */
#define MAX_SPIKES    2048u       /* global budget per kernel pass       */
#define CLOCK_INC       1u       /* add per synapse                      */

#define TARGET_RATE_HZ 1000.0f   /* homeostatic set-point               */
#define HOME_WINDOW_MS    100.0f    // sliding window length in milliseconds
#define TARGET_COUNT      (TARGET_RATE_HZ * HOME_WINDOW_MS * 1e-3f)
#define ETA_HOME      1.0e-4f    /* homeostasis learning rate           */
/* ↓ EXP‑21: calmer reward & lower exploration floor */
#define ETA_REWARD    1.0f           /* ↓  from 1.5  : reduces output jitter               */
#define ETA_REWARD_HID (ETA_REWARD * 0.05f)   /* 5 % of output reward for hidden synapses  */
#define ALPHA_RBAR    0.005f     /* EWMA for running reward average     */
#define ALPHA_RVAR    0.005f    /* EWMA factor for running reward variance */
#define K_TAU_E       0.10f   // faster eligibility‑trace decay
#define ETA_L2        5.0e-4f   /* mild L2 decay for output synapses */
#define kMaxSpikes    2048

#define OUT_CAP        2048u
#define EXPL_FLOOR_OUT 0.30f         /* ↓  from 0.60 : fewer forced output spikes          */

/* ===================================================================== *
   monte_carlo_traversal
   ---------------------------------------------------------------------
   • per-TG clock cache  (tgNow)
   • unique time-stamp per thread (now  = tgNow + tPos.x)
   • reward/debug counters
   • exploration boost that is:
         – linear in w
         – higher (×2) for synapses that end on output neurons
         – scaled by a runtime parameter   exploreScale  (buffer-16)
   • writes pre-synaptic last-fire ONLY when the synapse actually fired
 * ===================================================================== */

kernel void monte_carlo_traversal(
    device       SynapsePacked* syn   [[ buffer(0) ]],
    device atomic_uint*  lastF        [[ buffer(1) ]],
    device atomic_uint*  lastV        [[ buffer(2) ]],          /* per-neuron spike count buffer */
    device atomic_uint*  clock        [[ buffer(3) ]],
    constant uint&       nSyn         [[ buffer(4) ]],
    constant uint&       tau_vis      [[ buffer(5) ]],
    constant uint&       tau_pre      [[ buffer(6) ]],
    constant float&      aLTP         [[ buffer(7) ]],
    constant float&      aLTD         [[ buffer(8) ]],
    constant float&      wMin         [[ buffer(9) ]],
    constant float&      wMax         [[ buffer(10)]],
    device atomic_uint*  budget       [[ buffer(11)]],
    device const float*  reward       [[ buffer(12)]],
    device atomic_float* rBarA        [[ buffer(13)]],
    device atomic_float* rVarA        [[ buffer(14) ]],   /* running reward variance */
    device DBG*          dbg          [[ buffer(15)]],
    constant uint&       passType     [[ buffer(16)]],
    constant float&      exploreScale [[ buffer(17)]],   /*  ◀ new  */
    constant uint&       nInput       [[ buffer(18)]],   /*  ◀ new  */
    constant uint&       nOutput      [[ buffer(19)]],   /*  ◀ new  */
    device float*      eTrace         [[ buffer(20)]],   /* per‑synapse eligibility */
    device const float*  gainBuf      [[ buffer(21) ]],
    device const float*  biasBuf      [[ buffer(22)]],
    constant float&      invEventsPerPass [[ buffer(23) ]],
    uint3  tPos [[thread_position_in_threadgroup]],
    uint3  gPos [[thread_position_in_grid]],
    uint3  tgSz [[threads_per_threadgroup]])
{
    const uint tid = gPos.x;
    if (tid >= nSyn) return;
    
    /* ── shared clock ------------------------------------------------ */
    threadgroup uint tgNow = 0;
    if (tPos.x == 0)
        tgNow = atomic_load_explicit(clock, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint now = tgNow + tPos.x;                  /* unique per thread */

    /* ── debug: reward-hit counter ---------------------------------- */
    if (tPos.x == 0 && passType == PASS_REWARD)
        atomic_fetch_add_explicit(&dbg->rewardHits, 1u, memory_order_relaxed);

    SynapsePacked s = syn[tid];
    
    /* --- eligibility trace (decay) ------------------------------- */
    float trace = eTrace[tid];
    trace *= (1.0f - K_TAU_E);      // simple exponential decay

    bool fromOutNeuron = (s.src >= nInput) && (s.src < nInput + nOutput);

    /* helpers ------------------------------------------------------- */
    bool isOutSyn = (s.dst >= nInput) && (s.dst < nInput + nOutput);

#define ONE_TICK()                       \
    if (tid == 0)                        \
        atomic_fetch_add_explicit(clock, \
            CLOCK_INC, memory_order_relaxed)

    //* quick gates ---------------------------------------------------- */

    uint ld = atomic_load_explicit(&lastF[s.dst], memory_order_relaxed);
    bool dstBlock = (now - ld <= REFRACTORY);

    /* NEW: disable dst block for outputs in reward mode */
    if (dstBlock && !(passType == PASS_REWARD && isOutSyn)) {
        ONE_TICK(); return;
    }


    /* ----- spike probability -------------------------------------- */
    float p;
    if (passType == PASS_REWARD) {
        float pRaw  = s.w * exploreScale * 8.0f;
        float floor = fromOutNeuron ? EXPL_FLOOR_OUT /* 0.60 */ : 0.0f;
        p = clamp(max(pRaw, floor), 0.f, 1.f);
    } else {                                           // PASS_TEACHER
        p = clamp(s.w * s.w * 1.3f, 0.f, 1.f);
    }
    
    /* === per-output gain / bias =================================== */
    if (isOutSyn)           // dst is in output layer
    {
        uint o = s.dst - nInput;            // 0 … nOutput-1
        float gOut = gainBuf[o];
        float bOut = biasBuf[o];
        p = clamp(p * gOut + bOut, 0.0f, 1.0f);
    }

    bool fired = (p > rand01(tid ^ now));
    
    /*  Lazy refill: first thread that sees 0 puts it back to full */
    uint rem   = atomic_load_explicit(&budget[tid], memory_order_relaxed);
    if (rem == 0u)
        atomic_store_explicit(&budget[tid], kMaxSpikes, memory_order_relaxed);

    /* ----- fire-winner race ----------------------- */
    if (fired) {
        uint allow = fromOutNeuron ? OUT_CAP : MAX_SPIKES;
        uint old   = atomic_fetch_sub_explicit(budget, 1u, memory_order_relaxed);
        if (old == 0u || (!fromOutNeuron && old <= OUT_CAP))
            fired = false;
    }

    /* ----- suppress hidden spikes ----------------- */
    if (!fromOutNeuron && passType == PASS_REWARD)
        fired = false;

    /* update trace with fresh Hebbian tag */
    if (fired)
        trace += 1.0f;              // tag this synapse for reward credit

    if (isOutSyn && fired)
        atomic_fetch_add_explicit(&dbg->outSpikes, 1u,
                                  memory_order_relaxed);

    /* plasticity core ------------------------------------------- */
    /* compute dW --------------------------------------------------- */
    float aLTP_eff = aLTP;
    if (passType == PASS_REWARD && isOutSyn)
        aLTP_eff = 0.30f;          // 2× potentiation only on outputs in reward
    
    float ltd = aLTD;
    if (passType == PASS_REWARD && isOutSyn) ltd = 0.0f;   // protect targets
    float dW = fired ? (aLTP * (1.f - s.w))
                     : (-ltd * s.w);

    float cap = isOutSyn ? 0.025f : 0.015f;   // tighter cap for hidden synapses
    dW = clamp(dW, -cap, cap);
    /* --- L2 regularisation on output synapses --------------------- */
    if (isOutSyn)
        dW -= ETA_L2 * s.w;

    float R    = (*reward) * invEventsPerPass;   // reward normalised per‑pass
    float rBar = atomic_load_explicit(rBarA, memory_order_relaxed);
    float rVar = atomic_load_explicit(rVarA, memory_order_relaxed);

    float Rctr  = R - rBar;                          // centre
    float Rnorm = Rctr * rsqrt(rVar + 1e-6f);        // variance‑norm

    float eta = isOutSyn ? ETA_REWARD : ETA_REWARD_HID;
    dW += eta * Rnorm * trace;

    if (tid == 0) {
        float newBar = rBar + ALPHA_RBAR * Rctr;
        float newVar = rVar + ALPHA_RVAR * (Rctr * Rctr - rVar);
        atomic_store_explicit(rBarA, newBar, memory_order_relaxed);
        atomic_store_explicit(rVarA, newVar, memory_order_relaxed);
    }

    /* homeostasis --------------------------------------------------- */
    /* homeostasis: frequency-based sliding window */
    uint preCount  = atomic_load_explicit(&lastV[s.src],  memory_order_relaxed);
    uint postCount = atomic_load_explicit(&lastV[s.dst],  memory_order_relaxed);
    float avgCount = 0.5f * (float(preCount) + float(postCount));
    float relErr   = (TARGET_COUNT - avgCount) / TARGET_COUNT;
    dW += ETA_HOME * relErr * s.w;

    /* debug Δw ------------------------------------------------------ */
    if (tPos.x == 0) {
        uint scaled = uint(fabs(dW) * 1e7f);
        if (passType == PASS_REWARD)
            atomic_fetch_add_explicit(&dbg->dwReward,  scaled,
                                      memory_order_relaxed);
        else
            atomic_fetch_add_explicit(&dbg->dwTeacher, scaled,
                                      memory_order_relaxed);
    }

    /* weight update ------------------------------------------------- */
    s.w = clamp(s.w + dW, wMin, wMax);
    syn[tid] = s;

    // update per-neuron spike count
    if (fired) {
        atomic_fetch_add_explicit(&lastV[s.src], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&lastV[s.dst], 1u, memory_order_relaxed);
    }

    /* timestamps ---------------------------------------------------- */
    if (fired) {
        atomic_store_explicit(&lastF[s.src], now, memory_order_relaxed);
        atomic_store_explicit(&lastF[s.dst], now, memory_order_relaxed);
    }

    /* write back updated eligibility trace */
    eTrace[tid] = trace;

    ONE_TICK();
}




/* ============================================================ */
kernel void renormalise_clock_and_times(
    device atomic_uint* lastF   [[buffer(0)]],
    device atomic_uint* lastVis [[buffer(1)]],
    device atomic_uint* clk     [[buffer(2)]],
    constant uint&      nNeur   [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint base = atomic_load_explicit(clk, memory_order_relaxed);
    if (tid < nNeur) {
        atomic_fetch_sub_explicit(&lastF[tid], base, memory_order_relaxed);
        atomic_store_explicit(&lastVis[tid], 0u,     memory_order_relaxed);
    }
    if (tid == 0) atomic_store_explicit(clk, 0u, memory_order_relaxed);
}
