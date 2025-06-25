// brain-engine.cpp – reward-modulated ABNN with teacher forcing
// ======================================================================

#include "brain-engine.h"
#include "brain.h"                 //  <-- needed for SynapsePacked & members
#include <random>                  //  <-- std::mt19937, distributions
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <limits.h>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <thread>
#include <iostream>
#include "logger.h"
#include "stimulus-provider.h"
#include "common.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <deque>          //  <-- for VAR‑stability history buffer


constexpr float TEACHER_FLOOR  = 0.005f;   // EXP‑14: lower floor → less injected noise
constexpr float TEACHER_RATE_FLOOR = 0.05f;   // minimum allowed teacherRate
constexpr uint64_t MIN_BATCHES = 5'000;

namespace fs = std::filesystem;

int step = 0;
static auto tPrev = std::chrono::steady_clock::now();

/* helpers for paths ---------------------------------------------------- */
static fs::path data_path(const std::string& f){ return fs::current_path()/f; }
static fs::path bundle_resource(const std::string& f){
    char exe[PATH_MAX]; uint32_t n=sizeof(exe); _NSGetExecutablePath(exe,&n);
    return fs::canonical(exe).parent_path().parent_path()/ "Resources"/f;}

inline int clamp(float x, float min, float max) {
    if (x > max) return max;
    if (x < min) return min;
    return x;
}

inline double max(double x, double y) {
    return x > y ? x : y;
}

/* random graph --------------------------------------------------------- */
static void build_random_graph(Brain& b)
{
    static std::mt19937 gen(1);
    // input→output weights
    static std::uniform_real_distribution<float> wIn(0.8f, 0.9f);
    // hidden→hidden weights
    static std::uniform_real_distribution<float> wHH(0.1f, 0.2f);
    // uniform [0,1) for all our probability tests
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    auto* syn = reinterpret_cast<SynapsePacked*>(b.synapse_buffer()->contents());
    uint64_t idx = 0, max = b.n_syn();

    // 1) Fully connect inputs→outputs
    for (uint32_t i = 0; i < b.n_input() && idx < max; ++i) {
        std::cout << ".";
        for (uint32_t o = 0; o < b.n_output() && idx < max; ++o) {
            syn[idx++] = { i, b.n_input() + o, wIn(gen), 0.f };
        }
    }
    std::cout << "X\n";

    // 2) Position all hidden neurons on [0,1]
    const uint32_t hidStart = b.n_input() + b.n_output();
    const uint32_t hidCount = b.n_neuron() - hidStart;
    std::vector<float> position(hidCount);
    for (uint32_t h = 0; h < hidCount; ++h) {
        position[h] = float(h) / float(hidCount - 1);
    }

    // 3) Now fill remaining synapses among hidden units,
    //    but accept each with probability ∝ 1/(d²+1)
    while (idx < max) {
        // pick two hidden neurons at random
        uint32_t pre  = hidStart + (gen() % hidCount);
        uint32_t post = hidStart + (gen() % hidCount);

        // compute inverse‐square distance
        float d = position[pre - hidStart] - position[post - hidStart];
        float p = 1.0f / (d*d + 1.0f);

        if (uni(gen) < p) {
            syn[idx++] = { pre, post, wHH(gen), 0.f };
        }
        // else: reject and try again
        
        if (idx % 1000 == 0)
            std::cout << 100.0 * idx / max << "%" << std::endl;
    }

    b.synapse_buffer()->didModifyRange(NS::Range(0, max * sizeof(SynapsePacked)));
}


/* ctor / dtor ---------------------------------------------------------- */
BrainEngine::BrainEngine(MTL::Device* dev,
                         uint32_t nIn, uint32_t nOut,
                         uint32_t events)
: device_(dev->retain()),
  nIn_(nIn), nOut_(nOut), eventsPerPass_(events),
  spikeWindow_(nOut,0)
{
    commandQueue_ = device_->newCommandQueue();
    defaultLib_   = device_->newDefaultLibrary();

    brain_ = std::make_unique<Brain>(nIn_, nOut_, NUM_HIDDEN, NUM_SYN, eventsPerPass_);
    brain_->build_pipeline(device_, defaultLib_);
    brain_->build_buffers (device_);

    logger_ = std::make_unique<Logger>(nIn_, nOut_);

    if(!load_model()) {
        std::cout<<"🆕  building random graph…\n";
        build_random_graph(*brain_); save_model();
    }
}

BrainEngine::~BrainEngine(){
    stop_async();
    if(commandQueue_)commandQueue_->release();
    if(defaultLib_)  defaultLib_->release();
    if(device_)      device_->release(); }

/* model I/O ------------------------------------------------------------ */
bool BrainEngine::load_model(const std::string& nm){
    try {
        fs::path rw=data_path(nm.empty()?"model.bnn":nm);
        fs::path ro=bundle_resource("model.bnn");
        fs::path f = fs::exists(rw)? rw: ro;
        if(!fs::exists(f)) return false;
        std::ifstream is(f,std::ios::binary);
        if(!is) return false;
        brain_->load(is); std::cout<<"✅ loaded \""<<f<<"\"\n"; return true;
    } catch (std::exception* e){
        return false;
    }
}

bool BrainEngine::save_model(const std::string& nm) const{
    fs::path p=data_path(nm.empty()?"model.bnn":nm);
    std::ofstream os(p,std::ios::binary); if(!os) return false;
    brain_->save(os); std::cout<<"💾 saved → \""<<p<<"\"\n"; return true;}

/* stimulus ------------------------------------------------------------- */
void BrainEngine::set_stimulus(std::shared_ptr<StimulusProvider> s){ stim_=std::move(s); }

// BrainEngine::run_one_pass – 2025‑06‑21 rev‑C
// ------------------------------------------------------------------
// 1. Monotonic teacher‑rate schedule (1.0 → 0.05 in six steps)
// 2. Exploration cooling starts *immediately* once we enter reward mode
// 3. Δ‑loss reward uses an EMA baseline to avoid first‑window spikes
// 4. Reward gain ↓7×  (kGain 15)  & clamp ±0 .02 – stops runaway dwRew
// 5. 1 000‑pass summaries only (no per‑pass spam)
// 6. logger_->accumulate_loss() restored so CSV graphs work again
// ------------------------------------------------------------------
std::vector<bool> BrainEngine::run_one_pass()
{
    if (!stim_) return {};
    auto* pool = NS::AutoreleasePool::alloc()->init();
    
    static float    exploreScale    = 1.0f;          // current exploration gain
    static bool     varStable       = false;         // flips once variance converges
    constexpr float COOL_RATE = 0.99998f;      // slower cooling – keeps exploration useful

    /* ---------- input & teacher spikes --------------------------- */
    const auto  in       = stim_->nextInput();
    const auto  expected = stim_->nextExpected();
    brain_->inject_inputs(in, INPUT_RATE_HZ);

    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_real_distribution<float> uni(0.f, 1.f);

    auto* lf  = static_cast<uint32_t*>(brain_->last_fired_buffer()->contents());
    uint32_t now = *static_cast<uint32_t*>(brain_->clock_buffer()->contents());

    /* ---------- teacher‑rate curriculum -------------------------- */
    static uint64_t rewardBatchesSeen = 0;   // counts batches with hits>0
    static uint64_t passNo = 0;
    ++passNo;
    static float  teacherRate = 1.0f;   // start fully supervised

    // ---------- curriculum step (slower) ------------------------------
    // Every 3 000 passes reduce the teacher pressure by 5 %,
    // but never let it fall below TEACHER_RATE_FLOOR.
    if (passNo % 3000 == 0 && teacherRate > TEACHER_RATE_FLOOR) {
        teacherRate = std::max(teacherRate * 0.95f, TEACHER_RATE_FLOOR);
    }

    bool lock = rewardBatchesSeen < MIN_BATCHES
                && passNo < 20'000;          // ← add this clause

    teacherRate = lock ? 1.0f : teacherRate;

    const uint32_t passFlag = (teacherRate >= 0.4f) ? PASS_TEACHER : PASS_REWARD;

    /* ---------- exploration scale (cooling) ---------------------- */
    static uint64_t rewardPasses = 0;
    if (!varStable) {
        // Hold exploration high until variance converges
        exploreScale = std::max(exploreScale, 0.90f);
    } else if (passFlag == PASS_REWARD) {
        ++rewardPasses;

        const bool freezeExploration = rewardBatchesSeen > 20'000;
        if (freezeExploration) {
            /* keep some stochasticity but stop further cooling */
            exploreScale = std::max(0.40f, exploreScale);
        } else if (rewardPasses > 1'000) {         // 1 k‑pass grace period
            exploreScale = std::max(0.20f, exploreScale * COOL_RATE);
        }
    }

    for (uint32_t o = 0; o < nOut_; ++o)
    {
        // Normalise into [0..1] then scale by teacherRate
        float p = (expected[o] / EXPECTED_MAX) * teacherRate;

        // Add a floor so every class still gets a few teacher spikes
        p = std::clamp(p + TEACHER_FLOOR, 0.0f, 1.0f);

        if (uni(rng) < p && (now - lf[nIn_ + o] > 1))
            lf[nIn_ + o] = now;
    }
    
    


    /* ---------- GPU traversal ------------------------------------ */
    auto cb = commandQueue_->commandBuffer();
    brain_->setTeacherRate  (teacherRate);
    brain_->setPassType     (passFlag);
    brain_->setExploreScale (exploreScale);
    brain_->encode_traversal(cb);
    cb->commit(); cb->waitUntilCompleted();

    /* ---------- outputs & debug snapshot ------------------------- */
    const auto  spikes = brain_->read_outputs();
    const DBG_OUT d    = brain_->read_debug_outputs();

    /* ---------- exploration guard‑rail ------------------------------- *
       If we see an unusually large burst of output spikes during reward
       mode we damp the exploration factor quickly to prevent runaway
       activation.  The lower bound keeps some stochasticity alive so we
       don’t freeze learning entirely.
     * ----------------------------------------------------------------- */
    if (passFlag == PASS_REWARD && d.outSpikes > nOut_ * 150) {
        exploreScale = std::max(0.30f, exploreScale * 0.85f);   // quick damp
    }
    exploreScale = std::clamp(exploreScale, 0.30f, 1.0f);

    // Track reward‑eligible batches for teacher‑rate lock
    if (passFlag == PASS_REWARD && d.rewardHits > 0)
        ++rewardBatchesSeen;

    if (passNo % 100 == 0) {
        std::cout << "hits=" << d.rewardHits
                  << "  dWteach=" << d.dwTeacher * 1e-6
                  << "  dWrew="   << d.dwReward * 1e-6
                  << std::endl;
    }

    /* ---------- smooth instantaneous firing rates ---------------- */
    static std::vector<float> rate(nOut_, 0.f);
    constexpr float alpha = 0.5f;
    for (uint32_t i = 0; i < nOut_; ++i)
        rate[i] = (1 - alpha) * rate[i] + alpha * (spikes[i] ? 1.f : 0.f);
    auto smoothRate = rateFilter_.process(rate, dT_SEC);
    
    
    /* --- adaptive Z‑score rescaling (robust to outliers) ---------- */
    static float mu = 0.f, sigma2 = 1.f;          // EWMA mean & variance
    constexpr float Z_ALPHA = 0.01f;              // ≈100‑pass half‑life
    constexpr float SIGMA_SCALE = 1.5f;           // option‑A: stretch dynamic range

    /* compute mean and variance of current rates */
    float m = std::accumulate(smoothRate.begin(), smoothRate.end(), 0.f)
              / static_cast<float>(nOut_);
    float v = 0.f;
    for (auto r : smoothRate) v += (r - m) * (r - m);
    v /= static_cast<float>(nOut_);

    /* update running statistics */
    mu     = (1.f - Z_ALPHA) * mu     + Z_ALPHA * m;
    sigma2 = (1.f - Z_ALPHA) * sigma2 + Z_ALPHA * v;
    float sigma = std::sqrt(sigma2) + 1e-6f;      // avoid div‑by‑zero

    /* map roughly ±1.5 σ into [0,1] via tanh for graceful saturation */
    for (auto& r : smoothRate) {
        float z = (r - mu) / (SIGMA_SCALE * sigma);   // ±1.5σ → ±1
        r = 0.5f * EXPECTED_MAX * (std::tanh(z) + 1.f);              // 0 … 1
    }
    
    
    
    static int pass = 0;
    if (pass++ % 100 == 0)
        logger_->log_samples(expected, smoothRate);

    /* ---------- loss, reward & sliding window -------------------- */
    static double baselineEMA = 0.0;  // reward baseline
    // track last-window noise stats
    static float lastVarSpike = 0.0f;
    static float lastNoiseMultiplier = 1.0f;
    static bool   baselineInit = false;
    static uint32_t winPos = 0;
    static float    emaVar          = 0.0f;          // running EMA of varS
    static std::deque<float> emaVarHist;             // last‑30 EMA values
    static float kGain = 1.5f;              // mutable to allow guard‑rail throttling
    constexpr float kGainBase = 5.0f;              // base gain when tRate = 1
    static double bestEmaLoss   = std::numeric_limits<double>::max();
    static bool   inCooldown    = false;
    static uint32_t cooldownCtr = 0;

    // Accumulate spikes over the window
    for (uint32_t i = 0; i < nOut_; ++i)
        spikeWindow_[i] += spikes[i];

    if (++winPos == WIN_SIZE_) {
        // Compute MSE loss over the window
        double loss = 0.0;
        for (uint32_t i = 0; i < nOut_; ++i) {
            double e = smoothRate[i] - expected[i];
            loss += e * e;
        }
        loss /= nOut_;

        // Prepare reward pointer
        float* rPtr = static_cast<float*>(brain_->reward_buffer()->contents());

        if (!baselineInit) {
            // Initialize EMA baseline on first window
            baselineEMA = loss;
            baselineInit = true;
            *rPtr = 0.0f;
        } else {
            // increase EMA responsiveness to reflect recent loss
            constexpr float baselineAlpha = 0.1f;
            double     prevEMA = baselineEMA;
            baselineEMA = (1.0f - baselineAlpha) * baselineEMA + baselineAlpha * loss;
            std::cout << " rawLoss: " << loss << std::endl;
            /* use previous EMA so delta reflects *full* improvement */
            double delta = prevEMA - loss;       // positive = improvement

            /* make reward punchier as teacher pressure drops */
            kGain = std::min(15.0f,
                             kGainBase / std::sqrt(std::max(teacherRate, 0.001f)));

            /* --- reward gain guard‑rail --------------------------- */
            if (baselineEMA < bestEmaLoss) bestEmaLoss = baselineEMA;
            if (!inCooldown && baselineEMA > 1.15 * bestEmaLoss) {
                kGain       *= 0.25f;          // throttle to 25 %
                inCooldown   = true;
                cooldownCtr  = 5'000;          // events, not passes
            }
            if (inCooldown) {
                if (cooldownCtr-- == 0) {      // restore when timer expires
                    kGain      *= 4.0f;
                    inCooldown  = false;
                }
            }

            float rawReward = static_cast<float>(kGain * delta);

            // ▼ EXP‑12 begin ─────────────────────────────────────────────
            /* --- accumulate teacher counts over the same window ------ */
            static std::vector<float> targetWin(nOut_, 0.f);
            for (uint32_t i = 0; i < nOut_; ++i)
                targetWin[i] += expected[i];          // teacher ∈ [0,1]

            /* --- compute var/cov ------------------------------------- */
            float sumS  = 0.f, sumT = 0.f;
            for (uint32_t i = 0; i < nOut_; ++i){
                sumS += spikeWindow_[i];
                sumT += targetWin  [i];
            }
            float meanS = sumS / nOut_;
            float meanT = sumT / nOut_;

            float varS = 0.f, varT = 0.f, covST = 0.f;
            for (uint32_t i = 0; i < nOut_; ++i){
                float ds = spikeWindow_[i] - meanS;
                float dt = targetWin  [i] - meanT;
                varS   += ds * ds;
                varT   += dt * dt;
                covST  += ds * dt;
                /* reset buffers for next window */
                spikeWindow_[i] = 0;
                targetWin  [i] = 0;
            }
            varS /= nOut_;  varT /= nOut_;  covST /= nOut_;

            /* ---  VAR‑stability gate  ------------------------------------ */
            constexpr float VAR_ALPHA      = 0.10f;              // EMA smoothing
            constexpr size_t VAR_WINDOW_SZ = 30;                 // history length
            emaVar = (1.0f - VAR_ALPHA) * emaVar + VAR_ALPHA * varS;
            emaVarHist.push_back(emaVar);
            if (emaVarHist.size() > VAR_WINDOW_SZ)
                emaVarHist.pop_front();

            if (emaVarHist.size() == VAR_WINDOW_SZ && !varStable) {
                float vMin = *std::min_element(emaVarHist.begin(), emaVarHist.end());
                float vMax = *std::max_element(emaVarHist.begin(), emaVarHist.end());
                float vMean = std::accumulate(emaVarHist.begin(), emaVarHist.end(), 0.f) / VAR_WINDOW_SZ;
                if ((vMax - vMin) / (vMean + 1e-6f) < 0.10f)      // <10 % spread
                    varStable = true;
            }

            float corr = covST / (std::sqrt(varS*varT) + 1e-6f);   // ‑1…1 true sign
            float corrMult = std::clamp(corr, -1.f, 1.f);          // keep sign

            std::cout << "🔗 corr=" << std::fixed << std::setprecision(3)
                      << corr << "  mult=" << corrMult << std::endl;

            lastVarSpike        = varS;      // keep some stats for logger
            lastNoiseMultiplier = corrMult;

            float adjustedReward = rawReward * corrMult;
            
            if (adjustedReward < 0) adjustedReward *= 0.25f;
            
            *rPtr = std::clamp(adjustedReward, -0.5f, 0.5f);    // wider clamp – allow stronger reward signal
            // ▲ EXP‑12 end ──────────────────────────────────────────────
        }

        //brain_->reward_buffer()->didModifyRange({0, sizeof(float)});

        /* =========================================================
           Output‑layer gain / bias auto‑calibration (noise reducer)
           ---------------------------------------------------------
           A slow EW gradient step nudges each output's affine
           transform  y = g*x + b  so that mean spike‑rate matches
           the teacher target.  This reduces static bias and helps
           reward‑mode convergence without affecting hidden weights.
         ========================================================= */
        {
            static std::vector<float> gainBufCPU(nOut_, 1.0f);
            static std::vector<float> biasBufCPU(nOut_, 0.0f);
            constexpr float LR_GAIN = 1e-4f;   // EXP‑21: halve step – smoother bias/gain
            constexpr float LR_BIAS = 1e-4f;

            for (uint32_t i = 0; i < nOut_; ++i) {
                float err  = expected[i] - smoothRate[i];   // signed
                /* multiplicative update for gain keeps sign positive */
                gainBufCPU[i] += LR_GAIN * err * smoothRate[i];
                biasBufCPU[i] += LR_BIAS * err;

                /* keep parameters in reasonable range */
                gainBufCPU[i] = std::clamp(gainBufCPU[i], 0.5f, 2.0f);
                biasBufCPU[i] = std::clamp(biasBufCPU[i], -5.0f, 5.0f);
            }

            /* copy to GPU buffers */
            std::memcpy(brain_->gain_buffer()->contents(),
                        gainBufCPU.data(),
                        nOut_ * sizeof(float));
            std::memcpy(brain_->bias_buffer()->contents(),
                        biasBufCPU.data(),
                        nOut_ * sizeof(float));
            //brain_->gain_buffer()->didModifyRange({0, nOut_ * sizeof(float)});
            //brain_->bias_buffer()->didModifyRange({0, nOut_ * sizeof(float)});
        }

        logger_->accumulate_loss(baselineEMA, teacherRate);
        winPos = 0;
    }

    /* ---------- 1 000‑pass summary to std::cout ------------------ */
    static uint64_t summaryCtr = 0;
    static double   accTeach   = 0.0, accRew = 0.0;
    if (passFlag == PASS_TEACHER) accTeach += d.dwTeacher * 1e-6;
    else                          accRew   += d.dwReward  * 1e-6;
    if (++summaryCtr == 100) {
        std::cout << "♥ pass " << passNo
                  << " dwTeach=" << accTeach
                  << "  dwRew="   << accRew
                  << "  outSpikes="   << d.outSpikes
                  << "  rHits="   << d.rewardHits
                  << "\n✨ EMA-Loss: "  << std::fixed << std::setprecision(6) << baselineEMA
                  << " 🏷 tRate=" << teacherRate
                  << " 🏷 kGain=" << kGain
                  << " 🔎 explore="  << exploreScale
                  << " reward batches=" << rewardBatchesSeen
                  << " passFlag=" << passFlag
                  << " 🔉 var=" << lastVarSpike
                  << " mult=" << lastNoiseMultiplier
                  << std::endl;
        accTeach = accRew = summaryCtr = 0;
    }

    pool->release();
    return spikes;
}






/* async loop ----------------------------------------------------------- */
void BrainEngine::start_async(){
    if(running_.load()||!stim_) return;
    running_.store(true);
    worker_=std::thread([this]{
        while(running_.load()){
            run_one_pass();
        }
    });
    std::cout<<"▶️ Engine async loop started\n";
}

void BrainEngine::stop_async(){
    if(!running_.load()) return;
    running_.store(false);
    if(worker_.joinable()) worker_.join();
    std::cout<<"⏹️ Engine async loop stopped\n";
}

