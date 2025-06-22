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
#include <chrono>
#include <thread>
#include <iostream>
#include "logger.h"
#include "stimulus-provider.h"
#include "common.h"
#include <chrono>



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
    static std::uniform_real_distribution<float> wIn(0.8f,0.9f), wHH(0.1f,0.2f);

    auto* syn = reinterpret_cast<SynapsePacked*>(b.synapse_buffer()->contents());
    uint64_t idx=0,max=b.n_syn();

    /* dense input→output */
    for(uint32_t i=0;i<b.n_input() && idx<max;++i) {
        std::cout << ".";
        for(uint32_t o=0;o<b.n_output() && idx<max;++o) {
            syn[idx++] = { i, b.n_input()+o, wIn(gen), 0.f };
        }
    }
    std::cout << "X";
    
    if (idx == b.n_input() * b.n_output()) {           // after dense section
        std::vector<float> w(idx);
        memcpy(w.data(), syn, idx * sizeof(float));

        std::nth_element(w.begin(), w.begin()+idx/100,            w.end());
        std::nth_element(w.begin(), w.begin()+idx/2,              w.end());
        std::nth_element(w.begin(), w.begin()+idx*99/100,         w.end());

        std::cout << "weight p01≈" << w[idx/100]
                  << "  p50≈"       << w[idx/2]
                  << "  p99≈"       << w[idx*99/100] << '\n';
    }


    /* sparse hidden */
    std::uniform_int_distribution<uint32_t> hid(
        b.n_input()+b.n_output(), b.n_neuron()-1);

    while(idx<max) {
        if (idx % 1000000 == 0)
            std::cout << 100 * idx / max << "%" << std::endl;
        syn[idx++] = { hid(gen), hid(gen), wHH(gen), 0.f };
    }

    b.synapse_buffer()->didModifyRange(NS::Range(0,max*sizeof(SynapsePacked)));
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

// BrainEngine::run_one_pass – 2025‑06‑21 rev‑B
// ------------------------------------------------------------------
// 1. Monotonic teacher‑rate schedule (1.0 → 0.05 in six steps)
// 2. Exploration cooling starts *immediately* once we enter reward mode
// 3. Δ‑loss reward uses an EMA baseline to avoid first‑window spikes
// 4. Reward clamp tightened to ±0 .08, kGain = 100 for smoother credit
// 5. 1 000‑pass summaries only (no per‑pass spam)
// 6. logger_->accumulate_loss() restored so CSV graphs work again
// ------------------------------------------------------------------
// ────────────────────────────────────────────────────────────────────────
// BrainEngine::run_one_pass  – rev-C  (purity-gated reward, cooler reward magnitude)
// ────────────────────────────────────────────────────────────────────────
std::vector<bool> BrainEngine::run_one_pass()
{
    if (!stim_) return {};
    auto* pool = NS::AutoreleasePool::alloc()->init();

    /* ---------- input & teacher spikes --------------------------- */
    const auto  in       = stim_->nextInput();
    const auto  expected = stim_->nextExpected();
    brain_->inject_inputs(in, INPUT_RATE_HZ);

    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_real_distribution<float> uni(0.f, 1.f);

    auto* lf  = static_cast<uint32_t*>(brain_->last_fired_buffer()->contents());
    uint32_t now = *static_cast<uint32_t*>(brain_->clock_buffer()->contents());

    /* ---------- teacher-rate curriculum -------------------------- */
    static uint64_t passNo      = 0;        ++passNo;
    static float    teacherRate = 1.f;
    if      (passNo <= 10'000) teacherRate = 1.0f;
    else if (passNo <= 15'000) teacherRate = 0.8f;
    else if (passNo <= 25'000) teacherRate = 0.6f;
    else if (passNo <= 35'000) teacherRate = 0.4f;
    else if (passNo <= 45'000) teacherRate = 0.2f;
    else                       teacherRate = 0.05f;

    const uint32_t passFlag = (teacherRate > 0.05f) ? PASS_TEACHER : PASS_REWARD;

    /* ---------- exploration cooling ------------------------------ */
    static float exploreScale = 1.f;
    if (passFlag == PASS_REWARD)
        exploreScale = std::max(0.30f, exploreScale * 0.99997f);

    /* ---------- teacher forcing ---------------------------------- */
    for (uint32_t o = 0; o < nOut_; ++o) {
        float p = expected[o] * teacherRate;
        if (uni(rng) < p && (now - lf[nIn_ + o] > 1))
            lf[nIn_ + o] = now;
    }

    /* ---------- GPU traversal ------------------------------------ */
    auto cb = commandQueue_->commandBuffer();
    brain_->setTeacherRate  (teacherRate);
    brain_->setPassType     (passFlag);
    brain_->setExploreScale (exploreScale);
    brain_->encode_traversal(cb);
    cb->commit();
    cb->waitUntilCompleted();

    /* ---------- outputs & debug snapshot ------------------------- */
    const auto  spikes = brain_->read_outputs();
    const DBG_OUT d    = brain_->read_debug_outputs();

    /* ---------- instantaneous rates ------------------------------ */
    static std::vector<float> rate(nOut_, 0.f);
    const float alpha = 0.5f;
    for (uint32_t i = 0; i < nOut_; ++i)
        rate[i] = (1 - alpha) * rate[i] + alpha * (spikes[i] ? 1.f : 0.f);
    auto smoothRate = rateFilter_.process(rate, dT_SEC);

    for (auto r : smoothRate) maxObserved = std::max(maxObserved, r);
    maxObserved *= PEAK_DECAY;
    for (auto& r : smoothRate) r = std::min(r / maxObserved, 1.f);
    
    static int pass = 0;
    if (pass++ % 100 == 0)
        logger_->log_samples(expected, smoothRate);

    /* ---------- sliding window loss & purity-gated reward -------- */
    static uint32_t winPos = 0;
    static double   emaBas = 0.0;      // EMA baseline for Δ-loss
    static bool     haveBas = false;

    for (uint32_t i = 0; i < nOut_; ++i) spikeWindow_[i] += spikes[i];
    if (++winPos == WIN_SIZE_) {

        /* loss (MSE) */
        double loss = 0.0;
        for (uint32_t i = 0; i < nOut_; ++i) {
            double e = smoothRate[i] - expected[i];
            loss += e * e;
        }
        loss /= nOut_;
        logger_->accumulate_loss(loss);

        /* reward buffer */
        float* rPtr = static_cast<float*>(brain_->reward_buffer()->contents());
        constexpr float kGain   = 15.f;
        constexpr float clampV  = 0.02f;

        /* purity test */
        uint32_t match = 0, wrong = 0;
        for (uint32_t o = 0; o < nOut_; ++o) {
            bool tgt = expected[o] > 0.5f;
            if (spikes[o] &&  tgt) ++match;
            if (spikes[o] && !tgt) ++wrong;
        }
        float signedR = 0.f;
        if (match + wrong > 0) {
            float purity = float(match) / (match + wrong);
            if      (purity >= 0.70f) signedR = +1.f;
            else if (purity <= 0.30f) signedR = -1.f;
        }

        /* Δ-loss baseline */
        if (!haveBas) { emaBas = loss; haveBas = true; }
        else           { emaBas = 0.98 * emaBas + 0.02 * loss; }

        const float rawR = kGain * signedR / (teacherRate + 0.02f);
        *rPtr = std::clamp(rawR, -clampV, clampV);
        brain_->reward_buffer()->didModifyRange({0, sizeof(float)});

        winPos = 0;
    }

    /* ---------- 1 000-pass summary ------------------------------- */
    static uint64_t ctr = 0;
    static double   dwT = 0.0, dwR = 0.0;
    if (passFlag == PASS_TEACHER) dwT += d.dwTeacher * 1e-6;
    else                          dwR += d.dwReward  * 1e-6;

    if (++ctr == 1'000) {
        std::cout << "♥ dwTeach=" << dwT
                  << "  dwRew="   << dwR
                  << "  rHits="   << d.rewardHits
                  << "\n✨ EMA-Loss: " << emaBas
                  << " 🏷 tRate="   << teacherRate
                  << " 🔎 explore=" << exploreScale << "\n";
        dwT = dwR = ctr = 0;
    }

    pool->release();
    return spikes;
}
// ────────────────────────────────────────────────────────────────────────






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
