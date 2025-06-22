#include "functional-dataset.h"
#include <cmath>     /* std::sin, M_PI */
#include "stimulus-provider.h"

#include <random>

/* ctor initialises parameters */
FunctionalDataset::FunctionalDataset(uint32_t nInput,
                                     uint32_t nOutput,
                                     double dtSec,
                                     double freqHz,
                                     std::function<float(float)> funcInput,
                                     std::function<float(float)> funcExpected)
: nInput_ (nInput)
, nOutput_(nOutput)
, funcInput_(funcInput)
, funcExpected_(funcExpected)
, dt_     (dtSec)
, fHz_    (freqHz)
, phase_  (0.0)
, tSec_   (0.0)
{
}

/* advance phase and return new input vector ------------------------- */
std::vector<float> FunctionalDataset::nextInput()
{
    constexpr uint32_t SWEEP_LEN = 4000;      // passes for 0 → 2π sweep
    static uint64_t passCtr = 0;

    /* ---- deterministically sweep phase --------------------------- */
    phase_ = (4.0 * M_PI * (passCtr % SWEEP_LEN)) / double(SWEEP_LEN);

    /* ---- (optional) stochastic jump every 1k passes --------------
    static std::mt19937_64 rng{std::random_device{}()};
    if ((passCtr % 1000) == 0)
        phase_ = std::uniform_real_distribution<double>(0.0, 2.0 * M_PI)(rng);
    ---------------------------------------------------------------- */

    ++passCtr;

    /* generate input vector --------------------------------------- */
    std::vector<float> v(nInput_);
    for (uint32_t i = 0; i < nInput_; ++i) {
        double x = double(i) / nInput_;                // 0‒1 position
        v[i] = funcInput_(float(2.0 * M_PI * x + phase_));
    }
    return v;
}

/* return expected output vector ------------------------------------ */
std::vector<float> FunctionalDataset::nextExpected()
{
    std::vector<float> v(nOutput_);
    for (uint32_t i = 0; i < nOutput_; ++i) {
        double x = double(i) / nOutput_;
        v[i] = funcExpected_(float(2.0 * M_PI * x + phase_));
    }
    return v;
}
