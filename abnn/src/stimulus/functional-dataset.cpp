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

/* advance phase and return new inputvector */
std::vector<float> FunctionalDataset::nextInput()
{
    std::vector<float> v(nInput_);
    
    static std::mt19937_64 rng{std::random_device{}()};
    static uint64_t passCtr = 0;
    
    /* advance phase: phase = phase + f * dt  (wrap at 1.0) */
    phase_ += fHz_ * dt_;
    if (phase_ > 1.0) phase_ -= 1.0;
    tSec_  += dt_;
    
    
    if (++passCtr % 1000 == 0)         // new phase every 1k passes
        phase_ = std::uniform_real_distribution<float>(0.f, 2*M_PI)(rng);

    for (uint32_t i = 0; i < nInput_; ++i) {
        double x = static_cast<double>(i) / nInput_;           /* 0‒1 */
        float s = funcInput_((float)(2.0 * M_PI * (x + phase_)));
        v[i] = s;
    }
    return v;
}


std::vector<float> FunctionalDataset::nextExpected()
{
    std::vector<float> v(nOutput_);

    for (uint32_t i = 0; i < nOutput_; ++i) {
        double x = static_cast<double>(i) / nOutput_;           /* 0‒1 */
        double s = funcExpected_(2.0 * M_PI * (x + phase_));
        v[i] = s;
    }
    return v;
}
