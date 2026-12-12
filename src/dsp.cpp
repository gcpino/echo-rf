#include "echo_rf/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#if defined(ECHO_RF_HAS_FFTW3F)
#include <fftw3.h>
#include <mutex>
#endif

namespace echo_rf {

void fft_1d(std::span<Complex> buf) {
    const size_t n = buf.size();
    if (n <= 1 || (n & (n - 1)) != 0) {
        return;
    }

#if defined(ECHO_RF_HAS_FFTW3F)
    static std::mutex plan_mtx;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(plan_mtx);
        plan = fftwf_plan_dft_1d(
            static_cast<int>(n),
            reinterpret_cast<fftwf_complex*>(buf.data()),
            reinterpret_cast<fftwf_complex*>(buf.data()),
            FFTW_FORWARD,
            FFTW_ESTIMATE
        );
    }
    fftwf_execute(plan);
    {
        std::lock_guard<std::mutex> lock(plan_mtx);
        fftwf_destroy_plan(plan);
    }
#else
    // Bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(buf[i], buf[j]);
        }
    }

    // Iterative Cooley-Tukey radix-2 butterflies
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = -kTwoPi / static_cast<float>(len);
        const Complex wlen{std::cos(ang), std::sin(ang)};
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            Complex w{1.0f, 0.0f};
            for (size_t j = 0; j < half; ++j) {
                const Complex u = buf[i + j];
                const Complex v = buf[i + j + half] * w;
                buf[i + j]        = u + v;
                buf[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
#endif
}

void fftshift_1d(std::span<Complex> buf) {
    const size_t half = buf.size() / 2;
    std::rotate(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(half), buf.end());
}

std::vector<float> hann_window(size_t n) {
    std::vector<float> w(n, 1.0f);
    if (n <= 1) return w;
    for (size_t i = 0; i < n; ++i) {
        w[i] = 0.5f * (1.0f - std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(n - 1)));
    }
    return w;
}

} // namespace echo_rf
