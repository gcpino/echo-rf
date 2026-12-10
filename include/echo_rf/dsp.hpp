#pragma once

#include "echo_rf/math.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace echo_rf {

// In-place 1D forward complex radix-2 FFT (uses FFTW3F when available, otherwise built-in Cooley-Tukey).
// `buf.size()` must be a power of two.
void fft_1d(std::span<Complex> buf);

// Circularly shift zero-frequency bin to center of spectrum.
void fftshift_1d(std::span<Complex> buf);

// Generate length-N Hann window coefficients.
std::vector<float> hann_window(size_t n);

// Convert linear magnitude to dB (clamped at `floor_db`).
inline float mag_to_db(float mag, float floor_db = -120.0f) noexcept {
    return (mag > 1e-12f) ? std::max(floor_db, 20.0f * std::log10(mag)) : floor_db;
}

} // namespace echo_rf
