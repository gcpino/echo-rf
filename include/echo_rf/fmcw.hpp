#pragma once

#include "echo_rf/rf_physics.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace echo_rf {

struct FmcwConfig {
    float    carrier_hz   = 77.0e9f;   // 77 GHz automotive/short-range radar
    float    bandwidth_hz = 1.5e9f;    // 1.5 GHz -> dR = c / (2B) = 0.10 m
    float    chirp_s      = 40.0e-6f;  // 40 us chirp duration
    uint32_t num_samples  = 256;       // Fast-time samples per chirp (power of 2)
    uint32_t num_chirps   = 64;        // Slow-time chirps per frame (power of 2)
    float    noise_std    = 1e-6f;     // Additive complex Gaussian receiver noise

    constexpr float wavelength_m() const noexcept { return kC0 / carrier_hz; }
    constexpr float slope_hz_per_s() const noexcept { return bandwidth_hz / chirp_s; }
    constexpr float sample_rate_hz() const noexcept { return static_cast<float>(num_samples) / chirp_s; }
    constexpr float range_res_m() const noexcept { return kC0 / (2.0f * bandwidth_hz); }
    constexpr float max_range_m() const noexcept {
        return range_res_m() * static_cast<float>(num_samples / 2);
    }
    constexpr float vel_res_mps() const noexcept {
        return wavelength_m() / (2.0f * static_cast<float>(num_chirps) * chirp_s);
    }
    constexpr float max_unambiguous_vel_mps() const noexcept {
        return wavelength_m() / (4.0f * chirp_s);
    }
};

struct DetectedTarget {
    float    range_m    = 0.0f;
    float    velocity_mps = 0.0f;
    float    power_db   = -120.0f;
    uint32_t range_bin  = 0;
    uint32_t doppler_bin = 0;
};

struct RangeDopplerMap {
    uint32_t           num_range_bins   = 0; // num_samples / 2 (positive beat frequencies)
    uint32_t           num_doppler_bins = 0; // num_chirps (fftshifted: [-v_max, +v_max))
    std::vector<float> power_db;             // Row-major [doppler_bin * num_range_bins + range_bin]
    FmcwConfig         cfg;

    float at(uint32_t d, uint32_t r) const noexcept {
        return power_db[static_cast<size_t>(d) * num_range_bins + r];
    }
};

// Synthesize coherent FMCW beat-signal matrix [num_chirps x num_samples] from ray-traced returns.
std::vector<Complex> synthesize_fmcw_iq(std::span<const RadarReturn> returns,
                                        const FmcwConfig& cfg,
                                        uint64_t noise_seed = 42);

// Run 2D Hann-windowed Range-Doppler FFT processing on the synthesized I/Q frame.
RangeDopplerMap process_range_doppler(std::span<const Complex> iq_frame, const FmcwConfig& cfg);

// Extract top local-maxima targets above `threshold_below_peak_db` (e.g. 20 dB below global peak).
std::vector<DetectedTarget> detect_rd_targets(const RangeDopplerMap& map,
                                              float threshold_below_peak_db = 20.0f,
                                              size_t max_targets = 8);

struct CfarConfig {
    uint32_t guard_r      = 2;     // Guard cells per side in range
    uint32_t guard_d      = 1;     // Guard cells per side in Doppler
    uint32_t train_r      = 6;     // Training cells per side in range
    uint32_t train_d      = 3;     // Training cells per side in Doppler
    float    threshold_db = 14.0f; // Offset above local linear-power training mean [dB]
    size_t   max_targets  = 16;
};

// Adaptive 2D Cell-Averaging CFAR detector with circular Doppler wrap and 3x3 peak clustering.
std::vector<DetectedTarget> detect_rd_cfar(const RangeDopplerMap& map,
                                           const CfarConfig& cfg = {});

// Time-frequency Micro-Doppler spectrogram (STFT of a slow-time complex echo stream).
struct MicroDopplerSpectrogram {
    uint32_t           num_frames       = 0; // Time axis (columns)
    uint32_t           num_doppler_bins = 0; // Velocity axis (rows, fftshifted)
    float              prf_hz           = 0.0f;
    float              carrier_hz       = 0.0f;
    std::vector<float> power_db;             // Row-major [doppler_bin * num_frames + frame_idx]

    float max_vel_mps() const noexcept {
        return (carrier_hz > 0.0f) ? (kC0 * prf_hz / (4.0f * carrier_hz)) : 0.0f;
    }
};

// Compute a Hann-windowed STFT Micro-Doppler spectrogram (window_len must be a power of 2).
MicroDopplerSpectrogram compute_micro_doppler_stft(std::span<const Complex> slow_time,
                                                   uint32_t window_len,
                                                   uint32_t hop_len,
                                                   float prf_hz,
                                                   float carrier_hz);

} // namespace echo_rf
