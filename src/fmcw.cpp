#include "echo_rf/fmcw.hpp"
#include "echo_rf/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace echo_rf {

std::vector<Complex> synthesize_fmcw_iq(std::span<const RadarReturn> returns,
                                        const FmcwConfig& cfg,
                                        uint64_t noise_seed) {
    const size_t nc = cfg.num_chirps;
    const size_t ns = cfg.num_samples;
    if (nc == 0 || ns == 0 || cfg.chirp_s <= 0.0f || cfg.bandwidth_hz <= 0.0f || cfg.carrier_hz <= 0.0f) {
        return {};
    }
    std::vector<Complex> iq(nc * ns, Complex{0.0f, 0.0f});

    const float slope = cfg.slope_hz_per_s();
    const float dt    = 1.0f / cfg.sample_rate_hz();
    const float tc    = cfg.chirp_s;
    const float fc    = cfg.carrier_hz;

    // Synthesize coherent beat signal using incremental complex phasor rotations
    for (const auto& ret : returns) {
        const float tau = ret.two_way_path_m / kC0;
        const float f_beat = slope * tau;                             // Range beat frequency [Hz]
        const float f_dopp = (2.0f * fc * ret.radial_vel_mps) / kC0;  // Doppler frequency [Hz]

        const float dphi_fast = kTwoPi * f_beat * dt;
        const float dphi_slow = kTwoPi * f_dopp * tc;
        // Wrap high-frequency carrier phase in double to preserve fractional radians at long range
        constexpr double kTwoPiD = 6.283185307179586476925286766559;
        const float phi0 = static_cast<float>(
            std::fmod(kTwoPiD * static_cast<double>(fc) * static_cast<double>(tau), kTwoPiD)
        );

        const Complex step_fast{std::cos(dphi_fast), std::sin(dphi_fast)};
        const Complex step_slow{std::cos(dphi_slow), std::sin(dphi_slow)};
        Complex base = ret.weight * Complex{std::cos(phi0), std::sin(phi0)};

        for (size_t m = 0; m < nc; ++m) {
            Complex phasor = base;
            Complex* row = &iq[m * ns];
            for (size_t n = 0; n < ns; ++n) {
                row[n] += phasor;
                phasor *= step_fast;
            }
            base *= step_slow;
        }
    }

    if (cfg.noise_std > 0.0f) {
        std::mt19937_64 rng(noise_seed);
        std::normal_distribution<float> dist(0.0f, cfg.noise_std);
        for (auto& s : iq) {
            s += Complex{dist(rng), dist(rng)};
        }
    }

    return iq;
}

RangeDopplerMap process_range_doppler(std::span<const Complex> iq_frame, const FmcwConfig& cfg) {
    const uint32_t nc = cfg.num_chirps;
    const uint32_t ns = cfg.num_samples;
    const uint32_t nr = ns / 2;

    RangeDopplerMap map{};
    map.num_range_bins   = nr;
    map.num_doppler_bins = nc;
    map.cfg              = cfg;
    map.power_db.assign(static_cast<size_t>(nc) * nr, -120.0f);

    auto is_pow2 = [](uint32_t v) noexcept { return v > 1 && (v & (v - 1)) == 0; };
    if (!is_pow2(ns) || !is_pow2(nc) || iq_frame.size() < static_cast<size_t>(nc) * ns) {
        map.num_range_bins   = 0;
        map.num_doppler_bins = 0;
        map.power_db.clear();
        return map;
    }

    const auto win_fast = hann_window(ns);
    const auto win_slow = hann_window(nc);

    // Step 1: Windowed Range FFT per chirp
    std::vector<Complex> range_mat(static_cast<size_t>(nc) * nr);
    std::vector<Complex> row_buf(ns);
    for (uint32_t m = 0; m < nc; ++m) {
        for (uint32_t n = 0; n < ns; ++n) {
            row_buf[n] = iq_frame[static_cast<size_t>(m) * ns + n] * win_fast[n];
        }
        fft_1d(row_buf);
        for (uint32_t r = 0; r < nr; ++r) {
            range_mat[static_cast<size_t>(m) * nr + r] = row_buf[r];
        }
    }

    // Step 2: Windowed Doppler FFT + fftshift per range bin
    std::vector<Complex> col_buf(nc);
    const float norm = 1.0f / static_cast<float>(ns * nc);
    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t m = 0; m < nc; ++m) {
            col_buf[m] = range_mat[static_cast<size_t>(m) * nr + r] * win_slow[m];
        }
        fft_1d(col_buf);
        fftshift_1d(col_buf);
        for (uint32_t d = 0; d < nc; ++d) {
            map.power_db[static_cast<size_t>(d) * nr + r] = mag_to_db(std::abs(col_buf[d]) * norm);
        }
    }

    return map;
}

namespace {

// 3x3 strict local-maximum check with circular Doppler wrap-around.
bool is_local_max_3x3(const RangeDopplerMap& map, uint32_t d, uint32_t r) noexcept {
    const int nd = static_cast<int>(map.num_doppler_bins);
    const float val = map.at(d, r);
    for (int dd = -1; dd <= 1; ++dd) {
        const uint32_t d_nb = static_cast<uint32_t>(((static_cast<int>(d) + dd) % nd + nd) % nd);
        for (int dr_i = -1; dr_i <= 1; ++dr_i) {
            if (dd == 0 && dr_i == 0) continue;
            if (map.at(d_nb, static_cast<uint32_t>(static_cast<int>(r) + dr_i)) > val) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

std::vector<DetectedTarget> detect_rd_targets(const RangeDopplerMap& map,
                                              float threshold_below_peak_db,
                                              size_t max_targets) {
    const uint32_t nd = map.num_doppler_bins;
    const uint32_t nr = map.num_range_bins;
    if (nd == 0 || nr < 4 || map.power_db.size() < static_cast<size_t>(nd) * nr) return {};

    const float global_peak = *std::max_element(
        map.power_db.begin(), map.power_db.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(nd) * nr));
    const float thresh      = global_peak - threshold_below_peak_db;

    const float dr    = map.cfg.range_res_m();
    const float dv    = map.cfg.vel_res_mps();
    const int half_d  = static_cast<int>(nd / 2);

    std::vector<DetectedTarget> peaks;
    for (uint32_t d = 0; d < nd; ++d) {
        for (uint32_t r = 2; r + 1 < nr; ++r) {
            const float val = map.at(d, r);
            if (val < thresh || !is_local_max_3x3(map, d, r)) continue;
            const float range_m = static_cast<float>(r) * dr;
            const float vel_mps = static_cast<float>(static_cast<int>(d) - half_d) * dv;
            peaks.push_back(DetectedTarget{range_m, vel_mps, val, r, d});
        }
    }

    std::sort(peaks.begin(), peaks.end(), [](const DetectedTarget& a, const DetectedTarget& b) {
        return a.power_db > b.power_db;
    });
    if (peaks.size() > max_targets) {
        peaks.resize(max_targets);
    }
    return peaks;
}

std::vector<DetectedTarget> detect_rd_cfar(const RangeDopplerMap& map, const CfarConfig& cfg) {
    const uint32_t nd = map.num_doppler_bins;
    const uint32_t nr = map.num_range_bins;
    if (nd == 0 || nr < 4 || map.power_db.size() < static_cast<size_t>(nd) * nr) return {};

    // Precompute linear power grid once for O(1) lookup inside the training window
    const size_t total = static_cast<size_t>(nd) * nr;
    std::vector<float> lin(total);
    for (size_t i = 0; i < total; ++i) {
        lin[i] = std::pow(10.0f, map.power_db[i] * 0.1f);
    }

    const int gr = static_cast<int>(cfg.guard_r);
    const int tr = static_cast<int>(cfg.train_r);
    const int wr = gr + tr;
    // Clamp Doppler window to <= (nd - 1)/2 so circular wrap never double-counts bins
    const int wd = std::min(static_cast<int>(cfg.guard_d + cfg.train_d), static_cast<int>(nd - 1) / 2);
    const int gd = std::min(static_cast<int>(cfg.guard_d), wd);
    const int ndi = static_cast<int>(nd);
    const float dr = map.cfg.range_res_m();
    const float dv = map.cfg.vel_res_mps();
    const int half_d = static_cast<int>(nd / 2);

    std::vector<DetectedTarget> hits;
    for (uint32_t d = 0; d < nd; ++d) {
        for (uint32_t r = 2; r + 1 < nr; ++r) {
            if (!is_local_max_3x3(map, d, r)) continue;
            const float val_db = map.at(d, r);

            // 2D CA-CFAR training ring (excludes inner guard+CUT box, wraps safely in Doppler)
            double sum_lin = 0.0;
            uint32_t count = 0;
            for (int dd = -wd; dd <= wd; ++dd) {
                const uint32_t d_idx = static_cast<uint32_t>(((static_cast<int>(d) + dd) % ndi + ndi) % ndi);
                const bool in_guard_d = (std::abs(dd) <= gd);
                for (int dr_i = -wr; dr_i <= wr; ++dr_i) {
                    if (in_guard_d && std::abs(dr_i) <= gr) continue;
                    const int r_idx = static_cast<int>(r) + dr_i;
                    if (r_idx < 0 || r_idx >= static_cast<int>(nr)) continue;
                    sum_lin += static_cast<double>(lin[static_cast<size_t>(d_idx) * nr + static_cast<size_t>(r_idx)]);
                    ++count;
                }
            }
            if (count == 0) continue;

            const float mean_lin = static_cast<float>(sum_lin / static_cast<double>(count));
            const float noise_db = (mean_lin > 1e-24f) ? (10.0f * std::log10(mean_lin)) : -240.0f;
            if (val_db >= noise_db + cfg.threshold_db) {
                const float range_m = static_cast<float>(r) * dr;
                const float vel_mps = static_cast<float>(static_cast<int>(d) - half_d) * dv;
                hits.push_back(DetectedTarget{range_m, vel_mps, val_db, r, d});
            }
        }
    }

    std::sort(hits.begin(), hits.end(), [](const DetectedTarget& a, const DetectedTarget& b) {
        return a.power_db > b.power_db;
    });
    if (hits.size() > cfg.max_targets) {
        hits.resize(cfg.max_targets);
    }
    return hits;
}

MicroDopplerSpectrogram compute_micro_doppler_stft(std::span<const Complex> slow_time,
                                                   uint32_t window_len,
                                                   uint32_t hop_len,
                                                   float prf_hz,
                                                   float carrier_hz) {
    MicroDopplerSpectrogram spec{};
    spec.prf_hz     = prf_hz;
    spec.carrier_hz = carrier_hz;

    const bool pow2 = window_len > 1 && (window_len & (window_len - 1)) == 0;
    if (!pow2 || hop_len == 0 || slow_time.size() < window_len || prf_hz <= 0.0f || carrier_hz <= 0.0f) {
        return spec;
    }

    const uint32_t n_frames = static_cast<uint32_t>((slow_time.size() - window_len) / hop_len + 1);
    spec.num_frames       = n_frames;
    spec.num_doppler_bins = window_len;
    spec.power_db.assign(static_cast<size_t>(window_len) * n_frames, -120.0f);

    const auto win = hann_window(window_len);
    const float norm = 1.0f / static_cast<float>(window_len);
    std::vector<Complex> buf(window_len);

    for (uint32_t f = 0; f < n_frames; ++f) {
        const size_t base = static_cast<size_t>(f) * hop_len;
        for (uint32_t k = 0; k < window_len; ++k) {
            buf[k] = slow_time[base + k] * win[k];
        }
        fft_1d(buf);
        fftshift_1d(buf);
        for (uint32_t d = 0; d < window_len; ++d) {
            spec.power_db[static_cast<size_t>(d) * n_frames + f] = mag_to_db(std::abs(buf[d]) * norm);
        }
    }
    return spec;
}

} // namespace echo_rf
