#include "echo_rf/sar.hpp"
#include "echo_rf/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>

#if defined(ECHO_RF_HAS_OPENMP)
#include <omp.h>
#endif

namespace echo_rf {

namespace {

inline float wrap_phase_f(double rad) noexcept {
    constexpr double kTwoPiD = 6.283185307179586476925286766559;
    return static_cast<float>(std::fmod(rad, kTwoPiD));
}

inline float pow12(float x) noexcept {
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return x4 * x4 * x4;
}

inline void splat_echo_to_profile(Complex echo,
                                  float r,
                                  float dr,
                                  float bw_res,
                                  int half_support,
                                  std::span<Complex> prof) noexcept {
    const int n_bins = static_cast<int>(prof.size());
    const int cbin = static_cast<int>(std::round(r / dr));
    const int b0   = std::max(0, cbin - half_support);
    const int b1   = std::min(n_bins - 1, cbin + half_support);
    for (int b = b0; b <= b1; ++b) {
        const float u = (static_cast<float>(b) * dr - r) / bw_res;
        const float sinc  = (std::fabs(u) < 1e-4f) ? 1.0f : (std::sin(kPi * u) / (kPi * u));
        const float taper = 0.5f * (1.0f + std::cos(kPi * std::clamp(u / 3.0f, -1.0f, 1.0f)));
        prof[static_cast<size_t>(b)] += echo * (sinc * taper);
    }
}

inline Complex sample_backproject_pulse(const Vec3& target,
                                        const Vec3& radar_pos,
                                        const Complex* prof,
                                        uint32_t range_bins,
                                        float dr,
                                        double k_2way) noexcept {
    const float r    = length(target - radar_pos);
    const float fbin = r / dr;
    const int b0     = static_cast<int>(fbin);
    if (b0 < 0 || b0 + 1 >= static_cast<int>(range_bins)) return {0.0f, 0.0f};

    const float frac = fbin - static_cast<float>(b0);
    const Complex s = prof[static_cast<size_t>(b0)] * (1.0f - frac) +
                      prof[static_cast<size_t>(b0 + 1)] * frac;
    const float cphase = wrap_phase_f(k_2way * static_cast<double>(r));
    return s * Complex{std::cos(cphase), std::sin(cphase)};
}

// Shared pulse synthesizer: ray-traces one aperture position and splats echoes into `prof`.
void splat_pulse_profile(const BVH& bvh,
                         const Scene& scene,
                         const TraceConfig& tcfg,
                         float dr,
                         double k_2way,
                         float bw_res,
                         std::span<Complex> prof) {
    const auto returns = trace_radar_echoes(bvh, scene, tcfg);
    const int half_support = std::max(2, static_cast<int>(std::ceil(3.0f * bw_res / dr)));

    for (const auto& ret : returns) {
        const float r1 = ret.two_way_path_m * 0.5f;
        if (r1 <= 0.0f || r1 >= tcfg.max_range_m) continue;

        const float phase = wrap_phase_f(-k_2way * static_cast<double>(r1));
        const Complex echo = ret.weight * Complex{std::cos(phase), std::sin(phase)};
        splat_echo_to_profile(echo, r1, dr, bw_res, half_support, prof);
    }
}

uint32_t resolve_threads(uint32_t requested, uint32_t max_work) noexcept {
    uint32_t n = (requested == 0) ? std::max(1u, std::thread::hardware_concurrency()) : requested;
    return std::min(n, std::max(1u, max_work));
}

template <typename Fn>
void parallel_for(uint32_t count, uint32_t requested_threads, Fn&& fn) {
    if (count == 0) return;
    const uint32_t n_threads = resolve_threads(requested_threads, count);
    if (n_threads == 1) {
        for (uint32_t i = 0; i < count; ++i) fn(i);
        return;
    }
#if defined(ECHO_RF_HAS_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(n_threads))
    for (int i = 0; i < static_cast<int>(count); ++i) {
        fn(static_cast<uint32_t>(i));
    }
#else
    std::vector<std::jthread> threads;
    threads.reserve(n_threads);
    const uint32_t per = (count + n_threads - 1) / n_threads;
    for (uint32_t t = 0; t < n_threads; ++t) {
        const uint32_t b = t * per;
        const uint32_t e = std::min(count, b + per);
        if (b < e) {
            threads.emplace_back([&, b, e]() {
                for (uint32_t i = b; i < e; ++i) fn(i);
            });
        }
    }
#endif
}

struct SurfaceScatterer {
    Vec3     pos;
    Vec3     normal;
    uint32_t mat_id;
    float    speckle_phase;
    float    amp_scale;
};

// Deterministically sample fixed phase-center scatterers across scene triangles (area-weighted).
std::vector<SurfaceScatterer> sample_surface_scatterers(const Scene& scene, uint32_t count) {
    std::vector<SurfaceScatterer> out;
    if (scene.triangles.empty() || count == 0) return out;

    std::vector<double> cdf(scene.triangles.size());
    double total_area = 0.0;
    for (size_t i = 0; i < scene.triangles.size(); ++i) {
        const auto& t = scene.triangles[i];
        const double area = 0.5 * static_cast<double>(length(cross(t.e1, t.e2)));
        total_area += std::max(area, 1e-8);
        cdf[i] = total_area;
    }

    std::mt19937 rng(0xEC405A2u);
    std::uniform_real_distribution<double> u_cdf(0.0, total_area);
    std::uniform_real_distribution<float>  u01(0.0f, 1.0f);

    out.reserve(count);
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(count));
    for (uint32_t i = 0; i < count; ++i) {
        const double pick = u_cdf(rng);
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), pick);
        const size_t ti = static_cast<size_t>(std::min<ptrdiff_t>(
            std::distance(cdf.begin(), it), static_cast<ptrdiff_t>(scene.triangles.size() - 1)));
        const auto& tri = scene.triangles[ti];

        float r1 = std::sqrt(u01(rng));
        float r2 = u01(rng);
        const Vec3 p = tri.v0 + tri.e1 * (1.0f - r1) + tri.e2 * (r1 * r2);

        out.push_back(SurfaceScatterer{
            p,
            tri.normal,
            tri.material_id,
            u01(rng) * kTwoPi,
            inv_sqrt_n
        });
    }
    return out;
}

void splat_scatterer_profile(const BVH& bvh,
                             const Scene& scene,
                             const std::vector<SurfaceScatterer>& scatterers,
                             const Vec3& radar_pos,
                             float freq_hz,
                             float max_range_m,
                             float dr,
                             double k_2way,
                             float bw_res,
                             std::span<Complex> prof) {
    const int half_support = std::max(2, static_cast<int>(std::ceil(3.0f * bw_res / dr)));

    for (const auto& sc : scatterers) {
        const Vec3 to_radar = radar_pos - sc.pos;
        const float r = length(to_radar);
        if (r <= 1e-2f || r >= max_range_m) continue;

        const Vec3 dir = to_radar / r;
        const float cos_i = dot(dir, sc.normal);
        if (cos_i <= 1e-3f) continue;

        // Exact BVH shadow-ray test -> authentic geometric radar shadows
        const Ray shadow = Ray::make(sc.pos + sc.normal * 2e-3f, dir, 1e-3f, r - 4e-3f);
        if (bvh.occluded(shadow)) continue;

        const Material& mat = (sc.mat_id < scene.materials.size())
                                  ? scene.materials[sc.mat_id]
                                  : Material::metal();
        const Complex gamma = fresnel_te(cos_i, mat, freq_hz);
        // Backscatter: diffuse Lambertian + grazing-angle dihedral boost on vertical walls near ground
        float scatter = mat.rcs_gain * (mat.roughness * cos_i + (1.0f - mat.roughness) * pow12(cos_i));
        if (std::fabs(sc.normal.z) < 0.25f && sc.pos.z < 1.5f) {
            scatter *= 2.8f; // Ground-wall dihedral double-bounce line
        }
        // Standard SAR radiometric range-spreading compensation (STC) for uniform swath brightness
        const float amp = (sc.amp_scale * scatter) / std::sqrt(r);
        if (amp <= 1e-9f) continue;

        const float phase = wrap_phase_f(-k_2way * static_cast<double>(r) + static_cast<double>(sc.speckle_phase));
        const Complex echo = gamma * Complex{amp * std::cos(phase), amp * std::sin(phase)};
        splat_echo_to_profile(echo, r, dr, bw_res, half_support, prof);
    }
}

} // namespace

SarImage simulate_sar_backprojection(const BVH& bvh,
                                     const Scene& scene,
                                     const SarConfig& cfg,
                                     std::vector<SarImage>* snapshots,
                                     uint32_t num_snapshots) {
    SarImage img{};
    img.nx  = cfg.img_nx;
    img.ny  = cfg.img_ny;
    img.cfg = cfg;
    img.power_db.assign(static_cast<size_t>(cfg.img_nx) * cfg.img_ny, -120.0f);

    if (cfg.num_pulses == 0 || cfg.range_bins == 0 || cfg.img_nx == 0 || cfg.img_ny == 0 ||
        cfg.carrier_hz <= 0.0f || cfg.bandwidth_hz <= 0.0f || cfg.max_range_m <= 0.0f) {
        return img;
    }

    const float dr      = cfg.max_range_m / static_cast<float>(cfg.range_bins);
    const double k_2way = (2.0 * 6.283185307179586476925286766559 * static_cast<double>(cfg.carrier_hz)) /
                          static_cast<double>(kC0);
    const float bw_res  = kC0 / (2.0f * cfg.bandwidth_hz);

    std::vector<Vec3> pulse_positions(cfg.num_pulses);
    std::vector<Complex> range_profiles(static_cast<size_t>(cfg.num_pulses) * cfg.range_bins,
                                        Complex{0.0f, 0.0f});

    for (uint32_t p = 0; p < cfg.num_pulses; ++p) {
        const float alpha = (cfg.num_pulses > 1)
                                ? static_cast<float>(p) / static_cast<float>(cfg.num_pulses - 1)
                                : 0.5f;
        pulse_positions[p] = cfg.start_pos + (cfg.end_pos - cfg.start_pos) * alpha;
    }

    // Optional fixed-phase-center scatterer cloud for alias-free, smear-free ground mapping SAR
    const auto scatterers = (cfg.surface_scatterers > 0)
                                ? sample_surface_scatterers(scene, cfg.surface_scatterers)
                                : std::vector<SurfaceScatterer>{};

    // Parallelize across aperture pulses once (no nested thread-pool creation)
    parallel_for(cfg.num_pulses, cfg.num_threads, [&](uint32_t p) {
        std::span<Complex> prof(&range_profiles[static_cast<size_t>(p) * cfg.range_bins],
                                cfg.range_bins);
        if (!scatterers.empty()) {
            splat_scatterer_profile(bvh, scene, scatterers, pulse_positions[p],
                                    cfg.carrier_hz, cfg.max_range_m, dr, k_2way, bw_res, prof);
        } else {
            TraceConfig tcfg{};
            tcfg.radar_pos   = pulse_positions[p];
            tcfg.boresight   = normalize(cfg.look_target - pulse_positions[p]);
            tcfg.fov_az_rad  = cfg.fov_az_rad;
            tcfg.fov_el_rad  = cfg.fov_el_rad;
            tcfg.rays_az     = cfg.rays_az;
            tcfg.rays_el     = cfg.rays_el;
            tcfg.max_bounces = cfg.max_bounces;
            tcfg.freq_hz     = cfg.carrier_hz;
            tcfg.max_range_m = cfg.max_range_m;
            tcfg.num_threads = 1;
            splat_pulse_profile(bvh, scene, tcfg, dr, k_2way, bw_res, prof);
        }
    });

    // Multithreaded coherent Time-Domain Backprojection onto the 2D ground grid
    const float dx = (cfg.img_nx > 1) ? (cfg.x_max - cfg.x_min) / static_cast<float>(cfg.img_nx - 1) : 0.0f;
    const float dy = (cfg.img_ny > 1) ? (cfg.y_max - cfg.y_min) / static_cast<float>(cfg.img_ny - 1) : 0.0f;
    std::vector<Complex> accum(static_cast<size_t>(cfg.img_nx) * cfg.img_ny, Complex{0.0f, 0.0f});

    auto run_bp_chunk = [&](uint32_t p_begin, uint32_t p_end, float inv_count, std::vector<float>& out_db) {
        parallel_for(cfg.img_ny, cfg.num_threads, [&](uint32_t iy) {
            const float y = cfg.y_min + static_cast<float>(iy) * dy;
            for (uint32_t ix = 0; ix < cfg.img_nx; ++ix) {
                const float x = cfg.x_min + static_cast<float>(ix) * dx;
                const Vec3 pixel{x, y, cfg.grid_z};
                const size_t idx = static_cast<size_t>(iy) * cfg.img_nx + ix;

                Complex acc = accum[idx];
                for (uint32_t p = p_begin; p < p_end; ++p) {
                    const Complex* prof = &range_profiles[static_cast<size_t>(p) * cfg.range_bins];
                    acc += sample_backproject_pulse(pixel, pulse_positions[p], prof,
                                                    cfg.range_bins, dr, k_2way);
                }
                accum[idx]  = acc;
                out_db[idx] = mag_to_db(std::abs(acc) * inv_count);
            }
        });
    };

    if (snapshots == nullptr || num_snapshots == 0) {
        run_bp_chunk(0, cfg.num_pulses, 1.0f / static_cast<float>(cfg.num_pulses), img.power_db);
    } else {
        snapshots->clear();
        const uint32_t steps = std::min(num_snapshots, cfg.num_pulses);
        snapshots->reserve(steps);
        uint32_t p_prev = 0;
        for (uint32_t s = 1; s <= steps; ++s) {
            const uint32_t p_next = (s == steps) ? cfg.num_pulses : (cfg.num_pulses * s) / steps;
            SarImage snap{};
            snap.nx  = cfg.img_nx;
            snap.ny  = cfg.img_ny;
            snap.cfg = cfg;
            snap.power_db.resize(static_cast<size_t>(cfg.img_nx) * cfg.img_ny, -120.0f);
            run_bp_chunk(p_prev, p_next, 1.0f / static_cast<float>(p_next), snap.power_db);
            snapshots->push_back(std::move(snap));
            p_prev = p_next;
        }
        img.power_db = snapshots->back().power_db;
    }

    return img;
}

std::vector<float> SarVolume::mip_xy() const {
    std::vector<float> out(static_cast<size_t>(ny) * nx, -120.0f);
    if (nx == 0 || ny == 0 || nz == 0 || power_db.size() < static_cast<size_t>(nx) * ny * nz) return out;
    for (uint32_t iz = 0; iz < nz; ++iz)
        for (uint32_t iy = 0; iy < ny; ++iy)
            for (uint32_t ix = 0; ix < nx; ++ix) {
                float& dst = out[static_cast<size_t>(iy) * nx + ix];
                dst = std::max(dst, at(ix, iy, iz));
            }
    return out;
}

std::vector<float> SarVolume::mip_xz() const {
    std::vector<float> out(static_cast<size_t>(nz) * nx, -120.0f);
    if (nx == 0 || ny == 0 || nz == 0 || power_db.size() < static_cast<size_t>(nx) * ny * nz) return out;
    for (uint32_t iz = 0; iz < nz; ++iz)
        for (uint32_t iy = 0; iy < ny; ++iy)
            for (uint32_t ix = 0; ix < nx; ++ix) {
                float& dst = out[static_cast<size_t>(iz) * nx + ix];
                dst = std::max(dst, at(ix, iy, iz));
            }
    return out;
}

std::vector<float> SarVolume::mip_yz() const {
    std::vector<float> out(static_cast<size_t>(nz) * ny, -120.0f);
    if (nx == 0 || ny == 0 || nz == 0 || power_db.size() < static_cast<size_t>(nx) * ny * nz) return out;
    for (uint32_t iz = 0; iz < nz; ++iz)
        for (uint32_t iy = 0; iy < ny; ++iy)
            for (uint32_t ix = 0; ix < nx; ++ix) {
                float& dst = out[static_cast<size_t>(iz) * ny + iy];
                dst = std::max(dst, at(ix, iy, iz));
            }
    return out;
}

SarVolume simulate_sar_3d_backprojection(const BVH& bvh, const Scene& scene, const Sar3DConfig& cfg) {
    SarVolume vol{};
    vol.nx  = cfg.nx;
    vol.ny  = cfg.ny;
    vol.nz  = cfg.nz;
    vol.cfg = cfg;
    vol.power_db.assign(static_cast<size_t>(cfg.nx) * cfg.ny * cfg.nz, -120.0f);

    const uint32_t num_pulses = cfg.aperture_ny * cfg.aperture_nz;
    if (num_pulses == 0 || cfg.range_bins == 0 || cfg.nx == 0 || cfg.ny == 0 || cfg.nz == 0 ||
        cfg.carrier_hz <= 0.0f || cfg.bandwidth_hz <= 0.0f || cfg.max_range_m <= 0.0f) {
        return vol;
    }

    const float dr      = cfg.max_range_m / static_cast<float>(cfg.range_bins);
    const double k_2way = (2.0 * 6.283185307179586476925286766559 * static_cast<double>(cfg.carrier_hz)) /
                          static_cast<double>(kC0);
    const float bw_res  = kC0 / (2.0f * cfg.bandwidth_hz);

    std::vector<Vec3> pulse_positions(num_pulses);
    std::vector<Complex> range_profiles(static_cast<size_t>(num_pulses) * cfg.range_bins,
                                        Complex{0.0f, 0.0f});

    uint32_t idx = 0;
    for (uint32_t az_i = 0; az_i < cfg.aperture_nz; ++az_i) {
        const float fz = (cfg.aperture_nz > 1)
                             ? static_cast<float>(az_i) / static_cast<float>(cfg.aperture_nz - 1)
                             : 0.5f;
        const float pz = cfg.aperture_z_min + (cfg.aperture_z_max - cfg.aperture_z_min) * fz;
        for (uint32_t ay_i = 0; ay_i < cfg.aperture_ny; ++ay_i) {
            const float fy = (cfg.aperture_ny > 1)
                                 ? static_cast<float>(ay_i) / static_cast<float>(cfg.aperture_ny - 1)
                                 : 0.5f;
            const float py = cfg.aperture_y_min + (cfg.aperture_y_max - cfg.aperture_y_min) * fy;
            pulse_positions[idx++] = {cfg.aperture_x, py, pz};
        }
    }

    // Parallelize pulse ray-tracing & splatting across a single thread pool
    parallel_for(num_pulses, cfg.num_threads, [&](uint32_t p) {
        TraceConfig tcfg{};
        tcfg.radar_pos   = pulse_positions[p];
        tcfg.boresight   = normalize(cfg.look_target - pulse_positions[p]);
        tcfg.fov_az_rad  = 0.85f;
        tcfg.fov_el_rad  = 0.70f;
        tcfg.rays_az     = cfg.rays_az;
        tcfg.rays_el     = cfg.rays_el;
        tcfg.max_bounces = cfg.max_bounces;
        tcfg.freq_hz     = cfg.carrier_hz;
        tcfg.max_range_m = cfg.max_range_m;
        tcfg.num_threads = 1;

        std::span<Complex> prof(&range_profiles[static_cast<size_t>(p) * cfg.range_bins],
                                cfg.range_bins);
        splat_pulse_profile(bvh, scene, tcfg, dr, k_2way, bw_res, prof);
    });

    // Multithreaded 3D Volumetric Backprojection over flat contiguous `range_profiles`
    const float inv_np = 1.0f / static_cast<float>(num_pulses);
    parallel_for(cfg.nz, cfg.num_threads, [&](uint32_t iz) {
        for (uint32_t iy = 0; iy < cfg.ny; ++iy) {
            for (uint32_t ix = 0; ix < cfg.nx; ++ix) {
                const Vec3 vox = vol.voxel_pos(ix, iy, iz);
                Complex acc{0.0f, 0.0f};

                for (uint32_t pi = 0; pi < num_pulses; ++pi) {
                    const Complex* prof = &range_profiles[static_cast<size_t>(pi) * cfg.range_bins];
                    acc += sample_backproject_pulse(vox, pulse_positions[pi], prof,
                                                    cfg.range_bins, dr, k_2way);
                }
                vol.power_db[(static_cast<size_t>(iz) * cfg.ny + iy) * cfg.nx + ix] =
                    mag_to_db(std::abs(acc) * inv_np);
            }
        }
    });

    return vol;
}

PolSarImage simulate_polsar_backprojection(const BVH& bvh, const Scene& scene, const SarConfig& cfg) {
    PolSarImage out{};
    out.nx  = cfg.img_nx;
    out.ny  = cfg.img_ny;
    out.cfg = cfg;
    const size_t n_pix = static_cast<size_t>(cfg.img_nx) * cfg.img_ny;
    out.pauli_red_db.assign(n_pix, -120.0f);
    out.pauli_green_db.assign(n_pix, -120.0f);
    out.pauli_blue_db.assign(n_pix, -120.0f);

    if (cfg.num_pulses == 0 || cfg.range_bins == 0 || cfg.img_nx == 0 || cfg.img_ny == 0 ||
        cfg.carrier_hz <= 0.0f || cfg.bandwidth_hz <= 0.0f || cfg.max_range_m <= 0.0f) {
        return out;
    }

    const float dr      = cfg.max_range_m / static_cast<float>(cfg.range_bins);
    const double k_2way = (2.0 * 6.283185307179586476925286766559 * static_cast<double>(cfg.carrier_hz)) /
                          static_cast<double>(kC0);
    const float bw_res  = kC0 / (2.0f * cfg.bandwidth_hz);
    const int half_support = std::max(2, static_cast<int>(std::ceil(3.0f * bw_res / dr)));

    std::vector<Vec3> pulse_positions(cfg.num_pulses);
    for (uint32_t p = 0; p < cfg.num_pulses; ++p) {
        const float alpha = (cfg.num_pulses > 1)
                                ? static_cast<float>(p) / static_cast<float>(cfg.num_pulses - 1)
                                : 0.5f;
        pulse_positions[p] = cfg.start_pos + (cfg.end_pos - cfg.start_pos) * alpha;
    }

    const uint32_t n_sc = (cfg.surface_scatterers > 0) ? cfg.surface_scatterers : 12000u;
    const auto scatterers = sample_surface_scatterers(scene, n_sc);
    if (scatterers.empty()) return out;

    const size_t prof_total = static_cast<size_t>(cfg.num_pulses) * cfg.range_bins;
    std::vector<Complex> prof_hh(prof_total, Complex{0.0f, 0.0f});
    std::vector<Complex> prof_vv(prof_total, Complex{0.0f, 0.0f});
    std::vector<Complex> prof_hv(prof_total, Complex{0.0f, 0.0f});

    // Synthesize HH, VV, HV range profiles sharing a single BVH shadow query per scatterer
    parallel_for(cfg.num_pulses, cfg.num_threads, [&](uint32_t p) {
        const Vec3& rpos = pulse_positions[p];
        std::span<Complex> shh(&prof_hh[static_cast<size_t>(p) * cfg.range_bins], cfg.range_bins);
        std::span<Complex> svv(&prof_vv[static_cast<size_t>(p) * cfg.range_bins], cfg.range_bins);
        std::span<Complex> shv(&prof_hv[static_cast<size_t>(p) * cfg.range_bins], cfg.range_bins);

        for (const auto& sc : scatterers) {
            const Vec3 to_radar = rpos - sc.pos;
            const float r = length(to_radar);
            if (r <= 1e-2f || r >= cfg.max_range_m) continue;

            const Vec3 dir = to_radar / r;
            const float cos_i = dot(dir, sc.normal);
            if (cos_i <= 1e-3f) continue;

            const Ray shadow = Ray::make(sc.pos + sc.normal * 2e-3f, dir, 1e-3f, r - 4e-3f);
            if (bvh.occluded(shadow)) continue;

            const Material& mat = (sc.mat_id < scene.materials.size())
                                      ? scene.materials[sc.mat_id]
                                      : Material::metal();

            const float base_s = mat.rcs_gain * (mat.roughness * cos_i + (1.0f - mat.roughness) * pow12(cos_i));
            const float amp = (sc.amp_scale * base_s) / std::sqrt(r);
            if (amp <= 1e-9f) continue;

            const float phase = wrap_phase_f(-k_2way * static_cast<double>(r) + static_cast<double>(sc.speckle_phase));
            const Complex phasor{amp * std::cos(phase), amp * std::sin(phase)};

            // BSA convention:
            // - Vertical wall near ground -> even-bounce dihedral flips S_VV relative to S_HH (Pauli Red).
            // - Rough dielectric terrain  -> first-order Bragg/SPM (alpha_HH, alpha_VV stay in phase
            //                                across all angles including past Brewster, Pauli Blue).
            // - Conductors / smooth roofs -> specular Fresnel odd-bounce (Pauli Blue).
            // - Roughness / oblique tilt  -> S_HV cross-pol depolarization (Pauli Green).
            const bool is_dihedral = (std::fabs(sc.normal.z) < 0.25f && sc.pos.z < 2.0f);
            const float cross_factor = mat.roughness * (0.28f + 0.72f * std::fabs(sc.normal.x * sc.normal.y));
            Complex e_hh{0.0f, 0.0f};
            Complex e_vv{0.0f, 0.0f};
            Complex e_hv{0.0f, 0.0f};
            if (is_dihedral || mat.conductivity >= 1.0e5f) {
                const Complex g_te = fresnel_te(cos_i, mat, cfg.carrier_hz);
                const Complex g_tm = fresnel_tm(cos_i, mat, cfg.carrier_hz);
                const float dih_gain = is_dihedral ? 1.6f : 1.0f;
                e_hh = phasor * g_te * dih_gain;
                e_vv = phasor * (is_dihedral ? g_tm : -g_tm) * dih_gain;
                e_hv = phasor * (g_te - g_tm) * (0.5f * cross_factor);
            } else {
                const Complex a_hh = bragg_hh(cos_i, mat, cfg.carrier_hz);
                const Complex a_vv = bragg_vv(cos_i, mat, cfg.carrier_hz);
                e_hh = phasor * a_hh;
                e_vv = phasor * a_vv;
                e_hv = phasor * (a_hh + a_vv) * (0.5f * cross_factor);
            }

            splat_echo_to_profile(e_hh, r, dr, bw_res, half_support, shh);
            splat_echo_to_profile(e_vv, r, dr, bw_res, half_support, svv);
            splat_echo_to_profile(e_hv, r, dr, bw_res, half_support, shv);
        }
    });

    // Coherent TDBP of HH, VV, HV simultaneously (single distance/phase computation per pixel/pulse)
    const float dx = (cfg.img_nx > 1) ? (cfg.x_max - cfg.x_min) / static_cast<float>(cfg.img_nx - 1) : 0.0f;
    const float dy = (cfg.img_ny > 1) ? (cfg.y_max - cfg.y_min) / static_cast<float>(cfg.img_ny - 1) : 0.0f;
    const float inv_np = 1.0f / static_cast<float>(cfg.num_pulses);
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    constexpr float kSqrt2    = 1.4142135623730951f;

    parallel_for(cfg.img_ny, cfg.num_threads, [&](uint32_t iy) {
        const float y = cfg.y_min + static_cast<float>(iy) * dy;
        for (uint32_t ix = 0; ix < cfg.img_nx; ++ix) {
            const float x = cfg.x_min + static_cast<float>(ix) * dx;
            const Vec3 pixel{x, y, cfg.grid_z};
            Complex a_hh{0.0f, 0.0f}, a_vv{0.0f, 0.0f}, a_hv{0.0f, 0.0f};

            for (uint32_t p = 0; p < cfg.num_pulses; ++p) {
                const float r    = length(pixel - pulse_positions[p]);
                const float fbin = r / dr;
                const int b0     = static_cast<int>(fbin);
                if (b0 < 0 || b0 + 1 >= static_cast<int>(cfg.range_bins)) continue;

                const float frac = fbin - static_cast<float>(b0);
                const float w0 = 1.0f - frac;
                const size_t base = static_cast<size_t>(p) * cfg.range_bins + static_cast<size_t>(b0);
                const float cphase = wrap_phase_f(k_2way * static_cast<double>(r));
                const Complex rot{std::cos(cphase), std::sin(cphase)};

                a_hh += (prof_hh[base] * w0 + prof_hh[base + 1] * frac) * rot;
                a_vv += (prof_vv[base] * w0 + prof_vv[base + 1] * frac) * rot;
                a_hv += (prof_hv[base] * w0 + prof_hv[base + 1] * frac) * rot;
            }
            const size_t idx = static_cast<size_t>(iy) * cfg.img_nx + ix;
            out.pauli_red_db[idx]   = mag_to_db(std::abs(a_hh - a_vv) * kInvSqrt2 * inv_np);
            out.pauli_green_db[idx] = mag_to_db(std::abs(a_hv) * kSqrt2 * inv_np);
            out.pauli_blue_db[idx]  = mag_to_db(std::abs(a_hh + a_vv) * kInvSqrt2 * inv_np);
        }
    });

    return out;
}

} // namespace echo_rf
