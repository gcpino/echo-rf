#include "echo_rf/rf_physics.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace echo_rf {

Complex fresnel_te(float cos_theta_i, const Material& mat, float freq_hz) noexcept {
    cos_theta_i = std::clamp(cos_theta_i, 0.0f, 1.0f);
    if (mat.conductivity >= 1.0e5f) {
        // Good conductor / PEC limit
        return Complex{-1.0f, 0.0f};
    }
    const float imag_eps = (freq_hz > 0.0f) ? (mat.conductivity / (kTwoPi * freq_hz * kEps0)) : 0.0f;
    const Complex eps_c{mat.permittivity_r, -imag_eps};
    const float sin2_i = 1.0f - cos_theta_i * cos_theta_i;
    const Complex root = std::sqrt(eps_c - Complex{sin2_i, 0.0f});
    const Complex num  = Complex{cos_theta_i, 0.0f} - root;
    const Complex den  = Complex{cos_theta_i, 0.0f} + root;
    if (std::norm(den) < 1e-24f) return {0.0f, 0.0f};
    return num / den;
}

Complex fresnel_tm(float cos_theta_i, const Material& mat, float freq_hz) noexcept {
    cos_theta_i = std::clamp(cos_theta_i, 0.0f, 1.0f);
    if (mat.conductivity >= 1.0e5f) {
        // Good conductor / PEC limit (opposite sign to TE)
        return Complex{1.0f, 0.0f};
    }
    const float imag_eps = (freq_hz > 0.0f) ? (mat.conductivity / (kTwoPi * freq_hz * kEps0)) : 0.0f;
    const Complex eps_c{mat.permittivity_r, -imag_eps};
    const float sin2_i = 1.0f - cos_theta_i * cos_theta_i;
    const Complex root = std::sqrt(eps_c - Complex{sin2_i, 0.0f});
    const Complex ec_c = eps_c * cos_theta_i;
    const Complex den  = ec_c + root;
    if (std::norm(den) < 1e-24f) return {0.0f, 0.0f};
    return (ec_c - root) / den;
}

Complex bragg_hh(float cos_theta_i, const Material& mat, float freq_hz) noexcept {
    cos_theta_i = std::clamp(cos_theta_i, 0.0f, 1.0f);
    if (mat.conductivity >= 1.0e5f) {
        return Complex{1.0f, 0.0f};
    }
    const float imag_eps = (freq_hz > 0.0f) ? (mat.conductivity / (kTwoPi * freq_hz * kEps0)) : 0.0f;
    const Complex eps_c{mat.permittivity_r, -imag_eps};
    const float sin2_i = 1.0f - cos_theta_i * cos_theta_i;
    const Complex root = std::sqrt(eps_c - Complex{sin2_i, 0.0f});
    const Complex den  = Complex{cos_theta_i, 0.0f} + root;
    if (std::norm(den) < 1e-24f) return {0.0f, 0.0f};
    return (eps_c - Complex{1.0f, 0.0f}) / (den * den);
}

Complex bragg_vv(float cos_theta_i, const Material& mat, float freq_hz) noexcept {
    cos_theta_i = std::clamp(cos_theta_i, 0.0f, 1.0f);
    if (mat.conductivity >= 1.0e5f) {
        return Complex{1.0f, 0.0f};
    }
    const float imag_eps = (freq_hz > 0.0f) ? (mat.conductivity / (kTwoPi * freq_hz * kEps0)) : 0.0f;
    const Complex eps_c{mat.permittivity_r, -imag_eps};
    const float sin2_i = 1.0f - cos_theta_i * cos_theta_i;
    const Complex root = std::sqrt(eps_c - Complex{sin2_i, 0.0f});
    const Complex num  = (eps_c - Complex{1.0f, 0.0f}) *
                         ((eps_c - Complex{1.0f, 0.0f}) * sin2_i + eps_c);
    const Complex den  = eps_c * cos_theta_i + root;
    if (std::norm(den) < 1e-24f) return {0.0f, 0.0f};
    return num / (den * den);
}

float friis_power_ratio(float range_m, float freq_hz, float gt, float gr) noexcept {
    if (range_m <= 0.0f || freq_hz <= 0.0f) return 0.0f;
    const float lambda = kC0 / freq_hz;
    const float f = lambda / (4.0f * kPi * range_m);
    return gt * gr * f * f;
}

Complex coherent_field_1way(float dist_m, float freq_hz, Complex gamma) noexcept {
    if (dist_m <= 0.0f || freq_hz <= 0.0f) return {0.0f, 0.0f};
    const float lambda = kC0 / freq_hz;
    const float k      = kTwoPi / lambda;
    const float mag    = lambda / (4.0f * kPi * dist_m);
    const float phase  = -k * dist_m;
    return gamma * Complex{mag * std::cos(phase), mag * std::sin(phase)};
}

std::vector<RadarReturn> trace_radar_echoes(const BVH& bvh,
                                            const Scene& scene,
                                            const TraceConfig& cfg) {
    if (bvh.triangle_count() == 0 || cfg.rays_az == 0 || cfg.rays_el == 0 ||
        cfg.max_bounces == 0 || cfg.max_range_m <= 0.0f || length_sq(cfg.boresight) <= 1e-12f) {
        return {};
    }

    const Vec3 fwd      = normalize(cfg.boresight);
    const Vec3 raw_up   = (length_sq(cross(fwd, cfg.up)) > 1e-6f) ? cfg.up : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 right    = normalize(cross(fwd, raw_up));
    const Vec3 up       = cross(right, fwd);

    const uint32_t total_rays = cfg.rays_az * cfg.rays_el;
    const float ray_norm = 1.0f / std::sqrt(static_cast<float>(total_rays));

    uint32_t n_threads = cfg.num_threads;
    if (n_threads == 0) {
        n_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    n_threads = std::min(n_threads, cfg.rays_el);

    std::vector<std::vector<RadarReturn>> thread_bins(n_threads);

    auto worker = [&](uint32_t tid, uint32_t el_begin, uint32_t el_end) {
        auto& out = thread_bins[tid];
        out.reserve(static_cast<size_t>(el_end - el_begin) * cfg.rays_az);

        for (uint32_t ie = el_begin; ie < el_end; ++ie) {
            const float v = (cfg.rays_el > 1)
                                ? (static_cast<float>(ie) / static_cast<float>(cfg.rays_el - 1) - 0.5f)
                                : 0.0f;
            const float el = v * cfg.fov_el_rad;
            const float cos_el = std::cos(el);
            const float sin_el = std::sin(el);

            for (uint32_t ia = 0; ia < cfg.rays_az; ++ia) {
                const float u = (cfg.rays_az > 1)
                                    ? (static_cast<float>(ia) / static_cast<float>(cfg.rays_az - 1) - 0.5f)
                                    : 0.0f;
                const float az = u * cfg.fov_az_rad;
                const Vec3 dir = normalize(
                    fwd * (cos_el * std::cos(az)) +
                    right * (cos_el * std::sin(az)) +
                    up * sin_el
                );

                // Simple Gaussian-like main-lobe antenna pattern weighting
                const float beam_w = std::exp(-2.0f * (u * u + v * v));

                Ray ray = Ray::make(cfg.radar_pos, dir, 1e-3f, cfg.max_range_m);
                Complex throughput{beam_w * ray_norm, 0.0f};
                float path_len = 0.0f;
                float accum_vr = 0.0f;

                for (uint32_t bounce = 1; bounce <= cfg.max_bounces; ++bounce) {
                    const Hit hit = bvh.intersect(ray);
                    if (!hit.valid()) {
                        break;
                    }

                    path_len += hit.t;
                    if (path_len > cfg.max_range_m) {
                        break;
                    }

                    const Material& mat = (hit.material_id < scene.materials.size())
                                              ? scene.materials[hit.material_id]
                                              : Material::metal();
                    const float cos_i = std::max(0.0f, dot(-ray.dir, hit.normal));
                    const Complex gamma = fresnel_te(cos_i, mat, cfg.freq_hz);

                    // Next-Event Estimation: direct backscatter return to monostatic radar
                    const Vec3 to_radar = cfg.radar_pos - hit.point;
                    const float dist_back = length(to_radar);
                    if (dist_back > 1e-3f && (path_len + dist_back) <= 2.0f * cfg.max_range_m) {
                        const Vec3 dir_back = to_radar / dist_back;
                        const float cos_out = std::max(0.0f, dot(dir_back, hit.normal));
                        if (cos_out > 0.0f) {
                            const Ray shadow = Ray::make(
                                hit.point + hit.normal * 1e-3f,
                                dir_back, 1e-3f, dist_back - 2e-3f
                            );
                            if (!bvh.occluded(shadow)) {
                                // Combine specular retro-reflection lobe + diffuse backscatter
                                const Vec3 refl_dir = reflect(ray.dir, hit.normal);
                                const float spec_align = std::max(0.0f, dot(refl_dir, dir_back));
                                const float s2 = spec_align * spec_align;
                                const float s4 = s2 * s2;
                                const float s8 = s4 * s4;
                                const float spec_lobe  = (s8 * s8 * s8) * (1.0f - mat.roughness);
                                const float diff_lobe  = mat.roughness * cos_out;
                                const float scatter    = mat.rcs_gain * (spec_lobe + diff_lobe);

                                if (scatter > 1e-5f) {
                                    const float two_way = path_len + dist_back;
                                    const float r_eff   = std::max(0.5f, two_way * 0.5f);
                                    // Monostatic radar 1/R^2 field amplitude (1/R^4 power)
                                    const float spread  = 1.0f / (r_eff * r_eff);
                                    // Exact bistatic Doppler contribution at this scatterer (no /bounce dilution)
                                    const float vr_eff  = accum_vr + 0.5f * dot(hit.velocity, ray.dir - dir_back);
                                    out.push_back(RadarReturn{
                                        two_way,
                                        vr_eff,
                                        throughput * gamma * (scatter * spread),
                                        static_cast<uint8_t>(bounce)
                                    });
                                }
                            }
                        }
                    }

                    // Propagate specular reflection for next bounce (corner reflectors, multipath)
                    throughput *= gamma * (1.0f - 0.5f * mat.roughness);
                    if (std::abs(throughput) < 1e-5f) {
                        break;
                    }
                    const Vec3 next_dir = reflect(ray.dir, hit.normal);
                    accum_vr += 0.5f * dot(hit.velocity, ray.dir - next_dir);
                    ray = Ray::make(hit.point + hit.normal * 1e-3f, next_dir, 1e-3f,
                                    cfg.max_range_m - path_len);
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0, 0, cfg.rays_el);
    } else {
        std::vector<std::jthread> threads;
        threads.reserve(n_threads);
        const uint32_t rows_per = (cfg.rays_el + n_threads - 1) / n_threads;
        for (uint32_t t = 0; t < n_threads; ++t) {
            const uint32_t b = t * rows_per;
            const uint32_t e = std::min(cfg.rays_el, b + rows_per);
            if (b < e) {
                threads.emplace_back(worker, t, b, e);
            }
        }
    }

    size_t total = 0;
    for (const auto& b : thread_bins) total += b.size();
    std::vector<RadarReturn> merged;
    merged.reserve(total);
    for (auto& b : thread_bins) {
        merged.insert(merged.end(), b.begin(), b.end());
    }
    return merged;
}

} // namespace echo_rf
