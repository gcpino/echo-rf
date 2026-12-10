#pragma once

#include "echo_rf/bvh.hpp"

#include <cstdint>
#include <vector>

namespace echo_rf {

inline constexpr float kEps0 = 8.8541878128e-12f; // Vacuum permittivity [F/m]

// Complex TE (perpendicular / H-pol) Fresnel reflection coefficient Gamma_TE(theta_i, mat, freq_hz).
Complex fresnel_te(float cos_theta_i, const Material& mat, float freq_hz) noexcept;

// Complex TM (parallel / V-pol) Fresnel reflection coefficient Gamma_TM(theta_i, mat, freq_hz).
// Exhibits the Brewster-angle null on low-loss dielectrics and +1 in the PEC limit.
Complex fresnel_tm(float cos_theta_i, const Material& mat, float freq_hz) noexcept;

// First-order Bragg / Small-Perturbation Model (SPM) co-pol scattering amplitudes for rough
// dielectric surfaces. Unlike specular Fresnel Gamma_TM, alpha_HH and alpha_VV remain in phase
// across all incidence angles (no Brewster sign flip), yielding physical odd-bounce Pauli Blue.
Complex bragg_hh(float cos_theta_i, const Material& mat, float freq_hz) noexcept;
Complex bragg_vv(float cos_theta_i, const Material& mat, float freq_hz) noexcept;

// Free-space Friis power ratio Pr / Pt = Gt * Gr * (lambda / (4 * pi * R))^2.
float friis_power_ratio(float range_m, float freq_hz, float gt = 1.0f, float gr = 1.0f) noexcept;

// Coherent complex E-field ratio for a 1-way path of length `dist_m` with reflection `gamma`.
Complex coherent_field_1way(float dist_m, float freq_hz, Complex gamma = {1.0f, 0.0f}) noexcept;

// Single coherent radar echo path returned by the ray tracer.
struct RadarReturn {
    float   two_way_path_m = 0.0f; // Total round-trip optical path length [m] (2*R for direct bounce)
    float   radial_vel_mps = 0.0f; // Effective radial velocity [m/s] (>0 receding, <0 approaching)
    Complex weight{0.0f, 0.0f};    // Complex scattering amplitude (Fresnel * RCS * spreading)
    uint8_t bounces        = 1;    // Number of surface interactions
};

struct TraceConfig {
    Vec3     radar_pos{};
    Vec3     boresight{1.0f, 0.0f, 0.0f}; // Unit look direction
    Vec3     up{0.0f, 0.0f, 1.0f};
    float    fov_az_rad   = 0.8f;         // Full azimuth beamwidth [rad]
    float    fov_el_rad   = 0.4f;         // Full elevation beamwidth [rad]
    uint32_t rays_az      = 128;          // Azimuth ray samples
    uint32_t rays_el      = 64;           // Elevation ray samples
    uint32_t max_bounces  = 2;            // Max specular bounces (2 captures corner reflectors & multipath)
    float    freq_hz      = 77.0e9f;      // Carrier frequency [Hz]
    float    max_range_m  = 250.0f;
    uint32_t num_threads  = 0;            // 0 = hardware_concurrency
};

// Trace coherent monostatic radar returns using the SAH BVH (multi-bounce + NEE shadow check).
std::vector<RadarReturn> trace_radar_echoes(const BVH& bvh,
                                            const Scene& scene,
                                            const TraceConfig& cfg);

} // namespace echo_rf
