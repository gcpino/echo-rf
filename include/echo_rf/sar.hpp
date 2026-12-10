#pragma once

#include "echo_rf/rf_physics.hpp"

#include <cstdint>
#include <vector>

namespace echo_rf {

struct SarConfig {
    float    carrier_hz    = 10.0e9f;   // 10 GHz X-band SAR (lambda = 3 cm)
    float    bandwidth_hz  = 1.5e9f;    // 1.5 GHz -> range res = 0.10 m
    uint32_t num_pulses    = 64;        // Synthetic aperture positions
    uint32_t range_bins    = 512;       // Range-compressed fast-time bins
    float    max_range_m   = 60.0f;

    // Linear stripmap flight path: starts at `start_pos`, ends at `end_pos`
    Vec3     start_pos{0.0f, -12.0f, 15.0f};
    Vec3     end_pos{0.0f,    12.0f, 15.0f};
    Vec3     look_target{25.0f, 0.0f, 0.0f}; // Nominal swath center

    // Output 2D ground-plane reconstruction grid (z = grid_z)
    float    x_min = 10.0f, x_max = 40.0f;
    float    y_min = -15.0f, y_max = 15.0f;
    float    grid_z = 0.0f;
    uint32_t img_nx = 160;
    uint32_t img_ny = 160;

    // Ray-tracing density & beamwidth per aperture pulse
    float    fov_az_rad         = 1.1f;
    float    fov_el_rad         = 0.85f;
    uint32_t rays_az            = 96;
    uint32_t rays_el            = 48;
    uint32_t max_bounces        = 2;
    uint32_t surface_scatterers = 0;    // >0: fixed-phase-center surface sampling + BVH shadow rays (eliminates sliding-ray smear)
    uint32_t num_threads        = 0;
};

struct SarImage {
    uint32_t           nx = 0;
    uint32_t           ny = 0;
    std::vector<float> power_db; // Row-major [iy * nx + ix]
    SarConfig          cfg;

    float at(uint32_t ix, uint32_t iy) const noexcept {
        return power_db[static_cast<size_t>(iy) * nx + ix];
    }
};

// Run full stripmap SAR ray-tracing + coherent Time-Domain Backprojection image reconstruction.
// If `snapshots` is non-null and `num_snapshots > 0`, records progressive focusing frames along the aperture.
SarImage simulate_sar_backprojection(const BVH& bvh,
                                     const Scene& scene,
                                     const SarConfig& cfg,
                                     std::vector<SarImage>* snapshots = nullptr,
                                     uint32_t num_snapshots = 0);

// 3D Volumetric SAR (2D planar synthetic aperture -> coherent 3D voxel Backprojection)
struct Sar3DConfig {
    float    carrier_hz   = 10.0e9f;   // 10 GHz X-band (lambda = 3 cm)
    float    bandwidth_hz = 1.5e9f;    // 1.5 GHz -> range res = 0.10 m
    uint32_t aperture_ny  = 16;        // Aperture samples along Y (cross-range)
    uint32_t aperture_nz  = 12;        // Aperture samples along Z (elevation -> resolves 3D height!)
    uint32_t range_bins   = 512;
    float    max_range_m  = 45.0f;

    // 2D synthetic aperture rectangle at x = aperture_x
    float    aperture_x     = 0.0f;
    float    aperture_y_min = -8.0f, aperture_y_max = 8.0f;
    float    aperture_z_min =  2.0f, aperture_z_max = 12.0f;
    Vec3     look_target{20.0f, 0.0f, 3.0f};

    // Output 3D voxel reconstruction grid
    float    x_min = 14.0f, x_max = 26.0f;
    float    y_min = -7.0f, y_max =  7.0f;
    float    z_min = -1.0f, z_max =  8.0f;
    uint32_t nx    = 64;
    uint32_t ny    = 64;
    uint32_t nz    = 48;

    // Ray-tracing density per aperture position
    uint32_t rays_az     = 64;
    uint32_t rays_el     = 48;
    uint32_t max_bounces = 2;
    uint32_t num_threads = 0;
};

struct SarVolume {
    uint32_t           nx = 0;
    uint32_t           ny = 0;
    uint32_t           nz = 0;
    std::vector<float> power_db; // Layout: [(iz * ny + iy) * nx + ix]
    Sar3DConfig        cfg;

    float at(uint32_t ix, uint32_t iy, uint32_t iz) const noexcept {
        return power_db[(static_cast<size_t>(iz) * ny + iy) * nx + ix];
    }

    Vec3 voxel_pos(uint32_t ix, uint32_t iy, uint32_t iz) const noexcept {
        const float fx = (nx > 1) ? static_cast<float>(ix) / static_cast<float>(nx - 1) : 0.0f;
        const float fy = (ny > 1) ? static_cast<float>(iy) / static_cast<float>(ny - 1) : 0.0f;
        const float fz = (nz > 1) ? static_cast<float>(iz) / static_cast<float>(nz - 1) : 0.0f;
        return {
            cfg.x_min + (cfg.x_max - cfg.x_min) * fx,
            cfg.y_min + (cfg.y_max - cfg.y_min) * fy,
            cfg.z_min + (cfg.z_max - cfg.z_min) * fz
        };
    }

    // Maximum Intensity Projections (XY top-down, XZ side elevation, YZ front view)
    std::vector<float> mip_xy() const;
    std::vector<float> mip_xz() const;
    std::vector<float> mip_yz() const;
};

// Reconstruct a full 3D voxel reflectivity volume via 2D-aperture Volumetric Backprojection.
SarVolume simulate_sar_3d_backprojection(const BVH& bvh, const Scene& scene, const Sar3DConfig& cfg);

// Full-Polarimetric SAR image decomposed into the standard Pauli RGB basis:
//   Red   = |S_HH - S_VV| / sqrt(2)  (even-bounce / dihedral ground-wall corners)
//   Green = sqrt(2) * |S_HV|         (cross-pol / volume & oblique edge scattering)
//   Blue  = |S_HH + S_VV| / sqrt(2)  (odd-bounce / flat surface & roof reflection)
struct PolSarImage {
    uint32_t           nx = 0;
    uint32_t           ny = 0;
    std::vector<float> pauli_red_db;   // Row-major [iy * nx + ix]
    std::vector<float> pauli_green_db;
    std::vector<float> pauli_blue_db;
    SarConfig          cfg;
};

// Reconstruct a 2D Polarimetric SAR image (HH, VV, HV -> Pauli RGB) using fixed surface scatterers + BVH shadows.
PolSarImage simulate_polsar_backprojection(const BVH& bvh, const Scene& scene, const SarConfig& cfg);

} // namespace echo_rf
