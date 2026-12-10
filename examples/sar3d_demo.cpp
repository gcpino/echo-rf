#include "echo_rf/bvh.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/sar.hpp"

#include <chrono>
#include <cstdio>

using namespace echo_rf;
using Clock = std::chrono::steady_clock;

int main() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.35f, 1.5f));

    // 3D scene with scatterers at distinct (X, Y, Z) heights
    scene.add_sphere({18.0f, -3.5f, 1.0f}, 0.7f, 12, 16, metal); // Low target
    scene.add_sphere({21.0f,  3.0f, 5.2f}, 0.7f, 12, 16, metal); // Elevated target (drone)
    scene.add_box   ({23.0f, -1.0f, 2.5f}, {1.2f, 1.2f, 4.0f}, metal); // Vertical metallic tower

    BVH bvh;
    bvh.build(scene.triangles);

    Sar3DConfig cfg{};
    cfg.carrier_hz     = 1.5e9f;   // 1.5 GHz UWB L-band (lambda = 0.20 m -> alias-free 3D volume)
    cfg.bandwidth_hz   = 1.5e9f;   // 0.10 m range resolution
    cfg.aperture_ny    = 22;
    cfg.aperture_nz    = 18;       // 396 2D-aperture pulses (dy = 0.38 m, dz = 0.35 m)
    cfg.range_bins     = 512;
    cfg.max_range_m    = 45.0f;
    cfg.aperture_x     = 0.0f;
    cfg.aperture_y_min = -4.0f; cfg.aperture_y_max = 4.0f;
    cfg.aperture_z_min =  0.5f; cfg.aperture_z_max = 6.5f;
    cfg.look_target    = {20.5f, 0.0f, 3.0f};
    cfg.x_min = 15.0f; cfg.x_max = 26.0f;
    cfg.y_min = -6.0f; cfg.y_max =  6.0f;
    cfg.z_min =  0.0f; cfg.z_max =  7.0f;
    cfg.nx = 64; cfg.ny = 64; cfg.nz = 48;
    cfg.rays_az = 72; cfg.rays_el = 56;

    const auto t0 = Clock::now();
    const auto vol = simulate_sar_3d_backprojection(bvh, scene, cfg);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    const size_t n_pts = write_sar_volume_ply("sar_3d_reconstruction.ply", vol, 16.0f);
    write_heatmap_ppm("sar_3d_mip_xy.ppm", vol.mip_xy(), vol.nx, vol.ny, 26.0f);
    write_heatmap_ppm("sar_3d_mip_xz.ppm", vol.mip_xz(), vol.nx, vol.nz, 26.0f);
    write_heatmap_ppm("sar_3d_mip_yz.ppm", vol.mip_yz(), vol.ny, vol.nz, 26.0f);

    std::printf("[SAR 3D] Reconstructed %ux%ux%u volume (%u pulses) in %.1f ms\n",
                vol.nx, vol.ny, vol.nz, cfg.aperture_ny * cfg.aperture_nz, ms);
    std::printf("[OUT]    sar_3d_reconstruction.ply (%zu 3D points) + MIP heatmaps (XY/XZ/YZ)\n",
                n_pts);
    return 0;
}
