#include "echo_rf/bvh.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/sar.hpp"

#include <cstdio>

using namespace echo_rf;

int main() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.3f, 1.5f));

    // Three calibration scatterers (trihedral corner reflectors + metallic target)
    scene.add_corner_reflector({20.0f, -6.0f, 0.0f}, 1.4f, metal);
    scene.add_corner_reflector({28.0f,  5.0f, 0.0f}, 1.4f, metal);
    scene.add_sphere({24.0f, 0.0f, 0.0f}, 0.8f, 12, 16, metal);

    BVH bvh;
    bvh.build(scene.triangles);

    SarConfig scfg{};
    scfg.carrier_hz   = 10.0e9f;
    scfg.bandwidth_hz = 1.5e9f;
    scfg.num_pulses   = 64;
    scfg.range_bins   = 512;
    scfg.max_range_m  = 55.0f;
    scfg.start_pos    = {0.0f, -12.0f, 14.0f};
    scfg.end_pos      = {0.0f,  12.0f, 14.0f};
    scfg.look_target  = {24.0f, 0.0f, 0.0f};
    scfg.x_min = 12.0f; scfg.x_max = 36.0f;
    scfg.y_min = -12.0f; scfg.y_max = 12.0f;
    scfg.img_nx = 192;
    scfg.img_ny = 192;
    scfg.rays_az = 96;
    scfg.rays_el = 48;

    const auto img = simulate_sar_backprojection(bvh, scene, scfg);
    if (write_heatmap_ppm("sar_image.ppm", img.power_db, img.nx, img.ny, 35.0f)) {
        std::printf("[SAR 10 GHz] Reconstructed %ux%u Backprojection image -> sar_image.ppm\n",
                    img.nx, img.ny);
    }
    return 0;
}
