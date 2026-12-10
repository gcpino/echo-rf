#include "echo_rf/bvh.hpp"
#include "echo_rf/fmcw.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/rf_physics.hpp"

#include <cstdio>

using namespace echo_rf;

int main() {
    Scene scene;
    const uint32_t metal    = scene.add_material(Material::metal(0.25f, 1.2f));
    const uint32_t concrete = scene.add_material(Material::concrete(5.3f, 0.35f));

    // Ground plane + 3 moving targets (car, drone, oncoming truck)
    scene.add_quad({0.0f, -20.0f, -1.0f}, {60.0f, -20.0f, -1.0f},
                   {60.0f, 20.0f, -1.0f}, {0.0f, 20.0f, -1.0f}, concrete);
    scene.add_box({14.0f,  2.5f, 0.2f}, {3.8f, 1.8f, 1.4f}, metal, { 11.0f, 0.0f, 0.0f});
    scene.add_sphere({22.0f, -3.0f, 1.8f}, 0.7f, 12, 16, metal, {-14.0f, 0.0f, 0.0f});
    scene.add_box({34.0f,  0.0f, 0.8f}, {5.0f, 2.2f, 2.4f}, metal, { -5.0f, 0.0f, 0.0f});

    BVH bvh;
    bvh.build(scene.triangles);

    FmcwConfig fcfg{};
    fcfg.carrier_hz   = 77.0e9f;
    fcfg.bandwidth_hz = 375.0e6f; // dR = 0.40 m, Rmax = 51.2 m
    fcfg.chirp_s      = 40.0e-6f;
    fcfg.num_samples  = 256;
    fcfg.num_chirps   = 64;
    fcfg.noise_std    = 2e-7f;

    TraceConfig tcfg{};
    tcfg.radar_pos   = {0.0f, 0.0f, 0.8f};
    tcfg.boresight   = {1.0f, 0.0f, 0.0f};
    tcfg.fov_az_rad  = 0.7f;
    tcfg.fov_el_rad  = 0.35f;
    tcfg.rays_az     = 192;
    tcfg.rays_el     = 96;
    tcfg.max_bounces = 2;
    tcfg.freq_hz     = fcfg.carrier_hz;

    const auto returns = trace_radar_echoes(bvh, scene, tcfg);
    const auto iq      = synthesize_fmcw_iq(returns, fcfg);
    const auto rd_map  = process_range_doppler(iq, fcfg);
    const auto targets = detect_rd_targets(rd_map, 28.0f, 6);

    std::printf("[FMCW 77 GHz] Traced %zu coherent returns | dR=%.2f m | dv=%.2f m/s\n",
                returns.size(), static_cast<double>(fcfg.range_res_m()),
                static_cast<double>(fcfg.vel_res_mps()));
    for (size_t i = 0; i < targets.size(); ++i) {
        std::printf("  Target #%zu: range=%5.2f m | vel=%+6.2f m/s | power=%6.1f dB\n",
                    i + 1, static_cast<double>(targets[i].range_m),
                    static_cast<double>(targets[i].velocity_mps),
                    static_cast<double>(targets[i].power_db));
    }

    if (write_heatmap_ppm("fmcw_range_doppler.ppm", rd_map.power_db,
                          rd_map.num_range_bins, rd_map.num_doppler_bins, 45.0f)) {
        std::printf("[OUT] Wrote fmcw_range_doppler.ppm (%ux%u)\n",
                    rd_map.num_range_bins, rd_map.num_doppler_bins);
    }
    return 0;
}
