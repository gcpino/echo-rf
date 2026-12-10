#include "echo_rf/bvh.hpp"
#include "echo_rf/fmcw.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/sar.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace echo_rf;

int main(int argc, char** argv) {
    const std::string out_dir = (argc > 1) ? argv[1] : "output";
    std::filesystem::create_directories(out_dir);

    // 1. Polarimetric Pauli RGB SAR over a mini airfield scene
    {
        Scene scene;
        const uint32_t m_grass  = scene.add_material(Material{6.0f, 0.02f, 0.85f, 0.55f});
        const uint32_t m_runway = scene.add_material(Material{4.5f, 0.004f, 0.04f, 0.04f});
        const uint32_t m_metal  = scene.add_material(Material::metal(0.65f, 4.5f));
        const uint32_t m_conc   = scene.add_material(Material{5.3f, 0.05f, 0.70f, 2.4f});

        scene.add_quad({10.0f, -24.0f, 0.0f}, {58.0f, -24.0f, 0.0f},
                       {58.0f,  24.0f, 0.0f}, {10.0f,  24.0f, 0.0f}, m_grass);
        scene.add_quad({20.0f, -24.0f, 0.05f}, {27.0f, -24.0f, 0.05f},
                       {27.0f,  24.0f, 0.05f}, {20.0f,  24.0f, 0.05f}, m_runway);
        scene.add_box({36.0f, -10.0f, 1.8f}, {8.0f, 10.0f, 3.6f}, m_metal);
        scene.add_box({37.0f,  10.5f, 2.5f}, {3.2f,  3.2f, 5.0f}, m_conc);
        scene.add_box({45.0f,   5.0f, 1.1f}, {4.2f,  2.0f, 2.2f}, m_metal);
        scene.add_box({45.0f,  10.0f, 1.1f}, {4.2f,  2.0f, 2.2f}, m_metal);
        scene.add_sphere({46.5f, -11.0f, 1.6f}, 1.6f, 12, 16, m_metal);
        scene.add_sphere({46.5f,  -6.0f, 1.6f}, 1.6f, 12, 16, m_metal);

        BVH bvh;
        bvh.build(scene.triangles);

        SarConfig cfg{};
        cfg.carrier_hz         = 2.0e9f;
        cfg.bandwidth_hz       = 1.2e9f;
        cfg.num_pulses         = 480;
        cfg.range_bins         = 1024;
        cfg.max_range_m        = 95.0f;
        cfg.start_pos          = {0.0f, -22.0f, 18.0f};
        cfg.end_pos            = {0.0f,  22.0f, 18.0f};
        cfg.x_min = 14.0f; cfg.x_max = 54.0f;
        cfg.y_min = -20.0f; cfg.y_max = 20.0f;
        cfg.img_nx = 256; cfg.img_ny = 256;
        cfg.surface_scatterers = 24000;

        const auto t0 = std::chrono::steady_clock::now();
        const auto pol = simulate_polsar_backprojection(bvh, scene, cfg);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        write_pauli_ppm(out_dir + "/airfield_pauli.ppm", pol, 46.0f);
        std::printf("[POLSAR] Reconstructed 256x256 Pauli RGB (HH/VV/HV) in %.1f ms -> %s/airfield_pauli.ppm\n",
                    ms, out_dir.c_str());
    }

    // 2. Micro-Doppler STFT Spectrogram of a hovering 2-blade UAV rotor at 24 GHz
    {
        const float fc       = 24.0e9f;   // 24 GHz ISM radar (lambda = 1.25 cm)
        const float prf      = 4096.0f;   // 4096 Hz slow-time PRF -> v_max = +-12.8 m/s
        const float f_rot    = 6.0f;      // 6 rev/s rotor
        const float l_blade  = 0.28f;     // 28 cm blade radius -> v_tip = 2*pi*6*0.28 = 10.56 m/s
        const uint32_t n_pts = 4096;      // 1.0 s capture
        const double k_2way  = (4.0 * 3.14159265358979323846 * static_cast<double>(fc)) / static_cast<double>(kC0);

        std::vector<Complex> stream(n_pts, Complex{0.0f, 0.0f});
        for (uint32_t n = 0; n < n_pts; ++n) {
            const double t = static_cast<double>(n) / static_cast<double>(prf);
            const double theta = 2.0 * 3.14159265358979323846 * static_cast<double>(f_rot) * t;
            // Stationary fuselage hub + 2 rotating blades (integrated over 8 scatterers per blade)
            Complex s{1.2f, 0.0f};
            for (int blade = 0; blade < 2; ++blade) {
                const double ang = theta + static_cast<double>(blade) * 3.14159265358979323846;
                for (int k = 1; k <= 8; ++k) {
                    const double r_pos = static_cast<double>(l_blade) * (static_cast<double>(k) / 8.0);
                    const double dr = r_pos * std::cos(ang);
                    const double ph = std::fmod(-k_2way * dr, 6.28318530717958647692);
                    s += Complex{0.18f * static_cast<float>(std::cos(ph)),
                                 0.18f * static_cast<float>(std::sin(ph))};
                }
            }
            stream[n] = s;
        }

        const auto spec = compute_micro_doppler_stft(stream, 128, 16, prf, fc);
        write_heatmap_ppm(out_dir + "/micro_doppler_rotor.ppm", spec.power_db,
                          spec.num_frames, spec.num_doppler_bins, 36.0f);
        std::printf("[MICRO-DOPPLER] Computed %ux%u STFT spectrogram (v_max=+-%.1f m/s) -> %s/micro_doppler_rotor.ppm\n",
                    spec.num_frames, spec.num_doppler_bins,
                    static_cast<double>(spec.max_vel_mps()), out_dir.c_str());
    }

    return 0;
}
