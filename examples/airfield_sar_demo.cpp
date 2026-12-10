#include "echo_rf/bvh.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/sar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace echo_rf;

namespace {

// Deterministic micro-relief for realistic SAR grass/soil clutter
float terrain_height(float x, float y) noexcept {
    const float h1 = std::sin(x * 1.37f) * std::cos(y * 1.19f) * 0.06f;
    const float h2 = std::sin(x * 3.91f + y * 2.73f) * 0.03f;
    return h1 + h2;
}

void add_aircraft(Scene& scene, const Vec3& center, uint32_t mat_id) {
    // Fuselage pointing along -X (nose toward runway)
    scene.add_box({center.x, center.y, center.z + 1.1f}, {5.2f, 1.0f, 1.0f}, mat_id);
    // Swept delta wings
    const float wz = center.z + 1.05f;
    scene.add_triangle({center.x - 1.6f, center.y,        wz},
                       {center.x + 1.4f, center.y - 3.0f, wz},
                       {center.x + 1.6f, center.y,        wz}, mat_id);
    scene.add_triangle({center.x - 1.6f, center.y,        wz},
                       {center.x + 1.6f, center.y,        wz},
                       {center.x + 1.4f, center.y + 3.0f, wz}, mat_id);
    // Vertical tail stabilizer
    scene.add_box({center.x + 2.0f, center.y, center.z + 2.1f}, {1.0f, 0.25f, 1.4f}, mat_id);
}

bool write_ground_truth_ppm(const std::string& path,
                            const BVH& bvh,
                            const SarConfig& cfg,
                            uint32_t m_grass,
                            uint32_t m_runway,
                            uint32_t m_concrete) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << cfg.img_nx << ' ' << cfg.img_ny << "\n255\n";

    const float dx = (cfg.x_max - cfg.x_min) / static_cast<float>(cfg.img_nx - 1);
    const float dy = (cfg.y_max - cfg.y_min) / static_cast<float>(cfg.img_ny - 1);
    const Vec3 sun = normalize(Vec3{-0.55f, -0.35f, 0.75f});

    std::vector<uint8_t> rgb(static_cast<size_t>(cfg.img_nx) * cfg.img_ny * 3);
    for (uint32_t iy = 0; iy < cfg.img_ny; ++iy) {
        const float y = cfg.y_min + static_cast<float>(iy) * dy;
        for (uint32_t ix = 0; ix < cfg.img_nx; ++ix) {
            const float x = cfg.x_min + static_cast<float>(ix) * dx;
            const Hit h = bvh.intersect(Ray::make({x, y, 30.0f}, {0.0f, 0.0f, -1.0f}, 1e-3f, 40.0f));

            float r = 0.08f, g = 0.10f, b = 0.12f;
            if (h.valid()) {
                const float ndotl = 0.45f + 0.55f * std::max(0.0f, dot(h.normal, sun));
                const float h_boost = std::clamp(h.point.z / 10.0f, 0.0f, 1.0f);
                if (h.material_id == m_grass) {
                    r = 0.16f * ndotl;
                    g = 0.24f * ndotl;
                    b = 0.15f * ndotl;
                } else if (h.material_id == m_runway) {
                    // Subtle runway centerline dashes
                    const bool center_dash = (std::fabs(x - 23.5f) < 0.28f) &&
                                             (std::fmod(std::fabs(y + 100.0f), 4.0f) < 2.0f);
                    const float base = center_dash ? 0.80f : 0.13f;
                    r = base * ndotl;
                    g = base * ndotl;
                    b = (base + 0.01f) * ndotl;
                } else if (h.material_id == m_concrete) {
                    r = (0.58f + 0.25f * h_boost) * ndotl;
                    g = (0.56f + 0.25f * h_boost) * ndotl;
                    b = (0.52f + 0.25f * h_boost) * ndotl;
                } else {
                    // Metallic structures / aircraft / tanks / corner reflectors
                    r = (0.68f + 0.30f * h_boost) * ndotl;
                    g = (0.76f + 0.22f * h_boost) * ndotl;
                    b = (0.88f + 0.10f * h_boost) * ndotl;
                }
            }
            // Match write_heatmap_ppm vertical orientation (row 0 = y_max at top)
            const size_t idx = (static_cast<size_t>(cfg.img_ny - 1 - iy) * cfg.img_nx + ix) * 3;
            rgb[idx + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
            rgb[idx + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
            rgb[idx + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
        }
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return out.good();
}

} // namespace

int main(int argc, char** argv) {
    const std::string out_dir = (argc > 1) ? argv[1] : "output";
    std::filesystem::create_directories(out_dir);

    Scene scene;
    // Authentic SAR radiometry: textured grass clutter -> crisp black shadows behind buildings, dark specular runway
    const uint32_t m_grass    = scene.add_material(Material{6.0f, 0.02f, 0.90f, 0.55f});
    const uint32_t m_runway   = scene.add_material(Material{4.5f, 0.004f, 0.04f, 0.04f});
    const uint32_t m_concrete = scene.add_material(Material{5.3f, 0.05f, 0.75f, 2.4f});
    const uint32_t m_metal    = scene.add_material(Material::metal(0.70f, 4.5f));
    const uint32_t m_beacon   = scene.add_material(Material::metal(0.55f, 6.0f));

    // 1. Subdivided rough airfield ground [10..60] x [-26..26]
    constexpr int gx = 48, gy = 48;
    const float gx0 = 10.0f, gx1 = 60.0f, gy0 = -26.0f, gy1 = 26.0f;
    for (int j = 0; j < gy; ++j) {
        const float y0 = gy0 + (gy1 - gy0) * static_cast<float>(j) / static_cast<float>(gy);
        const float y1 = gy0 + (gy1 - gy0) * static_cast<float>(j + 1) / static_cast<float>(gy);
        for (int i = 0; i < gx; ++i) {
            const float x0 = gx0 + (gx1 - gx0) * static_cast<float>(i) / static_cast<float>(gx);
            const float x1 = gx0 + (gx1 - gx0) * static_cast<float>(i + 1) / static_cast<float>(gx);
            scene.add_quad({x0, y0, terrain_height(x0, y0)},
                           {x1, y0, terrain_height(x1, y0)},
                           {x1, y1, terrain_height(x1, y1)},
                           {x0, y1, terrain_height(x0, y1)}, m_grass);
        }
    }

    // 2. Smooth asphalt runway (x in [20, 27], y in [-24, 24]) + edge marker lights
    scene.add_quad({20.0f, -24.0f, 0.10f}, {27.0f, -24.0f, 0.10f},
                   {27.0f,  24.0f, 0.10f}, {20.0f,  24.0f, 0.10f}, m_runway);
    for (float y = -16.0f; y <= 16.0f; y += 4.0f) {
        scene.add_sphere({20.0f, y, 0.35f}, 0.35f, 6, 8, m_metal);
        scene.add_sphere({27.0f, y, 0.35f}, 0.35f, 6, 8, m_metal);
    }

    // 3. Main metallic aircraft hangar (strong dihedral wall + long radar shadow behind it)
    scene.add_box({36.0f, -10.0f, 1.8f}, {8.0f, 10.0f, 3.6f}, m_metal);

    // 4. Control tower (base shaft + elevated cab -> visible SAR layover + shadow)
    scene.add_box({37.0f,  10.5f, 2.5f}, {3.2f, 3.2f, 5.0f}, m_concrete);
    scene.add_box({37.0f,  10.5f, 5.6f}, {4.6f, 4.6f, 1.6f}, m_metal);

    // 5. Two parked fighter/UAV aircraft on the apron
    add_aircraft(scene, {31.5f, -0.5f, 0.0f}, m_metal);
    add_aircraft(scene, {31.5f,  5.5f, 0.0f}, m_metal);

    // 6. Fuel depot (3 spherical metallic tanks)
    scene.add_sphere({46.5f, -13.0f, 1.6f}, 1.6f, 12, 16, m_metal);
    scene.add_sphere({46.5f,  -8.5f, 1.6f}, 1.6f, 12, 16, m_metal);
    scene.add_sphere({46.5f,  -4.0f, 1.6f}, 1.6f, 12, 16, m_metal);

    // 7. Support truck convoy
    scene.add_box({45.0f,  5.0f, 1.1f}, {4.2f, 2.0f, 2.2f}, m_metal);
    scene.add_box({45.0f,  9.5f, 1.1f}, {4.2f, 2.0f, 2.2f}, m_metal);
    scene.add_box({45.0f, 14.0f, 1.1f}, {4.2f, 2.0f, 2.2f}, m_metal);

    // 8. Two calibration trihedral corner reflectors near runway edge
    scene.add_corner_reflector({17.5f, -14.5f, 0.2f}, 1.1f, m_beacon);
    scene.add_corner_reflector({17.5f,  14.5f, 0.2f}, 1.1f, m_beacon);

    BVH bvh;
    bvh.build(scene.triangles);

    SarConfig cfg{};
    cfg.carrier_hz         = 2.0e9f;   // 2.0 GHz S-band UWB SAR (lambda = 0.15 m)
    cfg.bandwidth_hz       = 1.2e9f;   // 1.2 GHz -> 0.125 m range resolution
    cfg.num_pulses         = 360;      // dy = 0.133 m across 48 m aperture -> alias-free 40 m swath
    cfg.range_bins         = 1024;
    cfg.max_range_m        = 95.0f;
    cfg.start_pos          = {0.0f, -24.0f, 18.0f};
    cfg.end_pos            = {0.0f,  24.0f, 18.0f};
    cfg.look_target        = {34.0f,  0.0f,  0.0f};
    cfg.x_min = 14.0f; cfg.x_max = 54.0f;
    cfg.y_min = -20.0f; cfg.y_max = 20.0f;
    cfg.grid_z             = 0.0f;
    cfg.img_nx             = 256;
    cfg.img_ny             = 256;
    cfg.surface_scatterers = 24000;    // Fixed phase-center scatterers + exact BVH shadow rays

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<SarImage> snapshots;
    const auto sar = simulate_sar_backprojection(bvh, scene, cfg, &snapshots, 24);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    write_ground_truth_ppm(out_dir + "/airfield_truth.ppm", bvh, cfg, m_grass, m_runway, m_concrete);
    write_heatmap_ppm(out_dir + "/airfield_sar.ppm", sar.power_db, sar.nx, sar.ny, 42.0f);

    for (size_t i = 0; i < snapshots.size(); ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/focus_%02zu.ppm", i);
        write_heatmap_ppm(out_dir + buf, snapshots[i].power_db, snapshots[i].nx, snapshots[i].ny, 42.0f);
    }

    std::printf("[AIRFIELD SAR] %zu tris | %ux%u px | %u pulses | 24 focus frames in %.1f ms\n",
                scene.triangles.size(), sar.nx, sar.ny, cfg.num_pulses, ms);
    std::printf("[OUT] %s/airfield_truth.ppm, %s/airfield_sar.ppm, focus_00..23.ppm\n",
                out_dir.c_str(), out_dir.c_str());
    return 0;
}
