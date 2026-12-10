#include "echo_rf/bvh.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/sar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace echo_rf;

namespace {

bool write_truth_ppm(const std::string& path,
                     const BVH& bvh,
                     const SarConfig& cfg,
                     uint32_t m_ground) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << cfg.img_nx << ' ' << cfg.img_ny << "\n255\n";

    const float dx = (cfg.x_max - cfg.x_min) / static_cast<float>(cfg.img_nx - 1);
    const float dy = (cfg.y_max - cfg.y_min) / static_cast<float>(cfg.img_ny - 1);
    const Vec3 sun = normalize(Vec3{-0.55f, -0.35f, 0.76f});

    std::vector<uint8_t> rgb(static_cast<size_t>(cfg.img_nx) * cfg.img_ny * 3);
    for (uint32_t iy = 0; iy < cfg.img_ny; ++iy) {
        const float y = cfg.y_min + static_cast<float>(iy) * dy;
        for (uint32_t ix = 0; ix < cfg.img_nx; ++ix) {
            const float x = cfg.x_min + static_cast<float>(ix) * dx;
            const Hit h = bvh.intersect(Ray::make({x, y, 25.0f}, {0.0f, 0.0f, -1.0f}, 1e-3f, 35.0f));

            float r = 0.08f, g = 0.10f, b = 0.12f;
            if (h.valid()) {
                const float ndotl = 0.35f + 0.65f * std::max(0.0f, dot(h.normal, sun));
                if (h.material_id == m_ground) {
                    r = 0.15f * ndotl;
                    g = 0.21f * ndotl;
                    b = 0.16f * ndotl;
                } else {
                    const float hz = std::clamp(h.point.z / 7.0f, 0.0f, 1.0f);
                    r = (0.62f + 0.34f * hz) * ndotl;
                    g = (0.70f + 0.26f * hz) * ndotl;
                    b = (0.82f + 0.16f * hz) * ndotl;
                }
            }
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
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <mesh.obj> <out_prefix>\n", argv[0]);
        return 1;
    }
    const std::string obj_path   = argv[1];
    const std::string out_prefix = argv[2];

    Scene scene;
    const uint32_t m_metal  = scene.add_material(Material::metal(0.65f, 4.5f));
    const uint32_t m_ground = scene.add_material(Material{6.0f, 0.02f, 0.90f, 0.40f});

    const size_t n_loaded = scene.load_obj(obj_path, m_metal);
    if (n_loaded == 0) {
        std::fprintf(stderr, "[ERR] Failed to load triangles from %s\n", obj_path.c_str());
        return 1;
    }

    // Rotate Y-up (.obj convention) -> Z-up (radar world) and auto-fit to 10 m span at (22, 0, z>=0)
    AABB box;
    for (auto& tri : scene.triangles) {
        auto rot = [](const Vec3& p) noexcept -> Vec3 { return {p.x, -p.z, p.y}; };
        const Vec3 a = rot(tri.v0);
        const Vec3 b = rot(tri.v0 + tri.e1);
        const Vec3 c = rot(tri.v0 + tri.e2);
        tri = Triangle::make(a, b, c, tri.material_id, tri.velocity);
        box.expand(a);
        box.expand(b);
        box.expand(c);
    }

    const Vec3 ext = box.bmax - box.bmin;
    const float max_dim = std::max({ext.x, ext.y, ext.z, 1e-4f});
    const float scale = 10.5f / max_dim;
    const Vec3 mid = (box.bmin + box.bmax) * 0.5f;

    for (auto& tri : scene.triangles) {
        auto xform = [&](const Vec3& p) noexcept -> Vec3 {
            return {
                (p.x - mid.x) * scale + 22.0f,
                (p.y - mid.y) * scale,
                (p.z - box.bmin.z) * scale
            };
        };
        const Vec3 a = xform(tri.v0);
        const Vec3 b = xform(tri.v0 + tri.e1);
        const Vec3 c = xform(tri.v0 + tri.e2);
        tri = Triangle::make(a, b, c, tri.material_id, tri.velocity);
    }

    // Add ground plane so the mesh casts a crisp geometric radar shadow down-range (+X)
    scene.add_quad({8.0f, -14.0f, 0.0f}, {38.0f, -14.0f, 0.0f},
                   {38.0f,  14.0f, 0.0f}, { 8.0f,  14.0f, 0.0f}, m_ground);

    const auto tb0 = std::chrono::steady_clock::now();
    BVH bvh;
    bvh.build(scene.triangles);
    const double bvh_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tb0).count();

    SarConfig cfg{};
    cfg.carrier_hz         = 2.5e9f;   // 2.5 GHz S-band UWB (lambda = 0.12 m)
    cfg.bandwidth_hz       = 2.0e9f;   // 2.0 GHz -> 0.075 m range resolution
    cfg.num_pulses         = 300;      // dy = 0.093 m across 28 m aperture -> alias-free 20 m swath
    cfg.range_bins         = 1024;
    cfg.max_range_m        = 60.0f;
    cfg.start_pos          = {0.0f, -14.0f, 15.0f};
    cfg.end_pos            = {0.0f,  14.0f, 15.0f};
    cfg.look_target        = {22.0f,  0.0f,  1.5f};
    cfg.x_min = 12.0f; cfg.x_max = 32.0f;
    cfg.y_min = -10.0f; cfg.y_max = 10.0f;
    cfg.grid_z             = 1.2f;
    cfg.img_nx             = 256;
    cfg.img_ny             = 256;
    cfg.surface_scatterers = 32000;

    const auto ts0 = std::chrono::steady_clock::now();
    const auto sar = simulate_sar_backprojection(bvh, scene, cfg);
    const double sar_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ts0).count();

    write_truth_ppm(out_prefix + "_truth.ppm", bvh, cfg, m_ground);
    write_heatmap_ppm(out_prefix + "_sar.ppm", sar.power_db, sar.nx, sar.ny, 40.0f);

    std::printf("[OBJ SAR] %s | %zu tris | BVH %.1f ms | SAR %.1f ms\n",
                obj_path.c_str(), n_loaded, bvh_ms, sar_ms);
    return 0;
}
