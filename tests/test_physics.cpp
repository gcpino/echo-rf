#include "echo_rf/bvh.hpp"
#include "echo_rf/dsp.hpp"
#include "echo_rf/fmcw.hpp"
#include "echo_rf/image.hpp"
#include "echo_rf/rf_physics.hpp"
#include "echo_rf/sar.hpp"
#include "echo_rf/tracker.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

using namespace echo_rf;

static void test_bvh_parity() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal());
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> pos(-10.0f, 10.0f);

    // ~10,000 triangles across 20 spheres + 20 boxes
    for (int i = 0; i < 20; ++i) {
        scene.add_sphere({pos(rng), pos(rng), pos(rng)}, 1.8f, 16, 16, metal);
        scene.add_box({pos(rng), pos(rng), pos(rng)}, {2.2f, 2.2f, 2.2f}, metal);
    }

    BVH bvh;
    bvh.build(scene.triangles);
    CHECK(bvh.triangle_count() > 9000, "scene has >9k triangles");

    std::uniform_real_distribution<float> dir_d(-1.0f, 1.0f);
    int hits = 0;
    for (int i = 0; i < 1000; ++i) {
        const Ray ray = Ray::make({pos(rng), pos(rng), pos(rng)},
                                  {dir_d(rng), dir_d(rng), dir_d(rng)});
        const Hit h_bvh = bvh.intersect(ray);
        const Hit h_bf  = bvh.intersect_brute_force(ray);
        CHECK(h_bvh.valid() == h_bf.valid(), "BVH hit validity matches brute-force");
        if (h_bvh.valid()) {
            CHECK(std::fabs(h_bvh.t - h_bf.t) < 1e-4f, "BVH hit distance matches brute-force");
            ++hits;
        }
    }
    CHECK(hits > 100, "sufficient ray hits tested");
    std::printf("[PASS] test_bvh_parity (%zu triangles, %zu nodes, 1000 rays, %d hits exact)\n",
                bvh.triangle_count(), bvh.node_count(), hits);
}

static void test_friis_and_two_ray() {
    const float freq = 10.0e9f; // lambda = 0.03 m
    const float lambda = kC0 / freq;

    // 1. Friis free-space path loss at R = 100 m
    const float pr_pt = friis_power_ratio(100.0f, freq);
    const float expected_friis = (lambda / (4.0f * kPi * 100.0f)) * (lambda / (4.0f * kPi * 100.0f));
    CHECK(std::fabs(pr_pt - expected_friis) / expected_friis < 1e-5f, "Friis exact match");

    // 2. Two-Ray Ground Reflection over PEC plane (z = 0)
    Scene scene;
    const uint32_t pec = scene.add_material(Material::metal(0.0f, 1.0f));
    scene.add_quad({-200.0f, -200.0f, 0.0f}, {200.0f, -200.0f, 0.0f},
                   { 200.0f,  200.0f, 0.0f}, {-200.0f, 200.0f, 0.0f}, pec);
    BVH bvh;
    bvh.build(scene.triangles);

    const float ht = 5.0f, hr = 5.0f, dist = 50.0f;
    const Vec3 tx{0.0f, 0.0f, ht};
    const Vec3 rx{dist, 0.0f, hr};

    // Specular ground bounce point is at (dist/2, 0, 0) for ht == hr
    const Vec3 bounce_dir = normalize(Vec3{dist * 0.5f, 0.0f, -ht});
    const Hit g_hit = bvh.intersect(Ray::make(tx, bounce_dir));
    CHECK(g_hit.valid() && std::fabs(g_hit.point.z) < 1e-4f, "ground specular bounce hit");

    const float d_direct  = length(rx - tx);
    const float d_reflect = g_hit.t + length(rx - g_hit.point);
    const Complex gamma   = fresnel_te(dot(-bounce_dir, g_hit.normal), scene.materials[pec], freq);

    const Complex e_ray   = coherent_field_1way(d_direct, freq) +
                            coherent_field_1way(d_reflect, freq, gamma);
    // Analytical Two-Ray PEC result (Gamma = -1)
    const float k = kTwoPi / lambda;
    const Complex e_exact = (lambda / (4.0f * kPi)) * (
        Complex{std::cos(-k * d_direct), std::sin(-k * d_direct)} / d_direct -
        Complex{std::cos(-k * d_reflect), std::sin(-k * d_reflect)} / d_reflect
    );
    const float rel_err = std::abs(e_ray - e_exact) / std::max(1e-12f, std::abs(e_exact));
    CHECK(rel_err < 1e-5f, "Two-Ray Ground Reflection matches analytical interference");

    std::printf("[PASS] test_friis_and_two_ray (rel_err = %.2e)\n", static_cast<double>(rel_err));
}

static void test_fmcw_range_doppler() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.25f, 1.0f));

    // Target 1: 10.0 m away, receding at +8.0 m/s
    // Target 2: 18.0 m away, approaching at -6.0 m/s
    scene.add_sphere({10.0f,  1.2f, 0.0f}, 0.6f, 12, 16, metal, { 8.0f, 0.0f, 0.0f});
    scene.add_sphere({18.0f, -1.5f, 0.0f}, 0.8f, 12, 16, metal, {-6.0f, 0.0f, 0.0f});

    BVH bvh;
    bvh.build(scene.triangles);

    FmcwConfig fcfg{};
    fcfg.carrier_hz   = 77.0e9f;
    fcfg.bandwidth_hz = 750.0e6f; // dR = 0.20 m, Rmax = 25.6 m
    fcfg.chirp_s      = 40.0e-6f; // vmax = 24.3 m/s, dv = 0.76 m/s
    fcfg.num_samples  = 256;
    fcfg.num_chirps   = 64;
    fcfg.noise_std    = 1e-7f;

    TraceConfig tcfg{};
    tcfg.radar_pos   = {0.0f, 0.0f, 0.0f};
    tcfg.boresight   = {1.0f, 0.0f, 0.0f};
    tcfg.fov_az_rad  = 0.5f;
    tcfg.fov_el_rad  = 0.3f;
    tcfg.rays_az     = 128;
    tcfg.rays_el     = 64;
    tcfg.max_bounces = 2;
    tcfg.freq_hz     = fcfg.carrier_hz;

    const auto returns = trace_radar_echoes(bvh, scene, tcfg);
    CHECK(!returns.empty(), "FMCW ray tracer captured returns");

    const auto iq      = synthesize_fmcw_iq(returns, fcfg);
    const auto rd_map  = process_range_doppler(iq, fcfg);
    const auto targets = detect_rd_targets(rd_map, 25.0f, 8);
    CHECK(targets.size() >= 2, "detected at least 2 moving targets");

    bool found_t1 = false, found_t2 = false;
    for (const auto& t : targets) {
        if (std::fabs(t.range_m - 9.4f) < 1.0f && std::fabs(t.velocity_mps - 8.0f) < 1.6f) {
            found_t1 = true;
        }
        if (std::fabs(t.range_m - 17.2f) < 1.0f && std::fabs(t.velocity_mps - (-6.0f)) < 1.6f) {
            found_t2 = true;
        }
    }
    CHECK(found_t1 && found_t2, "both moving targets localized in Range & Doppler");
    std::printf("[PASS] test_fmcw_range_doppler (returns=%zu, dR=%.2f m, dv=%.2f m/s)\n",
                returns.size(), static_cast<double>(fcfg.range_res_m()),
                static_cast<double>(fcfg.vel_res_mps()));
}

static void test_sar_backprojection() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.35f, 1.5f));
    // Metallic target sphere centered at (22.0, 3.0, 0.0)
    const Vec3 true_pos{22.0f, 3.0f, 0.0f};
    scene.add_sphere(true_pos, 0.6f, 10, 12, metal);

    BVH bvh;
    bvh.build(scene.triangles);

    SarConfig scfg{};
    scfg.carrier_hz   = 10.0e9f;
    scfg.bandwidth_hz = 1.5e9f;
    scfg.num_pulses   = 48;
    scfg.range_bins   = 512;
    scfg.max_range_m  = 50.0f;
    scfg.start_pos    = {0.0f, -10.0f, 10.0f};
    scfg.end_pos      = {0.0f,  10.0f, 10.0f};
    scfg.look_target  = {22.0f, 0.0f, 0.0f};
    scfg.x_min = 14.0f; scfg.x_max = 30.0f;
    scfg.y_min = -8.0f; scfg.y_max = 8.0f;
    scfg.grid_z = 0.0f;
    scfg.img_nx = 96;
    scfg.img_ny = 96;
    scfg.rays_az = 80;
    scfg.rays_el = 40;

    const auto img = simulate_sar_backprojection(bvh, scene, scfg);

    // Locate global peak pixel in reconstructed SAR image
    uint32_t best_x = 0, best_y = 0;
    float best_db = -1e9f;
    for (uint32_t iy = 0; iy < img.ny; ++iy) {
        for (uint32_t ix = 0; ix < img.nx; ++ix) {
            if (img.at(ix, iy) > best_db) {
                best_db = img.at(ix, iy);
                best_x = ix;
                best_y = iy;
            }
        }
    }

    const float est_x = scfg.x_min + (scfg.x_max - scfg.x_min) * static_cast<float>(best_x) / static_cast<float>(img.nx - 1);
    const float est_y = scfg.y_min + (scfg.y_max - scfg.y_min) * static_cast<float>(best_y) / static_cast<float>(img.ny - 1);
    const float err_m = std::hypot(est_x - true_pos.x, est_y - true_pos.y);

    CHECK(err_m < 0.85f, "SAR Backprojection localized 3D target within 0.85 m");
    std::printf("[PASS] test_sar_backprojection (peak=(%.2f, %.2f) vs true=(%.2f, %.2f), err=%.2f m)\n",
                static_cast<double>(est_x), static_cast<double>(est_y),
                static_cast<double>(true_pos.x), static_cast<double>(true_pos.y),
                static_cast<double>(err_m));
}

static void test_sar_3d_volumetric() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.35f, 1.5f));
    const Vec3 true_pos{20.0f, 2.0f, 4.5f}; // Elevated 3D target
    scene.add_sphere(true_pos, 0.6f, 10, 12, metal);

    BVH bvh;
    bvh.build(scene.triangles);

    Sar3DConfig cfg{};
    cfg.aperture_ny    = 12;
    cfg.aperture_nz    = 10;
    cfg.aperture_x     = 0.0f;
    cfg.aperture_y_min = -6.0f; cfg.aperture_y_max = 6.0f;
    cfg.aperture_z_min =  1.0f; cfg.aperture_z_max = 9.0f;
    cfg.look_target    = {20.0f, 0.0f, 4.0f};
    cfg.x_min = 16.0f; cfg.x_max = 24.0f;
    cfg.y_min = -4.0f; cfg.y_max =  6.0f;
    cfg.z_min =  1.0f; cfg.z_max =  8.0f;
    cfg.nx = 40; cfg.ny = 40; cfg.nz = 36;
    cfg.rays_az = 64; cfg.rays_el = 48;

    const auto vol = simulate_sar_3d_backprojection(bvh, scene, cfg);

    uint32_t bx = 0, by = 0, bz = 0;
    float best_db = -1e9f;
    for (uint32_t iz = 0; iz < vol.nz; ++iz) {
        for (uint32_t iy = 0; iy < vol.ny; ++iy) {
            for (uint32_t ix = 0; ix < vol.nx; ++ix) {
                if (vol.at(ix, iy, iz) > best_db) {
                    best_db = vol.at(ix, iy, iz);
                    bx = ix; by = iy; bz = iz;
                }
            }
        }
    }

    const Vec3 est = vol.voxel_pos(bx, by, bz);
    const float err_3d = length(est - true_pos);
    CHECK(err_3d < 0.85f, "3D SAR Backprojection localized elevated target in (x, y, z)");
    std::printf("[PASS] test_sar_3d_volumetric (peak=(%.2f, %.2f, %.2f) vs true=(%.2f, %.2f, %.2f), err3D=%.2f m)\n",
                static_cast<double>(est.x), static_cast<double>(est.y), static_cast<double>(est.z),
                static_cast<double>(true_pos.x), static_cast<double>(true_pos.y), static_cast<double>(true_pos.z),
                static_cast<double>(err_3d));
}

static void test_occlusion_multibounce_and_edge_cases() {
    // 1. BVH::occluded() shadow-ray test
    {
        Scene scene;
        const uint32_t metal = scene.add_material(Material::metal());
        scene.add_quad({5.0f, -2.0f, -2.0f}, {5.0f,  2.0f, -2.0f},
                       {5.0f,  2.0f,  2.0f}, {5.0f, -2.0f,  2.0f}, metal);
        BVH bvh;
        bvh.build(scene.triangles);

        const Ray fwd_long  = Ray::make({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1e-4f, 10.0f);
        const Ray fwd_short = Ray::make({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1e-4f, 4.0f);
        const Ray side      = Ray::make({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1e-4f, 10.0f);
        CHECK(bvh.occluded(fwd_long), "blocker quad occludes ray at t=5");
        CHECK(!bvh.occluded(fwd_short), "ray shorter than blocker is not occluded");
        CHECK(!bvh.occluded(side), "clear ray is not occluded");
    }

    // 2. Nadir boresight {0, 0, -1} must not collapse camera basis
    {
        Scene scene;
        const uint32_t metal = scene.add_material(Material::metal(0.4f, 1.0f));
        scene.add_quad({-20.0f, -20.0f, 0.0f}, { 20.0f, -20.0f, 0.0f},
                       { 20.0f,  20.0f, 0.0f}, {-20.0f,  20.0f, 0.0f}, metal);
        BVH bvh;
        bvh.build(scene.triangles);

        TraceConfig tcfg{};
        tcfg.radar_pos   = {0.0f, 0.0f, 10.0f};
        tcfg.boresight   = {0.0f, 0.0f, -1.0f};
        tcfg.up          = {0.0f, 0.0f, 1.0f};
        tcfg.fov_az_rad  = 0.5f;
        tcfg.fov_el_rad  = 0.5f;
        tcfg.rays_az     = 8;
        tcfg.rays_el     = 8;
        tcfg.max_bounces = 1;
        tcfg.num_threads = 1;

        const auto returns = trace_radar_echoes(bvh, scene, tcfg);
        CHECK(returns.size() == 64, "nadir boresight hits ground across full grid");
        float min_r = 1e9f, max_r = 0.0f;
        for (const auto& ret : returns) {
            min_r = std::min(min_r, ret.two_way_path_m);
            max_r = std::max(max_r, ret.two_way_path_m);
        }
        CHECK(max_r - min_r > 0.2f, "nadir rays fan out across distinct slant ranges");
    }

    // 3. 2-bounce bistatic Doppler (static ground -> moving wall -> radar)
    {
        Scene scene;
        const uint32_t mirror = scene.add_material(Material::metal(0.05f, 1.0f));
        const uint32_t wall   = scene.add_material(Material::metal(0.3f, 1.0f));
        scene.add_quad({0.0f, -20.0f, 0.0f}, {20.0f, -20.0f, 0.0f},
                       {20.0f,  20.0f, 0.0f}, { 0.0f,  20.0f, 0.0f}, mirror);
        scene.add_quad({10.0f, -10.0f, 0.0f}, {10.0f,  10.0f, 0.0f},
                       {10.0f,  10.0f, 10.0f}, {10.0f, -10.0f, 10.0f}, wall, {-5.0f, 0.0f, 0.0f});
        BVH bvh;
        bvh.build(scene.triangles);

        TraceConfig tcfg{};
        tcfg.radar_pos   = {0.0f, 0.0f, 5.0f};
        tcfg.boresight   = {5.0f, 0.0f, -5.0f};
        tcfg.fov_az_rad  = 0.05f;
        tcfg.fov_el_rad  = 0.05f;
        tcfg.rays_az     = 3;
        tcfg.rays_el     = 3;
        tcfg.max_bounces = 2;
        tcfg.num_threads = 1;

        const auto returns = trace_radar_echoes(bvh, scene, tcfg);
        bool found_2b = false;
        for (const auto& ret : returns) {
            if (ret.bounces == 2) {
                found_2b = true;
                // Exact bistatic vr = 0.5 * (-5) * (1/sqrt(2) + 1) ~= -4.27 m/s
                CHECK(ret.radial_vel_mps < -3.8f && ret.radial_vel_mps > -4.8f,
                      "2-bounce bistatic Doppler is not diluted by bounce count");
            }
        }
        CHECK(found_2b, "captured 2-bounce ground-to-wall return");
    }

    // 4. Non-power-of-two FMCW config must fail explicitly
    {
        FmcwConfig bad{};
        bad.num_samples = 200;
        bad.num_chirps  = 64;
        const auto rd = process_range_doppler({}, bad);
        CHECK(rd.power_db.empty() && rd.num_range_bins == 0,
              "non-power-of-two FMCW config rejected cleanly");
    }

    // 5. Doppler peak detector wraps at bin 0 / N-1
    {
        RangeDopplerMap map{};
        map.num_doppler_bins = 16;
        map.num_range_bins   = 16;
        map.power_db.assign(16u * 16u, -80.0f);
        map.power_db[0u * 16u + 8u] = 0.0f; // Peak at Doppler edge bin 0
        const auto peaks = detect_rd_targets(map, 20.0f, 4);
        CHECK(peaks.size() == 1 && peaks[0].doppler_bin == 0 && peaks[0].range_bin == 8,
              "Doppler peak at bin 0 detected with circular wrap");
    }

    // 6. Degenerate / out-of-bounds input guards (Fresnel, boresight, FMCW, MIP)
    {
        const Complex g0 = fresnel_te(0.5f, Material::concrete(), 0.0f);
        CHECK(std::isfinite(g0.real()) && std::isfinite(g0.imag()),
              "fresnel_te stays finite at freq_hz == 0");

        Scene scene;
        const uint32_t m = scene.add_material(Material::metal());
        scene.add_box({5.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, m);
        BVH bvh;
        bvh.build(scene.triangles);
        TraceConfig bad_t{};
        bad_t.boresight = {0.0f, 0.0f, 0.0f};
        CHECK(trace_radar_echoes(bvh, scene, bad_t).empty(), "zero boresight returns empty");

        FmcwConfig bad_f{};
        bad_f.chirp_s = 0.0f;
        CHECK(synthesize_fmcw_iq({}, bad_f).empty(), "zero chirp_s returns empty IQ");

        RangeDopplerMap bad_map{};
        bad_map.num_doppler_bins = 8;
        bad_map.num_range_bins   = 8;
        bad_map.power_db.assign(4, 0.0f); // Undersized
        CHECK(detect_rd_targets(bad_map).empty(), "undersized RD map rejected safely");

        SarVolume bad_vol{};
        bad_vol.nx = 4; bad_vol.ny = 4; bad_vol.nz = 4;
        bad_vol.power_db.assign(2, 0.0f);
        CHECK(bad_vol.mip_xy().size() == 16, "undersized SarVolume::mip_xy stays in-bounds");
    }

    std::printf("[PASS] test_occlusion_multibounce_and_edge_cases\n");
}

static void test_ppm_and_ply_export() {
    const std::string ppm_path = (std::filesystem::temp_directory_path() / "echo_rf_test_heatmap.ppm").string();
    const std::string ply_path = (std::filesystem::temp_directory_path() / "echo_rf_test_volume.ply").string();

    const std::vector<float> img(16, -40.0f);
    CHECK(write_heatmap_ppm(ppm_path, img, 4, 4, 45.0f), "write_heatmap_ppm succeeds");
    {
        std::ifstream f(ppm_path, std::ios::binary);
        std::string magic;
        std::getline(f, magic);
        CHECK(magic == "P6", "PPM file has valid P6 header");
    }
    std::remove(ppm_path.c_str());

    SarVolume vol{};
    vol.nx = 2; vol.ny = 2; vol.nz = 2;
    vol.power_db.assign(8, -50.0f);
    vol.power_db[3] = 0.0f;
    const size_t n_pts = write_sar_volume_ply(ply_path, vol, 16.0f);
    CHECK(n_pts == 1, "write_sar_volume_ply exports expected peak voxel");
    {
        std::ifstream f(ply_path);
        std::string magic;
        std::getline(f, magic);
        CHECK(magic == "ply", "PLY file has valid ply header");
    }
    std::remove(ply_path.c_str());

    std::printf("[PASS] test_ppm_and_ply_export\n");
}

static void test_box_normals_and_scatterer_sar() {
    // 1. Every triangle of Scene::add_box() must have an outward-pointing normal
    {
        Scene scene;
        const uint32_t metal = scene.add_material(Material::metal());
        const Vec3 center{3.0f, -2.0f, 5.0f};
        scene.add_box(center, {4.0f, 2.0f, 6.0f}, metal);
        CHECK(scene.triangles.size() == 12, "box has 12 triangles");
        for (const auto& tri : scene.triangles) {
            CHECK(dot(tri.normal, tri.centroid() - center) > 0.0f,
                  "box triangle normal points outward");
        }
    }

    // 2. Fixed-phase-center SAR + progressive snapshots + invalid-config guards
    {
        Scene scene;
        const uint32_t metal = scene.add_material(Material::metal(0.6f, 3.0f));
        scene.add_box({20.0f, 0.0f, 1.0f}, {2.0f, 2.0f, 2.0f}, metal);
        BVH bvh;
        bvh.build(scene.triangles);

        SarConfig cfg{};
        cfg.carrier_hz         = 2.0e9f;
        cfg.bandwidth_hz       = 1.0e9f;
        cfg.num_pulses         = 24;
        cfg.range_bins         = 256;
        cfg.max_range_m        = 50.0f;
        cfg.start_pos          = {0.0f, -8.0f, 10.0f};
        cfg.end_pos            = {0.0f,  8.0f, 10.0f};
        cfg.x_min = 16.0f; cfg.x_max = 24.0f;
        cfg.y_min = -4.0f; cfg.y_max =  4.0f;
        cfg.grid_z             = 1.0f;
        cfg.img_nx             = 32;
        cfg.img_ny             = 32;
        cfg.surface_scatterers = 512;

        std::vector<SarImage> snaps;
        const auto img = simulate_sar_backprojection(bvh, scene, cfg, &snaps, 3);
        CHECK(snaps.size() == 3, "produced requested 3 progressive snapshots");
        CHECK(snaps.back().power_db == img.power_db, "final snapshot matches full SAR image");
        const float peak = *std::max_element(img.power_db.begin(), img.power_db.end());
        CHECK(peak > -100.0f, "scatterer SAR reconstructed non-zero target energy");

        // Invalid bandwidth guard must return cleanly
        SarConfig bad = cfg;
        bad.bandwidth_hz = 0.0f;
        const auto empty_img = simulate_sar_backprojection(bvh, scene, bad);
        CHECK(empty_img.power_db.size() == static_cast<size_t>(bad.img_nx) * bad.img_ny,
              "zero-bandwidth SAR returns default floor image cleanly");

        // Mismatched SarVolume size must be rejected by write_sar_volume_ply
        SarVolume bad_vol{};
        bad_vol.nx = 4; bad_vol.ny = 4; bad_vol.nz = 4;
        bad_vol.power_db.assign(8, 0.0f);
        CHECK(write_sar_volume_ply((std::filesystem::temp_directory_path() / "echo_rf_should_not_exist.ply").string(), bad_vol) == 0,
              "write_sar_volume_ply rejects undersized power_db");
    }

    std::printf("[PASS] test_box_normals_and_scatterer_sar\n");
}

static void test_obj_cfar_polsar_and_micro_doppler() {
    // 1. Wavefront .obj loader (quads, v/vt/vn syntax, negative indices, scale & offset)
    {
        const std::string obj_path = (std::filesystem::temp_directory_path() / "echo_rf_test_mesh.obj").string();
        {
            std::ofstream f(obj_path);
            f << "# indented vertices + valid quad + negative-index tri + corrupt face\n"
              << "  v 0 0 0\r\n\tv 2 0 0\n  v 2 2 0\nv 0 2 0\n"
              << "  f 1/1/1 2/2/1 3/3/1 4/4/1\n"
              << "f -4 -3 -2\n"
              << "f 1 2 999 4\n";
        }
        Scene scene;
        const uint32_t m = scene.add_material(Material::metal());
        const size_t n_tris = scene.load_obj(obj_path, m, {10.0f, 0.0f, 0.0f}, 0.5f);
        std::remove(obj_path.c_str());
        CHECK(n_tris == 3, "load_obj handles indented lines & rejects corrupt face");
        CHECK(std::fabs(scene.triangles[0].v0.x - 10.0f) < 1e-5f, "load_obj applied offset");
    }

    // 2. TM Fresnel Brewster-angle zero, PEC +1 limit, & Bragg/SPM rough-surface invariance
    {
        const Material glass{4.0f, 0.0f, 0.0f, 1.0f}; // lossless dielectric, n = 2 -> tan(theta_B) = 2
        const float cos_b = 1.0f / std::sqrt(1.0f + glass.permittivity_r);
        const Complex g_b = fresnel_tm(cos_b, glass, 10.0e9f);
        CHECK(std::abs(g_b) < 1e-5f, "fresnel_tm vanishes at exact Brewster angle");
        const Complex g_pec = fresnel_tm(0.5f, Material::metal(), 10.0e9f);
        CHECK(std::fabs(g_pec.real() - 1.0f) < 1e-5f, "fresnel_tm equals +1 in PEC limit");

        // Bragg/SPM: equal at normal incidence and strictly in-phase past Brewster on rough grass
        const Material grass{6.0f, 0.02f, 0.9f, 1.0f};
        const Complex b_hh0 = bragg_hh(1.0f, grass, 2.0e9f);
        const Complex b_vv0 = bragg_vv(1.0f, grass, 2.0e9f);
        CHECK(std::abs(b_hh0 - b_vv0) < 1e-5f, "bragg_hh == bragg_vv at normal incidence");
        const Complex b_hh72 = bragg_hh(0.3f, grass, 2.0e9f); // 72.5 deg > theta_B (67.8 deg)
        const Complex b_vv72 = bragg_vv(0.3f, grass, 2.0e9f);
        CHECK(std::abs(b_hh72 + b_vv72) > std::abs(b_hh72 - b_vv72),
              "bragg_hh and bragg_vv stay in-phase past Brewster (odd-bounce Pauli Blue)");
    }

    // 3. 2D CA-CFAR detector on synthetic Range-Doppler peak
    {
        RangeDopplerMap map{};
        map.num_doppler_bins = 32;
        map.num_range_bins   = 64;
        map.cfg.bandwidth_hz = 750.0e6f;
        map.cfg.chirp_s      = 40.0e-6f;
        map.cfg.num_samples  = 128;
        map.cfg.num_chirps   = 32;
        map.power_db.assign(32u * 64u, -60.0f);
        map.power_db[10u * 64u + 24u] = -10.0f; // +50 dB SNR target
        const auto hits = detect_rd_cfar(map);
        CHECK(hits.size() == 1 && hits[0].doppler_bin == 10 && hits[0].range_bin == 24,
              "2D CA-CFAR detected synthetic high-SNR target");

        // Small nd=2 with wide CFAR training window must clamp safely without negative modulo
        RangeDopplerMap tiny{};
        tiny.num_doppler_bins = 2;
        tiny.num_range_bins   = 16;
        tiny.power_db.assign(32, -60.0f);
        tiny.power_db[8] = -10.0f;
        CfarConfig wide{};
        wide.train_d = 20;
        const auto tiny_hits = detect_rd_cfar(tiny, wide);
        CHECK(tiny_hits.size() == 1 && tiny_hits[0].range_bin == 8,
              "2D CA-CFAR clamps wide Doppler window safely on tiny maps");
    }

    // 4. Polarimetric Pauli RGB SAR & PPM export
    {
        Scene scene;
        const uint32_t m = scene.add_material(Material::metal(0.5f, 3.0f));
        scene.add_box({20.0f, 0.0f, 1.0f}, {3.0f, 3.0f, 2.0f}, m);
        BVH bvh;
        bvh.build(scene.triangles);

        SarConfig cfg{};
        cfg.carrier_hz         = 2.0e9f;
        cfg.bandwidth_hz       = 1.0e9f;
        cfg.num_pulses         = 16;
        cfg.range_bins         = 256;
        cfg.max_range_m        = 50.0f;
        cfg.start_pos          = {0.0f, -6.0f, 10.0f};
        cfg.end_pos            = {0.0f,  6.0f, 10.0f};
        cfg.x_min = 16.0f; cfg.x_max = 24.0f;
        cfg.y_min = -4.0f; cfg.y_max =  4.0f;
        cfg.img_nx = 24; cfg.img_ny = 24;
        cfg.surface_scatterers = 512;

        const auto pol = simulate_polsar_backprojection(bvh, scene, cfg);
        const std::string ppath = (std::filesystem::temp_directory_path() / "echo_rf_test_pauli.ppm").string();
        CHECK(write_pauli_ppm(ppath, pol, 38.0f), "write_pauli_ppm succeeds");
        std::remove(ppath.c_str());
    }

    // 5. Micro-Doppler STFT spectrogram peak frequency accuracy
    {
        const float prf = 1024.0f;
        const float fc  = 24.0e9f;
        const float fd  = 128.0f; // Pure tone at +128 Hz -> bin 64 + 16 = 80 in 128-pt fftshifted STFT
        std::vector<Complex> sig(512);
        for (size_t n = 0; n < sig.size(); ++n) {
            const float ph = kTwoPi * fd * static_cast<float>(n) / prf;
            sig[n] = {std::cos(ph), std::sin(ph)};
        }
        const auto spec = compute_micro_doppler_stft(sig, 128, 32, prf, fc);
        CHECK(spec.num_frames == 13 && spec.num_doppler_bins == 128, "STFT dimensions match");
        uint32_t best_d = 0;
        float best_v = -1e9f;
        for (uint32_t d = 0; d < spec.num_doppler_bins; ++d) {
            const float v = spec.power_db[static_cast<size_t>(d) * spec.num_frames + 6];
            if (v > best_v) { best_v = v; best_d = d; }
        }
        CHECK(best_d == 80, "STFT localized Doppler tone at exact bin 80");
    }

    std::printf("[PASS] test_obj_cfar_polsar_and_micro_doppler\n");
}

static void test_kalman_tracker_and_occlusion() {
    // 1. Synthetic constant-velocity Kalman filtering + 5-frame occlusion coasting + clutter rejection
    {
        TrackerConfig cfg{};
        cfg.sigma_accel_mps2 = 0.5f;
        cfg.sigma_range_m    = 0.50f;
        cfg.sigma_vel_mps    = 0.60f;
        cfg.confirm_hits     = 3;
        cfg.max_coast_frames = 8;
        cfg.min_abs_vel_mps  = 1.0f;

        RangeDopplerTracker tracker(cfg);
        std::mt19937 rng(0x5A11A0u);
        std::normal_distribution<float> nr(0.0f, 0.50f);
        std::normal_distribution<float> nv(0.0f, 0.60f);

        const float dt = 0.1f;
        uint32_t track_id = 0;
        double sum_sq_raw = 0.0;
        double sum_sq_kf  = 0.0;
        int eval_count = 0;

        for (int f = 0; f < 40; ++f) {
            const float t = static_cast<float>(f) * dt;
            const float true_r = 15.0f + 8.0f * t;
            const float true_v = 8.0f;

            std::vector<DetectedTarget> dets;
            // Static clutter at v = 0 must be ignored
            dets.push_back(DetectedTarget{12.0f, 0.0f, -15.0f, 30, 32});
            // Occlusion dropout for frames 20..24 (5 consecutive frames)
            const bool occluded = (f >= 20 && f <= 24);
            if (!occluded) {
                const float mr = true_r + nr(rng);
                const float mv = true_v + nv(rng);
                dets.push_back(DetectedTarget{mr, mv, -10.0f, 0, 0});
                tracker.step(dt, dets);
                const auto conf = tracker.confirmed_tracks();
                if (f >= 5) {
                    CHECK(conf.size() == 1, "Synthetic tracker maintains single confirmed track");
                    if (track_id == 0) track_id = conf[0].id;
                    CHECK(conf[0].id == track_id, "Synthetic track preserves ID after occlusion");
                    sum_sq_raw += static_cast<double>((mr - true_r) * (mr - true_r));
                    sum_sq_kf  += static_cast<double>((conf[0].range_m - true_r) * (conf[0].range_m - true_r));
                    ++eval_count;
                }
            } else {
                tracker.step(dt, dets);
                const auto conf = tracker.confirmed_tracks();
                CHECK(conf.size() == 1 && conf[0].id == track_id, "Track coasts through 5-frame occlusion");
                CHECK(conf[0].missed_frames == static_cast<uint32_t>(f - 19), "Missed-frame counter accurate");
                CHECK(std::abs(conf[0].range_m - true_r) < 1.0f, "Coasted range prediction stays accurate");
            }
        }
        const double rmse_raw = std::sqrt(sum_sq_raw / static_cast<double>(eval_count));
        const double rmse_kf  = std::sqrt(sum_sq_kf / static_cast<double>(eval_count));
        CHECK(rmse_kf < rmse_raw, "Kalman filter reduces range RMSE below raw noisy measurements");
    }

    // 2. Closed-loop 77 GHz BVH -> FMCW -> CA-CFAR -> Kalman tracker with real BVH occlusion
    {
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
        tcfg.rays_az     = 96;
        tcfg.rays_el     = 48;
        tcfg.max_bounces = 1;
        tcfg.freq_hz     = fcfg.carrier_hz;

        CfarConfig cfar{};
        cfar.guard_r      = 2;
        cfar.guard_d      = 1;
        cfar.train_r      = 5;
        cfar.train_d      = 3;
        cfar.threshold_db = 13.0f;
        cfar.max_targets  = 8;

        TrackerConfig trcfg{};
        trcfg.sigma_accel_mps2 = 2.0f;
        trcfg.sigma_range_m    = fcfg.range_res_m();
        trcfg.sigma_vel_mps    = fcfg.vel_res_mps();
        trcfg.confirm_hits     = 3;
        trcfg.max_coast_frames = 10;
        trcfg.min_abs_vel_mps  = 1.5f;

        RangeDopplerTracker tracker(trcfg);
        const float dt = 0.08f;
        uint32_t uav_track_id = 0;
        int coasted_frames = 0;
        bool reacquired_after_occlusion = false;

        for (int f = 0; f < 24; ++f) {
            const float t = static_cast<float>(f) * dt;
            Scene scene;
            const uint32_t metal    = scene.add_material(Material::metal(0.35f, 2.0f));
            const uint32_t concrete = scene.add_material(Material::concrete(5.3f, 0.35f));

            // Static concrete occluder wall blocking y in [-0.6, 1.4] at x = 18 m
            scene.add_box({18.0f, 0.4f, 1.2f}, {1.6f, 2.0f, 4.0f}, concrete, {0.0f, 0.0f, 0.0f});

            // Approaching UAV: starts clear of wall shadow (y=5.2m), crosses behind wall, then emerges
            const Vec3 uav_pos{34.0f - 6.0f * t, 5.2f - 4.2f * t, 1.4f};
            const Vec3 uav_vel{-6.0f, -4.2f, 0.0f};
            scene.add_sphere(uav_pos, 0.75f, 10, 14, metal, uav_vel);

            BVH bvh;
            bvh.build(scene.triangles);

            const auto rets = trace_radar_echoes(bvh, scene, tcfg);
            const auto iq   = synthesize_fmcw_iq(rets, fcfg, static_cast<uint64_t>(100 + f));
            const auto rd   = process_range_doppler(iq, fcfg);
            const auto dets = detect_rd_cfar(rd, cfar);
            tracker.step(dt, dets);

            const auto conf = tracker.confirmed_tracks();
            if (f >= 4) {
                CHECK(!conf.empty(), "Closed-loop radar tracker confirmed UAV track");
                const Track* uav_tr = nullptr;
                for (const auto& tr : conf) {
                    if (tr.vel_mps < -3.0f) { uav_tr = &tr; break; }
                }
                CHECK(uav_tr != nullptr, "Approaching UAV track present");
                if (uav_track_id == 0) {
                    uav_track_id = uav_tr->id;
                } else {
                    CHECK(uav_tr->id == uav_track_id, "UAV kept continuous track ID across BVH occlusion");
                }
                if (uav_tr->missed_frames > 0) {
                    ++coasted_frames;
                } else if (coasted_frames > 0) {
                    reacquired_after_occlusion = true;
                }
            }
        }
        CHECK(coasted_frames >= 2, "UAV actually occluded by BVH wall and coasted");
        CHECK(reacquired_after_occlusion, "UAV re-acquired with same ID after emerging from BVH wall");
        std::printf("[PASS] test_kalman_tracker_and_occlusion (coasted=%d frames, ID=%u continuous)\n",
                    coasted_frames, uav_track_id);
    }
}

int main() {
    test_bvh_parity();
    test_friis_and_two_ray();
    test_fmcw_range_doppler();
    test_sar_backprojection();
    test_sar_3d_volumetric();
    test_occlusion_multibounce_and_edge_cases();
    test_ppm_and_ply_export();
    test_box_normals_and_scatterer_sar();
    test_obj_cfar_polsar_and_micro_doppler();
    test_kalman_tracker_and_occlusion();
    std::printf("ALL ECHO-RF ANALYTICAL & PHYSICS GATES PASSED\n");
    return 0;
}
