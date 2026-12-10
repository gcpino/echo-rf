#include "echo_rf/bvh.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

using namespace echo_rf;
using Clock = std::chrono::steady_clock;

int main() {
    Scene scene;
    const uint32_t metal = scene.add_material(Material::metal(0.2f, 1.0f));
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> pos(-40.0f, 40.0f);

    // Build a ~20,000-triangle 3D RF scene
    for (int i = 0; i < 40; ++i) {
        scene.add_sphere({pos(rng), pos(rng), pos(rng)}, 1.5f, 16, 16, metal);
    }

    const auto t_b0 = Clock::now();
    BVH bvh;
    bvh.build(scene.triangles);
    const double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_b0).count();

    std::printf("====================================================================\n");
    std::printf(" echo-rf Benchmark | Triangles: %zu | BVH Nodes: %zu (32 B/node)\n",
                bvh.triangle_count(), bvh.node_count());
    std::printf(" SAH BVH Build Time: %.2f ms\n", build_ms);
    std::printf("====================================================================\n");

    // Pre-generate 500,000 rays
    constexpr size_t kNumRays = 500000;
    std::vector<Ray> rays;
    rays.reserve(kNumRays);
    std::uniform_real_distribution<float> dir_d(-1.0f, 1.0f);
    for (size_t i = 0; i < kNumRays; ++i) {
        rays.push_back(Ray::make({0.0f, 0.0f, 0.0f}, {dir_d(rng), dir_d(rng), dir_d(rng)}));
    }

    // 1. Brute-force reference on 2,000 rays
    constexpr size_t kBfRays = 2000;
    uint64_t bf_hits = 0;
    const auto t_bf0 = Clock::now();
    for (size_t i = 0; i < kBfRays; ++i) {
        if (bvh.intersect_brute_force(rays[i]).valid()) ++bf_hits;
    }
    const double bf_s = std::chrono::duration<double>(Clock::now() - t_bf0).count();
    const double bf_mrays = (static_cast<double>(kBfRays) / bf_s) / 1e6;

    // 2. SAH BVH single-threaded on 500,000 rays
    uint64_t st_hits = 0;
    const auto t_st0 = Clock::now();
    for (size_t i = 0; i < kNumRays; ++i) {
        if (bvh.intersect(rays[i]).valid()) ++st_hits;
    }
    const double st_s = std::chrono::duration<double>(Clock::now() - t_st0).count();
    const double st_mrays = (static_cast<double>(kNumRays) / st_s) / 1e6;

    // 3. SAH BVH multithreaded on 500,000 rays
    const uint32_t n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<uint64_t> mt_counts(n_threads, 0);
    const auto t_mt0 = Clock::now();
    {
        std::vector<std::jthread> workers;
        workers.reserve(n_threads);
        const size_t chunk = (kNumRays + n_threads - 1) / n_threads;
        for (uint32_t t = 0; t < n_threads; ++t) {
            const size_t b = t * chunk;
            const size_t e = std::min(kNumRays, b + chunk);
            workers.emplace_back([&, t, b, e]() {
                uint64_t local_hits = 0;
                for (size_t i = b; i < e; ++i) {
                    if (bvh.intersect(rays[i]).valid()) ++local_hits;
                }
                mt_counts[t] = local_hits;
            });
        }
    }
    const double mt_s = std::chrono::duration<double>(Clock::now() - t_mt0).count();
    const double mt_mrays = (static_cast<double>(kNumRays) / mt_s) / 1e6;
    uint64_t mt_hits = 0;
    for (auto c : mt_counts) mt_hits += c;

    std::printf(" Brute-Force (1T)   : %6.3f MRays/s  (hits=%llu / %zu)\n",
                bf_mrays, static_cast<unsigned long long>(bf_hits), kBfRays);
    std::printf(" SAH BVH     (1T)   : %6.3f MRays/s  (%.1fx speedup, hits=%llu)\n",
                st_mrays, st_mrays / bf_mrays, static_cast<unsigned long long>(st_hits));
    std::printf(" SAH BVH     (%uT)  : %6.3f MRays/s  (%.1fx speedup, hits=%llu)\n",
                n_threads, mt_mrays, mt_mrays / bf_mrays, static_cast<unsigned long long>(mt_hits));
    std::printf("====================================================================\n");
    return 0;
}
