#pragma once

#include "echo_rf/geometry.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace echo_rf {

// Cache-friendly 32-byte flat BVH node (2 nodes per 64B cache line, zero pointers).
struct alignas(32) BVHNode {
    Vec3     bmin;
    uint32_t left_first = 0; // Leaf: first triangle index; Internal: left child index (right = left + 1)
    Vec3     bmax;
    uint32_t tri_count  = 0; // 0 = internal node, > 0 = leaf node

    constexpr bool is_leaf() const noexcept { return tri_count > 0; }
};

static_assert(sizeof(BVHNode) == 32, "BVHNode must be exactly 32 bytes (half a 64B cache line)");

class BVH {
public:
    // Build a flat SAH BVH over `tris`. Copies and reorders triangles for contiguous leaf access.
    void build(std::span<const Triangle> tris);

    // Zero-allocation iterative nearest-hit traversal (64-entry fixed stack).
    Hit intersect(const Ray& ray) const noexcept;

    // Fast shadow/occlusion ray query (returns true on any hit in [t_min, t_max]).
    bool occluded(const Ray& ray) const noexcept;

    // Reference O(N) brute-force intersection for exact parity verification & benchmarking.
    Hit intersect_brute_force(const Ray& ray) const noexcept;

    const std::vector<BVHNode>&  nodes() const noexcept { return nodes_; }
    const std::vector<Triangle>& triangles() const noexcept { return tris_; }
    size_t node_count() const noexcept { return nodes_.size(); }
    size_t triangle_count() const noexcept { return tris_.size(); }

private:
    void subdivide(uint32_t node_idx, uint32_t depth, std::vector<Vec3>& centroids);
    void update_bounds(uint32_t node_idx) noexcept;

    std::vector<BVHNode>  nodes_;
    std::vector<Triangle> tris_;
};

// Möller-Trumbore ray-triangle intersection (double-sided for thin RF reflectors).
bool intersect_triangle(const Ray& ray, const Triangle& tri, float& out_t) noexcept;

} // namespace echo_rf
