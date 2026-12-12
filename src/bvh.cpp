#include "echo_rf/bvh.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace echo_rf {

namespace {

inline float intersect_aabb(const Ray& ray, const Vec3& bmin, const Vec3& bmax, float best_t) noexcept {
    const float tx1 = (bmin.x - ray.origin.x) * ray.inv_dir.x;
    const float tx2 = (bmax.x - ray.origin.x) * ray.inv_dir.x;
    float tmin = std::min(tx1, tx2);
    float tmax = std::max(tx1, tx2);

    const float ty1 = (bmin.y - ray.origin.y) * ray.inv_dir.y;
    const float ty2 = (bmax.y - ray.origin.y) * ray.inv_dir.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    tmax = std::min(tmax, std::max(ty1, ty2));

    const float tz1 = (bmin.z - ray.origin.z) * ray.inv_dir.z;
    const float tz2 = (bmax.z - ray.origin.z) * ray.inv_dir.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    tmax = std::min(tmax, std::max(tz1, tz2));

    if (tmax >= std::max(tmin, ray.t_min) && tmin < best_t) {
        return tmin;
    }
    return kInf;
}

constexpr int      kSahBins   = 8;
constexpr uint32_t kLeafMax   = 4;
constexpr uint32_t kMaxDepth  = 32;

struct SahBin {
    AABB     bounds;
    uint32_t count = 0;
};

} // namespace

bool intersect_triangle(const Ray& ray, const Triangle& tri, float& out_t) noexcept {
    const Vec3 h = cross(ray.dir, tri.e2);
    const float det = dot(tri.e1, h);
    if (std::fabs(det) < 1e-8f) {
        return false;
    }
    const float inv_det = 1.0f / det;
    const Vec3 s = ray.origin - tri.v0;
    const float u = inv_det * dot(s, h);
    if (u < 0.0f || u > 1.0f) {
        return false;
    }
    const Vec3 q = cross(s, tri.e1);
    const float v = inv_det * dot(ray.dir, q);
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }
    const float t = inv_det * dot(tri.e2, q);
    if (t >= ray.t_min && t < ray.t_max) {
        out_t = t;
        return true;
    }
    return false;
}

void BVH::build(std::span<const Triangle> tris) {
    tris_.assign(tris.begin(), tris.end());
    nodes_.clear();

    if (tris_.empty()) {
        return;
    }

    std::vector<Vec3> centroids(tris_.size());
    for (size_t i = 0; i < tris_.size(); ++i) {
        centroids[i] = tris_[i].centroid();
    }

    nodes_.reserve(tris_.size() * 2);
    BVHNode root{};
    root.left_first = 0;
    root.tri_count  = static_cast<uint32_t>(tris_.size());
    nodes_.push_back(root);
    update_bounds(0);
    subdivide(0, 0, centroids);
}

void BVH::update_bounds(uint32_t node_idx) noexcept {
    BVHNode& node = nodes_[node_idx];
    AABB box;
    for (uint32_t i = 0; i < node.tri_count; ++i) {
        box.expand(tris_[node.left_first + i].bounds());
    }
    node.bmin = box.bmin;
    node.bmax = box.bmax;
}

void BVH::subdivide(uint32_t node_idx, uint32_t depth, std::vector<Vec3>& centroids) {
    const uint32_t first = nodes_[node_idx].left_first;
    const uint32_t count = nodes_[node_idx].tri_count;
    if (count <= kLeafMax || depth >= kMaxDepth) {
        return;
    }

    AABB centroid_box;
    for (uint32_t i = 0; i < count; ++i) {
        centroid_box.expand(centroids[first + i]);
    }

    const Vec3 extent = centroid_box.bmax - centroid_box.bmin;
    float best_cost   = kInf;
    int   best_axis   = -1;
    float best_pos    = 0.0f;

    // Binned Surface Area Heuristic (SAH) evaluation across X, Y, Z
    for (int axis = 0; axis < 3; ++axis) {
        if (extent[axis] < 1e-6f) {
            continue;
        }
        std::array<SahBin, kSahBins> bins{};
        const float scale = static_cast<float>(kSahBins) / extent[axis];
        const float bmin  = centroid_box.bmin[axis];

        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = first + i;
            const float pos = (centroids[idx][axis] - bmin) * scale;
            if (!std::isfinite(pos)) continue;
            int bin_idx = static_cast<int>(pos);
            bin_idx = std::clamp(bin_idx, 0, kSahBins - 1);
            bins[static_cast<size_t>(bin_idx)].count++;
            bins[static_cast<size_t>(bin_idx)].bounds.expand(tris_[idx].bounds());
        }

        std::array<float, kSahBins - 1> left_area{};
        std::array<uint32_t, kSahBins - 1> left_cnt{};
        std::array<float, kSahBins - 1> right_area{};
        std::array<uint32_t, kSahBins - 1> right_cnt{};

        AABB lb, rb;
        uint32_t lc = 0, rc = 0;
        for (int i = 0; i < kSahBins - 1; ++i) {
            lc += bins[static_cast<size_t>(i)].count;
            lb.expand(bins[static_cast<size_t>(i)].bounds);
            left_cnt[static_cast<size_t>(i)]  = lc;
            left_area[static_cast<size_t>(i)] = lb.surface_area();

            const int ri = kSahBins - 1 - i;
            rc += bins[static_cast<size_t>(ri)].count;
            rb.expand(bins[static_cast<size_t>(ri)].bounds);
            right_cnt[static_cast<size_t>(ri - 1)]  = rc;
            right_area[static_cast<size_t>(ri - 1)] = rb.surface_area();
        }

        const float bin_width = extent[axis] / static_cast<float>(kSahBins);
        for (int i = 0; i < kSahBins - 1; ++i) {
            const float cost = static_cast<float>(left_cnt[static_cast<size_t>(i)]) *
                                   left_area[static_cast<size_t>(i)] +
                               static_cast<float>(right_cnt[static_cast<size_t>(i)]) *
                                   right_area[static_cast<size_t>(i)];
            if (cost > 0.0f && cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_pos  = bmin + static_cast<float>(i + 1) * bin_width;
            }
        }
    }

    if (best_axis < 0) {
        return;
    }

    const AABB parent_box{nodes_[node_idx].bmin, nodes_[node_idx].bmax};
    const float parent_cost = static_cast<float>(count) * parent_box.surface_area();
    if (best_cost >= parent_cost) {
        return;
    }

    // In-place partition of triangles + centroids around best_pos
    uint32_t i = first;
    uint32_t j = first + count - 1;
    while (i <= j) {
        if (centroids[i][best_axis] < best_pos) {
            ++i;
        } else {
            std::swap(tris_[i], tris_[j]);
            std::swap(centroids[i], centroids[j]);
            if (j == 0) break;
            --j;
        }
    }

    const uint32_t left_count = i - first;
    if (left_count == 0 || left_count == count) {
        return;
    }

    const uint32_t left_idx  = static_cast<uint32_t>(nodes_.size());
    const uint32_t right_idx = left_idx + 1;
    nodes_.push_back(BVHNode{{}, first, {}, left_count});
    nodes_.push_back(BVHNode{{}, i, {}, count - left_count});

    nodes_[node_idx].left_first = left_idx;
    nodes_[node_idx].tri_count  = 0;

    update_bounds(left_idx);
    update_bounds(right_idx);
    subdivide(left_idx, depth + 1, centroids);
    subdivide(right_idx, depth + 1, centroids);
}

Hit BVH::intersect(const Ray& ray_in) const noexcept {
    Hit best{};
    if (nodes_.empty()) {
        return best;
    }

    Ray ray = ray_in;
    if (intersect_aabb(ray, nodes_[0].bmin, nodes_[0].bmax, ray.t_max) == kInf) {
        return best;
    }

    uint32_t stack[64];
    uint32_t sp = 0;
    uint32_t curr = 0;

    for (;;) {
        const BVHNode& node = nodes_[curr];
        if (node.is_leaf()) {
            for (uint32_t i = 0; i < node.tri_count; ++i) {
                const uint32_t idx = node.left_first + i;
                float t = kInf;
                if (intersect_triangle(ray, tris_[idx], t)) {
                    ray.t_max        = t;
                    best.t           = t;
                    best.tri_idx     = idx;
                    best.material_id = tris_[idx].material_id;
                }
            }
            if (sp == 0) break;
            curr = stack[--sp];
        } else {
            const uint32_t left  = node.left_first;
            const uint32_t right = left + 1;
            const float dl = intersect_aabb(ray, nodes_[left].bmin,  nodes_[left].bmax,  ray.t_max);
            const float dr = intersect_aabb(ray, nodes_[right].bmin, nodes_[right].bmax, ray.t_max);

            uint32_t near_c = left, far_c = right;
            float d_near = dl, d_far = dr;
            if (dl > dr) {
                std::swap(near_c, far_c);
                std::swap(d_near, d_far);
            }

            if (d_near == kInf) {
                if (sp == 0) break;
                curr = stack[--sp];
            } else {
                curr = near_c;
                if (d_far != kInf && sp < 64) {
                    stack[sp++] = far_c;
                }
            }
        }
    }

    if (best.valid()) {
        const Triangle& tri = tris_[best.tri_idx];
        best.point    = ray_in.origin + ray_in.dir * best.t;
        best.normal   = (dot(tri.normal, ray_in.dir) > 0.0f) ? -tri.normal : tri.normal;
        best.velocity = tri.velocity;
    }
    return best;
}

bool BVH::occluded(const Ray& ray) const noexcept {
    if (nodes_.empty()) {
        return false;
    }
    if (intersect_aabb(ray, nodes_[0].bmin, nodes_[0].bmax, ray.t_max) == kInf) {
        return false;
    }

    uint32_t stack[64];
    uint32_t sp = 0;
    uint32_t curr = 0;

    for (;;) {
        const BVHNode& node = nodes_[curr];
        if (node.is_leaf()) {
            for (uint32_t i = 0; i < node.tri_count; ++i) {
                float t = kInf;
                if (intersect_triangle(ray, tris_[node.left_first + i], t)) {
                    return true;
                }
            }
            if (sp == 0) return false;
            curr = stack[--sp];
        } else {
            const uint32_t left  = node.left_first;
            const uint32_t right = left + 1;
            const float dl = intersect_aabb(ray, nodes_[left].bmin,  nodes_[left].bmax,  ray.t_max);
            const float dr = intersect_aabb(ray, nodes_[right].bmin, nodes_[right].bmax, ray.t_max);
            if (dl != kInf) {
                curr = left;
                if (dr != kInf && sp < 64) stack[sp++] = right;
            } else if (dr != kInf) {
                curr = right;
            } else {
                if (sp == 0) return false;
                curr = stack[--sp];
            }
        }
    }
}

Hit BVH::intersect_brute_force(const Ray& ray_in) const noexcept {
    Hit best{};
    Ray ray = ray_in;
    for (uint32_t i = 0; i < static_cast<uint32_t>(tris_.size()); ++i) {
        float t = kInf;
        if (intersect_triangle(ray, tris_[i], t)) {
            ray.t_max        = t;
            best.t           = t;
            best.tri_idx     = i;
            best.material_id = tris_[i].material_id;
        }
    }
    if (best.valid()) {
        const Triangle& tri = tris_[best.tri_idx];
        best.point    = ray_in.origin + ray_in.dir * best.t;
        best.normal   = (dot(tri.normal, ray_in.dir) > 0.0f) ? -tri.normal : tri.normal;
        best.velocity = tri.velocity;
    }
    return best;
}

} // namespace echo_rf
