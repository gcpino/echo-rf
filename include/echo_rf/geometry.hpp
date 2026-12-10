#pragma once

#include "echo_rf/math.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace echo_rf {

struct Material {
    float permittivity_r = 1.0f;   // Relative permittivity (dielectrics: concrete ~5, glass ~6)
    float conductivity   = 0.0f;   // S/m (metal ~ 1e7 -> PEC reflection |Gamma| ~ 1)
    float roughness      = 0.05f;  // Diffuse/backscatter factor in [0, 1]
    float rcs_gain       = 1.0f;   // Effective radar backscatter weight

    static constexpr Material metal(float roughness_ = 0.02f, float rcs_gain_ = 1.0f) noexcept {
        return {1.0f, 1.0e7f, roughness_, rcs_gain_};
    }
    static constexpr Material concrete(float eps_r = 5.3f, float roughness_ = 0.35f) noexcept {
        return {eps_r, 0.05f, roughness_, 0.35f};
    }
};

struct Triangle {
    Vec3     v0;
    Vec3     e1;           // v1 - v0
    Vec3     e2;           // v2 - v0
    Vec3     normal;       // Unit geometric normal
    Vec3     velocity;     // Linear velocity [m/s] for Doppler synthesis
    uint32_t material_id = 0;

    static Triangle make(const Vec3& a, const Vec3& b, const Vec3& c,
                         uint32_t mat_id = 0, const Vec3& vel = {}) noexcept {
        const Vec3 edge1 = b - a;
        const Vec3 edge2 = c - a;
        return Triangle{a, edge1, edge2, normalize(cross(edge1, edge2)), vel, mat_id};
    }

    AABB bounds() const noexcept {
        AABB box;
        box.expand(v0);
        box.expand(v0 + e1);
        box.expand(v0 + e2);
        return box;
    }

    Vec3 centroid() const noexcept {
        return v0 + (e1 + e2) * (1.0f / 3.0f);
    }
};

class Scene {
public:
    std::vector<Triangle> triangles;
    std::vector<Material> materials;

    uint32_t add_material(const Material& m) {
        materials.push_back(m);
        return static_cast<uint32_t>(materials.size() - 1);
    }

    void add_triangle(const Vec3& a, const Vec3& b, const Vec3& c,
                      uint32_t mat_id, const Vec3& vel = {}) {
        triangles.push_back(Triangle::make(a, b, c, mat_id, vel));
    }

    // Axis-aligned quad (two triangles) in XY, XZ, or arbitrary plane
    void add_quad(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
                  uint32_t mat_id, const Vec3& vel = {}) {
        add_triangle(p0, p1, p2, mat_id, vel);
        add_triangle(p0, p2, p3, mat_id, vel);
    }

    // Axis-aligned box centered at `center` with full dimensions `size`
    void add_box(const Vec3& center, const Vec3& size, uint32_t mat_id, const Vec3& vel = {}) {
        const Vec3 h = size * 0.5f;
        const Vec3 c000{center.x - h.x, center.y - h.y, center.z - h.z};
        const Vec3 c001{center.x - h.x, center.y - h.y, center.z + h.z};
        const Vec3 c010{center.x - h.x, center.y + h.y, center.z - h.z};
        const Vec3 c011{center.x - h.x, center.y + h.y, center.z + h.z};
        const Vec3 c100{center.x + h.x, center.y - h.y, center.z - h.z};
        const Vec3 c101{center.x + h.x, center.y - h.y, center.z + h.z};
        const Vec3 c110{center.x + h.x, center.y + h.y, center.z - h.z};
        const Vec3 c111{center.x + h.x, center.y + h.y, center.z + h.z};

        add_quad(c000, c001, c011, c010, mat_id, vel); // -X (outward normal -X)
        add_quad(c100, c110, c111, c101, mat_id, vel); // +X (outward normal +X)
        add_quad(c000, c100, c101, c001, mat_id, vel); // -Y (outward normal -Y)
        add_quad(c010, c011, c111, c110, mat_id, vel); // +Y (outward normal +Y)
        add_quad(c000, c010, c110, c100, mat_id, vel); // -Z (outward normal -Z)
        add_quad(c001, c101, c111, c011, mat_id, vel); // +Z (outward normal +Z)
    }

    // Trihedral corner reflector (strong radar retro-reflector) at `apex` opening toward (-X, -Y, +Z)
    void add_corner_reflector(const Vec3& apex, float side, uint32_t mat_id, const Vec3& vel = {}) {
        const Vec3 px{apex.x - side, apex.y,        apex.z};
        const Vec3 py{apex.x,        apex.y - side, apex.z};
        const Vec3 pz{apex.x,        apex.y,        apex.z + side};
        add_triangle(apex, px, py, mat_id, vel);
        add_triangle(apex, py, pz, mat_id, vel);
        add_triangle(apex, pz, px, mat_id, vel);
    }

    // UV sphere mesh (useful for isotropic RCS targets & BVH triangle stress tests)
    void add_sphere(const Vec3& center, float radius, int stacks, int slices,
                    uint32_t mat_id, const Vec3& vel = {}) {
        auto pt = [&](int i, int j) -> Vec3 {
            const float phi   = kPi * static_cast<float>(i) / static_cast<float>(stacks);
            const float theta = kTwoPi * static_cast<float>(j) / static_cast<float>(slices);
            return center + Vec3{
                radius * std::sin(phi) * std::cos(theta),
                radius * std::sin(phi) * std::sin(theta),
                radius * std::cos(phi)
            };
        };
        for (int i = 0; i < stacks; ++i) {
            for (int j = 0; j < slices; ++j) {
                const Vec3 p00 = pt(i, j);
                const Vec3 p01 = pt(i, j + 1);
                const Vec3 p10 = pt(i + 1, j);
                const Vec3 p11 = pt(i + 1, j + 1);
                if (i > 0)          add_triangle(p00, p10, p11, mat_id, vel);
                if (i < stacks - 1) add_triangle(p00, p11, p01, mat_id, vel);
            }
        }
    }

    // Load a Wavefront .obj mesh (supports v, f with v/vt/vn, negative indices, and n-gon fan triangulation).
    // Returns the number of triangles appended (0 on open/parse failure).
    size_t load_obj(const std::string& path,
                    uint32_t mat_id,
                    const Vec3& offset = {},
                    float scale = 1.0f,
                    const Vec3& vel = {});
};

} // namespace echo_rf
