#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

namespace echo_rf {

inline constexpr float kC0     = 299792458.0f;         // Speed of light [m/s]
inline constexpr float kPi     = 3.141592653589793238f;
inline constexpr float kTwoPi  = 6.283185307179586477f;
inline constexpr float kInf    = std::numeric_limits<float>::infinity();
inline constexpr float kEps    = 1e-6f;

using Complex = std::complex<float>;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    constexpr float operator[](int i) const noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }
    constexpr float& operator[](int i) noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }

constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float length_sq(const Vec3& v) noexcept { return dot(v, v); }
inline float length(const Vec3& v) noexcept { return std::sqrt(length_sq(v)); }

inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return len > 0.0f ? (v / len) : Vec3{};
}

constexpr Vec3 reflect(const Vec3& d, const Vec3& n) noexcept {
    return d - (2.0f * dot(d, n)) * n;
}

constexpr Vec3 min_vec(const Vec3& a, const Vec3& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

constexpr Vec3 max_vec(const Vec3& a, const Vec3& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct AABB {
    Vec3 bmin{ kInf,  kInf,  kInf};
    Vec3 bmax{-kInf, -kInf, -kInf};

    constexpr void expand(const Vec3& p) noexcept {
        bmin = min_vec(bmin, p);
        bmax = max_vec(bmax, p);
    }

    constexpr void expand(const AABB& o) noexcept {
        bmin = min_vec(bmin, o.bmin);
        bmax = max_vec(bmax, o.bmax);
    }

    constexpr Vec3 centroid() const noexcept { return (bmin + bmax) * 0.5f; }

    constexpr float surface_area() const noexcept {
        const Vec3 e = bmax - bmin;
        if (e.x < 0.0f || e.y < 0.0f || e.z < 0.0f) return 0.0f;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

struct Ray {
    Vec3  origin;
    Vec3  dir;
    Vec3  inv_dir;
    float t_min = 1e-4f;
    float t_max = kInf;

    static Ray make(const Vec3& o, const Vec3& d, float tmin = 1e-4f, float tmax = kInf) noexcept {
        const Vec3 nd = normalize(d);
        auto safe_inv = [](float v) noexcept {
            return (std::fabs(v) > 1e-12f) ? (1.0f / v) : std::copysign(1e12f, v);
        };
        return Ray{o, nd, {safe_inv(nd.x), safe_inv(nd.y), safe_inv(nd.z)}, tmin, tmax};
    }
};

struct Hit {
    float    t           = kInf;
    Vec3     point{};
    Vec3     normal{};
    Vec3     velocity{};
    uint32_t tri_idx     = UINT32_MAX;
    uint32_t material_id = 0;

    constexpr bool valid() const noexcept { return tri_idx != UINT32_MAX; }
};

} // namespace echo_rf
