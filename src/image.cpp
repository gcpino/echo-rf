#include "echo_rf/image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <vector>

namespace echo_rf {

namespace {

struct RGB {
    uint8_t r, g, b;
};

// 6-stop perceptual Inferno colormap
RGB inferno_lut(float t) noexcept {
    static constexpr std::array<std::array<float, 3>, 6> stops{{
        {0.001f, 0.000f, 0.014f},
        {0.258f, 0.039f, 0.406f},
        {0.578f, 0.148f, 0.404f},
        {0.865f, 0.317f, 0.226f},
        {0.988f, 0.645f, 0.040f},
        {0.988f, 0.998f, 0.645f}
    }};

    t = std::clamp(t, 0.0f, 1.0f);
    const float scaled = t * static_cast<float>(stops.size() - 1);
    const size_t i0 = std::min(static_cast<size_t>(scaled), stops.size() - 2);
    const float frac = scaled - static_cast<float>(i0);

    auto lerp = [&](size_t c) -> uint8_t {
        const float v = stops[i0][c] * (1.0f - frac) + stops[i0 + 1][c] * frac;
        return static_cast<uint8_t>(std::clamp(v * 255.0f, 0.0f, 255.0f));
    };
    return {lerp(0), lerp(1), lerp(2)};
}

} // namespace

bool write_heatmap_ppm(const std::string& path,
                       std::span<const float> data_db,
                       uint32_t width,
                       uint32_t height,
                       float dynamic_range_db) {
    const size_t total = static_cast<size_t>(width) * height;
    if (width == 0 || height == 0 || data_db.size() < total) {
        return false;
    }

    const float peak = *std::max_element(data_db.begin(), data_db.begin() + static_cast<std::ptrdiff_t>(total));
    const float vmin = peak - std::max(1.0f, dynamic_range_db);
    const float inv_span = 1.0f / std::max(1.0f, peak - vmin);

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    out << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> row(static_cast<size_t>(width) * 3);

    // Flip vertically so row 0 is at the bottom of the image
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t src_y = height - 1 - y;
        for (uint32_t x = 0; x < width; ++x) {
            const float val = data_db[static_cast<size_t>(src_y) * width + x];
            const RGB c = inferno_lut((val - vmin) * inv_span);
            row[x * 3 + 0] = c.r;
            row[x * 3 + 1] = c.g;
            row[x * 3 + 2] = c.b;
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return out.good();
}

size_t write_sar_volume_ply(const std::string& path,
                            const SarVolume& vol,
                            float threshold_below_peak_db) {
    const size_t expected = static_cast<size_t>(vol.nx) * vol.ny * vol.nz;
    if (vol.nx == 0 || vol.ny == 0 || vol.nz == 0 || vol.power_db.size() < expected) return 0;

    const float peak = *std::max_element(vol.power_db.begin(), vol.power_db.end());
    const float vmin = peak - std::max(1.0f, threshold_below_peak_db);
    const float inv_span = 1.0f / std::max(1.0f, peak - vmin);

    struct PlyPoint {
        Vec3  p;
        RGB   c;
        float db;
    };
    std::vector<PlyPoint> pts;
    pts.reserve(4096);

    for (uint32_t iz = 0; iz < vol.nz; ++iz) {
        for (uint32_t iy = 0; iy < vol.ny; ++iy) {
            for (uint32_t ix = 0; ix < vol.nx; ++ix) {
                const float db = vol.at(ix, iy, iz);
                if (db >= vmin) {
                    pts.push_back({vol.voxel_pos(ix, iy, iz), inferno_lut((db - vmin) * inv_span), db});
                }
            }
        }
    }

    std::ofstream out(path);
    if (!out) return 0;

    out << "ply\n"
        << "format ascii 1.0\n"
        << "comment echo-rf 3D Volumetric SAR Backprojection point cloud\n"
        << "element vertex " << pts.size() << "\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "property uchar red\n"
        << "property uchar green\n"
        << "property uchar blue\n"
        << "property float intensity_db\n"
        << "end_header\n";

    for (const auto& pt : pts) {
        out << pt.p.x << ' ' << pt.p.y << ' ' << pt.p.z << ' '
            << static_cast<int>(pt.c.r) << ' '
            << static_cast<int>(pt.c.g) << ' '
            << static_cast<int>(pt.c.b) << ' '
            << pt.db << '\n';
    }
    return out.good() ? pts.size() : 0;
}

bool write_pauli_ppm(const std::string& path, const PolSarImage& img, float dynamic_range_db) {
    const size_t total = static_cast<size_t>(img.nx) * img.ny;
    if (img.nx == 0 || img.ny == 0 ||
        img.pauli_red_db.size() < total ||
        img.pauli_green_db.size() < total ||
        img.pauli_blue_db.size() < total) {
        return false;
    }

    auto chan_peak = [&](const std::vector<float>& ch) {
        return *std::max_element(ch.begin(), ch.begin() + static_cast<std::ptrdiff_t>(total));
    };
    const float global_peak = std::max({
        chan_peak(img.pauli_red_db),
        chan_peak(img.pauli_green_db),
        chan_peak(img.pauli_blue_db)
    });
    const float vmin = global_peak - std::max(1.0f, dynamic_range_db);
    const float inv  = 1.0f / std::max(1.0f, global_peak - vmin);

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << img.nx << " " << img.ny << "\n255\n";

    std::vector<uint8_t> row(static_cast<size_t>(img.nx) * 3);
    auto to_u8 = [&](float v) noexcept {
        const float t = std::clamp((v - vmin) * inv, 0.0f, 1.0f);
        // Gentle gamma 0.85 for perceptual Pauli RGB contrast
        return static_cast<uint8_t>(std::clamp(std::pow(t, 0.85f) * 255.0f, 0.0f, 255.0f));
    };

    for (uint32_t y = 0; y < img.ny; ++y) {
        const uint32_t src_y = img.ny - 1 - y;
        for (uint32_t x = 0; x < img.nx; ++x) {
            const size_t idx = static_cast<size_t>(src_y) * img.nx + x;
            row[x * 3 + 0] = to_u8(img.pauli_red_db[idx]);
            row[x * 3 + 1] = to_u8(img.pauli_green_db[idx]);
            row[x * 3 + 2] = to_u8(img.pauli_blue_db[idx]);
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return out.good();
}

} // namespace echo_rf
