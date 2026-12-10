#pragma once

#include "echo_rf/sar.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace echo_rf {

// Write a 2D scalar field (row-major [height * width], in dB) to a binary P6 PPM heatmap
// using a perceptual Inferno colormap clamped to [peak_db - dynamic_range_db, peak_db].
bool write_heatmap_ppm(const std::string& path,
                       std::span<const float> data_db,
                       uint32_t width,
                       uint32_t height,
                       float dynamic_range_db = 45.0f);

// Export a 3D SAR voxel volume above `threshold_below_peak_db` as an ASCII PLY point cloud
// with Inferno RGB colors (viewable directly in Blender, MeshLab, CloudCompare).
// Returns the number of exported 3D points (0 on error).
size_t write_sar_volume_ply(const std::string& path,
                            const SarVolume& vol,
                            float threshold_below_peak_db = 16.0f);

// Write a Polarimetric SAR Pauli RGB decomposition (Red=dihedral, Green=volume, Blue=surface) to binary P6 PPM.
bool write_pauli_ppm(const std::string& path,
                     const PolSarImage& img,
                     float dynamic_range_db = 38.0f);

} // namespace echo_rf
