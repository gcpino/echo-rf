#pragma once

#include "echo_rf/fmcw.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace echo_rf {

struct TrackerConfig {
    float    sigma_accel_mps2 = 2.0f;   // Process acceleration std dev [m/s^2]
    float    sigma_range_m    = 0.40f;  // Measurement range std dev [m]
    float    sigma_vel_mps    = 0.76f;  // Measurement radial velocity std dev [m/s]
    float    gate_mahalanobis = 13.82f; // 2-DOF chi-squared gate (~99.9%)
    float    min_abs_vel_mps  = 1.2f;   // Ignore near-zero-Doppler static clutter [m/s]
    uint32_t confirm_hits     = 3;      // Detections required to confirm a tentative track
    uint32_t max_coast_frames = 8;      // Consecutive missed frames before deleting track
};

enum class TrackStatus : uint8_t {
    Tentative = 0,
    Confirmed = 1,
};

struct Track {
    uint32_t    id            = 0;
    TrackStatus status        = TrackStatus::Tentative;
    float       range_m       = 0.0f;  // Filtered slant range [m]
    float       vel_mps       = 0.0f;  // Filtered radial velocity [m/s]
    float       p00           = 1.0f;  // Range variance [m^2]
    float       p01           = 0.0f;  // Range-velocity covariance [m^2/s]
    float       p11           = 1.0f;  // Velocity variance [m^2/s^2]
    uint32_t    age_frames    = 0;     // Total frames since creation
    uint32_t    hits          = 0;     // Total associated detections
    uint32_t    missed_frames = 0;     // Consecutive coasted frames
    float       last_power_db = -120.0f;
};

// Constant-velocity 2D (range, radial-velocity) Kalman tracker with Mahalanobis gating,
// Global Nearest Neighbor (GNN) association, and M-of-N coasting through BVH occlusions.
class RangeDopplerTracker {
public:
    explicit RangeDopplerTracker(const TrackerConfig& cfg = {}) noexcept : cfg_(cfg) {}

    // Advance all tracks by `dt_s` seconds and associate/update with CFAR detections.
    void step(float dt_s, std::span<const DetectedTarget> detections);

    // Return all currently active tracks (Tentative + Confirmed).
    const std::vector<Track>& tracks() const noexcept { return tracks_; }

    // Return only Confirmed tracks (sorted by Track::id).
    std::vector<Track> confirmed_tracks() const;

    void reset() noexcept {
        tracks_.clear();
        next_id_ = 1;
    }

private:
    TrackerConfig      cfg_{};
    std::vector<Track> tracks_;
    uint32_t           next_id_ = 1;
};

} // namespace echo_rf
