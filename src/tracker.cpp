#include "echo_rf/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace echo_rf {

namespace {

struct AssocPair {
    size_t track_idx;
    size_t meas_idx;
    float  d2;
};

// Compute squared Mahalanobis distance y^T S^{-1} y for 2x2 symmetric S = P + R.
float mahalanobis_d2(const Track& tr,
                     float meas_r,
                     float meas_v,
                     float r_var,
                     float v_var) noexcept {
    const float yr  = meas_r - tr.range_m;
    const float yv  = meas_v - tr.vel_mps;
    const float s00 = tr.p00 + r_var;
    const float s01 = tr.p01;
    const float s11 = tr.p11 + v_var;
    const float det = s00 * s11 - s01 * s01;
    if (det <= 1e-18f || !std::isfinite(det)) {
        return std::numeric_limits<float>::infinity();
    }
    const float inv_det = 1.0f / det;
    const float d2 = inv_det * (s11 * yr * yr - 2.0f * s01 * yr * yv + s00 * yv * yv);
    return (std::isfinite(d2) && d2 >= 0.0f) ? d2 : std::numeric_limits<float>::infinity();
}

void kalman_update(Track& tr,
                   float meas_r,
                   float meas_v,
                   float r_var,
                   float v_var) noexcept {
    const float yr  = meas_r - tr.range_m;
    const float yv  = meas_v - tr.vel_mps;
    const float s00 = tr.p00 + r_var;
    const float s01 = tr.p01;
    const float s11 = tr.p11 + v_var;
    const float det = s00 * s11 - s01 * s01;
    if (det <= 1e-18f || !std::isfinite(det)) return;

    const float inv_det = 1.0f / det;
    const float si00 =  s11 * inv_det;
    const float si01 = -s01 * inv_det;
    const float si11 =  s00 * inv_det;

    // Kalman gain K = P * S^{-1} (2x2)
    const float k00 = tr.p00 * si00 + tr.p01 * si01;
    const float k01 = tr.p00 * si01 + tr.p01 * si11;
    const float k10 = tr.p01 * si00 + tr.p11 * si01;
    const float k11 = tr.p01 * si01 + tr.p11 * si11;

    tr.range_m += k00 * yr + k01 * yv;
    tr.vel_mps += k10 * yr + k11 * yv;

    // Joseph-form covariance update: P' = (I - K) P (I - K)^T + K R K^T
    const float a00 = 1.0f - k00;
    const float a01 = -k01;
    const float a10 = -k10;
    const float a11 = 1.0f - k11;

    // M = (I - K) * P
    const float m00 = a00 * tr.p00 + a01 * tr.p01;
    const float m01 = a00 * tr.p01 + a01 * tr.p11;
    const float m10 = a10 * tr.p00 + a11 * tr.p01;
    const float m11 = a10 * tr.p01 + a11 * tr.p11;

    // P' = M * (I - K)^T + K * diag(r_var, v_var) * K^T
    const float np00 = m00 * a00 + m01 * a01 + k00 * k00 * r_var + k01 * k01 * v_var;
    const float np01 = m00 * a10 + m01 * a11 + k00 * k10 * r_var + k01 * k11 * v_var;
    const float np11 = m10 * a10 + m11 * a11 + k10 * k10 * r_var + k11 * k11 * v_var;

    tr.p00 = std::max(np00, 1e-9f);
    tr.p01 = np01;
    tr.p11 = std::max(np11, 1e-9f);
}

} // namespace

void RangeDopplerTracker::step(float dt_s, std::span<const DetectedTarget> detections) {
    if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return;

    const float dt2 = dt_s * dt_s;
    const float dt3 = dt2 * dt_s;
    const float dt4 = dt2 * dt2;
    const float qa  = cfg_.sigma_accel_mps2 * cfg_.sigma_accel_mps2;
    const float q00 = 0.25f * dt4 * qa;
    const float q01 = 0.50f * dt3 * qa;
    const float q11 = dt2 * qa;

    const float r_var = std::max(cfg_.sigma_range_m * cfg_.sigma_range_m, 1e-6f);
    const float v_var = std::max(cfg_.sigma_vel_mps * cfg_.sigma_vel_mps, 1e-6f);

    // 1. Constant-velocity Kalman prediction for all active tracks
    for (auto& tr : tracks_) {
        tr.range_m += tr.vel_mps * dt_s;
        const float p00 = tr.p00;
        const float p01 = tr.p01;
        const float p11 = tr.p11;
        tr.p00 = p00 + 2.0f * dt_s * p01 + dt2 * p11 + q00;
        tr.p01 = p01 + dt_s * p11 + q01;
        tr.p11 = p11 + q11;
        ++tr.age_frames;
    }

    // 2. Filter out stationary clutter / non-finite detections
    std::vector<const DetectedTarget*> meas;
    meas.reserve(detections.size());
    for (const auto& det : detections) {
        if (!std::isfinite(det.range_m) || !std::isfinite(det.velocity_mps)) continue;
        if (std::abs(det.velocity_mps) < cfg_.min_abs_vel_mps) continue;
        meas.push_back(&det);
    }

    // 3. Mahalanobis gating + Global Nearest Neighbor (GNN) association
    std::vector<AssocPair> candidates;
    candidates.reserve(tracks_.size() * meas.size());
    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
        for (size_t mi = 0; mi < meas.size(); ++mi) {
            const float d2 = mahalanobis_d2(
                tracks_[ti], meas[mi]->range_m, meas[mi]->velocity_mps, r_var, v_var);
            if (d2 <= cfg_.gate_mahalanobis) {
                candidates.push_back(AssocPair{ti, mi, d2});
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const AssocPair& a, const AssocPair& b) {
        return a.d2 < b.d2;
    });

    std::vector<uint8_t> track_matched(tracks_.size(), 0);
    std::vector<uint8_t> meas_matched(meas.size(), 0);

    for (const auto& cand : candidates) {
        if (track_matched[cand.track_idx] || meas_matched[cand.meas_idx]) continue;
        track_matched[cand.track_idx] = 1;
        meas_matched[cand.meas_idx]   = 1;

        Track& tr = tracks_[cand.track_idx];
        const DetectedTarget& det = *meas[cand.meas_idx];
        kalman_update(tr, det.range_m, det.velocity_mps, r_var, v_var);
        tr.last_power_db = det.power_db;
        tr.missed_frames = 0;
        ++tr.hits;
        if (tr.status == TrackStatus::Tentative && tr.hits >= cfg_.confirm_hits) {
            tr.status = TrackStatus::Confirmed;
        }
    }

    // 4. Coast unmatched tracks and prune expired ones
    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
        if (!track_matched[ti]) {
            ++tracks_[ti].missed_frames;
        }
    }
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [this](const Track& tr) {
            const uint32_t limit = (tr.status == TrackStatus::Confirmed)
                ? cfg_.max_coast_frames
                : std::min<uint32_t>(2u, cfg_.max_coast_frames);
            return tr.missed_frames > limit || tr.range_m < 0.0f;
        }),
        tracks_.end());

    // 5. Spawn new tentative tracks for unmatched moving detections
    for (size_t mi = 0; mi < meas.size(); ++mi) {
        if (meas_matched[mi]) continue;
        Track tr{};
        tr.id            = next_id_++;
        tr.status        = (cfg_.confirm_hits <= 1u) ? TrackStatus::Confirmed : TrackStatus::Tentative;
        tr.range_m       = meas[mi]->range_m;
        tr.vel_mps       = meas[mi]->velocity_mps;
        tr.p00           = r_var;
        tr.p01           = 0.0f;
        tr.p11           = v_var;
        tr.age_frames    = 1;
        tr.hits          = 1;
        tr.missed_frames = 0;
        tr.last_power_db = meas[mi]->power_db;
        tracks_.push_back(tr);
    }
}

std::vector<Track> RangeDopplerTracker::confirmed_tracks() const {
    std::vector<Track> out;
    for (const auto& tr : tracks_) {
        if (tr.status == TrackStatus::Confirmed) {
            out.push_back(tr);
        }
    }
    std::sort(out.begin(), out.end(), [](const Track& a, const Track& b) {
        return a.id < b.id;
    });
    return out;
}

} // namespace echo_rf
