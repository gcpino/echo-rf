#include "echo_rf/bvh.hpp"
#include "echo_rf/fmcw.hpp"
#include "echo_rf/rf_physics.hpp"
#include "echo_rf/tracker.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace echo_rf;

namespace {

struct FrameLog {
    float t_s = 0.0f;
    float car_true_r = 0.0f, car_true_v = 0.0f;
    float uav_true_r = 0.0f, uav_true_v = 0.0f;
    bool  uav_occluded = false;
    std::vector<DetectedTarget> cfar_dets;
    std::vector<Track>          conf_tracks;
};

float radial_vel(Vec3 radar_pos, Vec3 target_pos, Vec3 target_vel) noexcept {
    const Vec3 d = target_pos - radar_pos;
    const float r = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    return (r > 1e-6f) ? ((d.x * target_vel.x + d.y * target_vel.y + d.z * target_vel.z) / r) : 0.0f;
}

float slant_range(Vec3 radar_pos, Vec3 target_pos) noexcept {
    const Vec3 d = target_pos - radar_pos;
    return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
}

void write_html_report(const std::string& path, const std::vector<FrameLog>& logs) {
    std::ofstream out(path);
    if (!out) return;

    out << R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>echo-rf — Multi-Target Kalman Tracking over CA-CFAR</title>
<style>
  :root { --bg: #0f1117; --panel: #161922; --ink: #e5e8f0; --muted: #8a919c; --border: #282d3b; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--ink); font-family: "IBM Plex Mono", ui-monospace, monospace; padding: 24px; max-width: 1080px; margin: 0 auto; }
  h1 { font-size: 16px; margin-bottom: 6px; }
  p { font-size: 12px; color: var(--muted); margin-bottom: 18px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: 1fr; gap: 18px; }
  .card { background: var(--panel); border: 1px solid var(--border); padding: 14px 16px; }
  .card h2 { font-size: 13px; margin-bottom: 10px; color: var(--ink); }
  canvas { width: 100%; height: 280px; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 11px; color: var(--muted); margin-top: 10px; }
  .swatch { display: inline-block; width: 10px; height: 10px; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
<h1>echo-rf // 77 GHz FMCW -> 2D CA-CFAR -> Constant-Velocity Kalman Tracker</h1>
<p>Closed-loop dynamic BVH ray tracing (40 frames, dt = 0.06 s): receding car + approaching UAV passing behind a concrete occluder wall (shaded band). Confirmed Kalman tracks coast smoothly through BVH occlusion and re-acquire with continuous Track IDs.</p>
<div class="grid">
  <div class="card">
    <h2>Slant Range vs Time [m]</h2>
    <canvas id="cvRange" width="980" height="280"></canvas>
  </div>
  <div class="card">
    <h2>Radial Velocity vs Time [m/s]</h2>
    <canvas id="cvVel" width="980" height="280"></canvas>
  </div>
</div>
<div class="legend">
  <span><span class="swatch" style="background:#5a6275"></span>Ground Truth (dashed)</span>
  <span><span class="swatch" style="background:#f59e0b"></span>Raw 2D CA-CFAR detections</span>
  <span><span class="swatch" style="background:#7aa2f7"></span>Confirmed Kalman Track (Car)</span>
  <span><span class="swatch" style="background:#34d399"></span>Confirmed Kalman Track (UAV)</span>
  <span><span class="swatch" style="background:rgba(248,113,113,0.22)"></span>BVH Occlusion Window</span>
</div>
<script>
const frames = [
)HTML";
    for (size_t i = 0; i < logs.size(); ++i) {
        const auto& fl = logs[i];
        out << "{t:" << fl.t_s
            << ",cr:" << fl.car_true_r << ",cv:" << fl.car_true_v
            << ",ur:" << fl.uav_true_r << ",uv:" << fl.uav_true_v
            << ",occ:" << (fl.uav_occluded ? 1 : 0) << ",dets:[";
        for (size_t j = 0; j < fl.cfar_dets.size(); ++j) {
            if (j) out << ",";
            out << "[" << fl.cfar_dets[j].range_m << "," << fl.cfar_dets[j].velocity_mps << "]";
        }
        out << "],tr:[";
        for (size_t j = 0; j < fl.conf_tracks.size(); ++j) {
            if (j) out << ",";
            out << "[" << fl.conf_tracks[j].id << "," << fl.conf_tracks[j].range_m
                << "," << fl.conf_tracks[j].vel_mps << "," << fl.conf_tracks[j].missed_frames << "]";
        }
        out << "]}" << (i + 1 < logs.size() ? ",\n" : "\n");
    }
    out << R"HTML(];
function drawChart(id, yMin, yMax, yLabel, getCar, getUav, getDet, getTr) {
  const cv = document.getElementById(id), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = {l: 54, r: 18, t: 14, b: 28};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const tMax = frames[frames.length - 1].t;
  const sx = t => pad.l + (t / tMax) * pw;
  const sy = y => pad.t + (1 - (y - yMin) / (yMax - yMin)) * ph;

  ctx.fillStyle = '#0f1117'; ctx.fillRect(0, 0, W, H);

  // Occlusion band
  ctx.fillStyle = 'rgba(248, 113, 113, 0.14)';
  for (let i = 0; i < frames.length; ++i) {
    if (!frames[i].occ) continue;
    const x0 = sx(frames[i].t), x1 = i + 1 < frames.length ? sx(frames[i + 1].t) : x0 + pw / frames.length;
    ctx.fillRect(x0, pad.t, x1 - x0, ph);
  }

  // Grid lines
  ctx.strokeStyle = '#222634'; ctx.lineWidth = 1; ctx.font = '11px monospace'; ctx.fillStyle = '#8a919c';
  for (let k = 0; k <= 4; ++k) {
    const yv = yMin + (yMax - yMin) * k / 4, py = sy(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
    ctx.fillText(yv.toFixed(0), 8, py + 4);
  }
  for (let k = 0; k <= 4; ++k) {
    const tv = tMax * k / 4, px = sx(tv);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
    ctx.fillText(tv.toFixed(1) + 's', px - 12, H - 8);
  }

  // Ground truth dashed
  function drawTruth(fn) {
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = '#6b7280'; ctx.lineWidth = 1.5;
    ctx.beginPath();
    frames.forEach((f, i) => { const x = sx(f.t), y = sy(fn(f)); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke(); ctx.restore();
  }
  drawTruth(getCar); drawTruth(getUav);

  // Raw CA-CFAR detections
  ctx.fillStyle = 'rgba(245, 158, 11, 0.78)';
  frames.forEach(f => f.dets.forEach(d => {
    const y = getDet(d); if (y < yMin || y > yMax) return;
    ctx.beginPath(); ctx.arc(sx(f.t), sy(y), 3, 0, Math.PI * 2); ctx.fill();
  }));

  // Confirmed tracks grouped by ID
  const byId = new Map();
  frames.forEach(f => f.tr.forEach(tr => {
    if (!byId.has(tr[0])) byId.set(tr[0], []);
    byId.get(tr[0]).push({t: f.t, y: getTr(tr), coast: tr[3] > 0, v: tr[2]});
  }));
  byId.forEach(pts => {
    const isCar = pts[0].v > 0;
    ctx.strokeStyle = isCar ? '#7aa2f7' : '#34d399';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, i) => { const x = sx(p.t), y = sy(p.y); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
    pts.forEach(p => {
      if (p.coast) {
        ctx.fillStyle = '#f87171';
        ctx.beginPath(); ctx.arc(sx(p.t), sy(p.y), 3.2, 0, Math.PI * 2); ctx.fill();
      }
    });
  });
}
drawChart('cvRange', 10, 42, 'm', f => f.cr, f => f.ur, d => d[0], tr => tr[1]);
drawChart('cvVel', -14, 14, 'm/s', f => f.cv, f => f.uv, d => d[1], tr => tr[2]);
</script>
</body>
</html>
)HTML";
}

} // namespace

int main(int argc, char** argv) {
    const std::string out_html = (argc > 1) ? argv[1] : "tracking_demo.html";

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
    tcfg.rays_az     = 128;
    tcfg.rays_el     = 64;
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
    trcfg.max_coast_frames = 14;
    trcfg.min_abs_vel_mps  = 1.5f;

    RangeDopplerTracker tracker(trcfg);

    const int num_frames = 40;
    const float dt = 0.06f;
    std::vector<FrameLog> logs;
    logs.reserve(static_cast<size_t>(num_frames));

    double car_sq_err = 0.0, uav_sq_err = 0.0;
    int car_n = 0, uav_n = 0, uav_coasted = 0;

    for (int f = 0; f < num_frames; ++f) {
        const float t = static_cast<float>(f) * dt;
        Scene scene;
        const uint32_t metal    = scene.add_material(Material::metal(0.35f, 2.0f));
        const uint32_t concrete = scene.add_material(Material::concrete(5.3f, 0.35f));

        // Ground plane + concrete roadside wall occluder
        scene.add_quad({0.0f, -20.0f, -1.0f}, {55.0f, -20.0f, -1.0f},
                       {55.0f, 20.0f, -1.0f}, {0.0f, 20.0f, -1.0f}, concrete);
        scene.add_box({18.0f, 0.4f, 1.2f}, {1.6f, 2.0f, 4.0f}, concrete, {0.0f, 0.0f, 0.0f});

        const Vec3 car_pos{14.0f + 9.0f * t, -4.5f, 0.2f};
        const Vec3 car_vel{ 9.0f,  0.0f, 0.0f};
        const Vec3 uav_pos{35.0f - 6.0f * t,  5.4f - 4.0f * t, 1.4f};
        const Vec3 uav_vel{-6.0f, -4.0f, 0.0f};

        scene.add_box(car_pos, {3.8f, 1.8f, 1.4f}, metal, car_vel);
        scene.add_sphere(uav_pos, 0.75f, 10, 14, metal, uav_vel);

        BVH bvh;
        bvh.build(scene.triangles);

        const auto rets = trace_radar_echoes(bvh, scene, tcfg);
        const auto iq   = synthesize_fmcw_iq(rets, fcfg, static_cast<uint64_t>(42 + f));
        const auto rd   = process_range_doppler(iq, fcfg);
        const auto dets = detect_rd_cfar(rd, cfar);
        tracker.step(dt, dets);

        FrameLog fl{};
        fl.t_s        = t;
        const Vec3 car_face{car_pos.x - 1.9f, car_pos.y, car_pos.z};
        fl.car_true_r = slant_range(tcfg.radar_pos, car_face);
        fl.car_true_v = radial_vel(tcfg.radar_pos, car_face, car_vel);
        fl.uav_true_r = slant_range(tcfg.radar_pos, uav_pos);
        fl.uav_true_v = radial_vel(tcfg.radar_pos, uav_pos, uav_vel);
        fl.cfar_dets  = dets;
        fl.conf_tracks = tracker.confirmed_tracks();

        for (const auto& tr : fl.conf_tracks) {
            if (tr.vel_mps > 3.0f) {
                const double e = static_cast<double>(tr.range_m - fl.car_true_r);
                car_sq_err += e * e;
                ++car_n;
            } else if (tr.vel_mps < -3.0f) {
                const double e = static_cast<double>(tr.range_m - fl.uav_true_r);
                uav_sq_err += e * e;
                ++uav_n;
                if (tr.missed_frames > 0) {
                    fl.uav_occluded = true;
                    ++uav_coasted;
                }
            }
        }
        logs.push_back(std::move(fl));
    }

    write_html_report(out_html, logs);
    std::printf("[Tracking 77 GHz] %d frames (dt=%.2f s) | Car RMSE=%.2f m (%d frames) | UAV RMSE=%.2f m (%d frames, %d coasted behind BVH wall)\n",
                num_frames, static_cast<double>(dt),
                car_n > 0 ? std::sqrt(car_sq_err / car_n) : 0.0, car_n,
                uav_n > 0 ? std::sqrt(uav_sq_err / uav_n) : 0.0, uav_n, uav_coasted);
    std::printf("[OUT] Wrote %s\n", out_html.c_str());
    return 0;
}
