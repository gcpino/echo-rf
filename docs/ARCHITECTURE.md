# Systems Architecture, SAH BVH & C++20 Developer Guide

**Implementation & API Manual for `echo-rf`**

---

## Contents

1. [Architectural Overview & Design Invariants](#1-architectural-overview--design-invariants)
2. [32-Byte Cache-Aligned Flat SAH BVH](#2-32-byte-cache-aligned-flat-sah-bvh)
   - [2.1 Cache-Line Memory Layout](#21-cache-line-memory-layout)
   - [2.2 8-Bin Surface Area Heuristic (SAH) Construction](#22-8-bin-surface-area-heuristic-sah-construction)
   - [2.3 Zero-Allocation Iterative Traversal & Safe Slab Math](#23-zero-allocation-iterative-traversal--safe-slab-math)
   - [2.4 Throughput Scaling Benchmarks](#24-throughput-scaling-benchmarks)
3. [Concurrency, Memory Footprint & Algorithmic Complexity](#3-concurrency-memory-footprint--algorithmic-complexity)
4. [Complete C++20 Public API Reference](#4-complete-c20-public-api-reference)
   - [4.1 Geometry & Scene Construction (`geometry.hpp`)](#41-geometry--scene-construction-geometryhpp)
   - [4.2 RF Ray Tracer (`rf_physics.hpp`)](#42-rf-ray-tracer-rf_physicshpp)
   - [4.3 FMCW Range-Doppler Pipeline (`fmcw.hpp`, `dsp.hpp`)](#43-fmcw-range-doppler-pipeline-fmcwhpp-dsphpp)
   - [4.4 2D & 3D SAR Backprojection (`sar.hpp`)](#44-2d--3d-sar-backprojection-sarhpp)
   - [4.5 Visualization Exporters (`image.hpp`)](#45-visualization-exporters-imagehpp)
5. [Practical Recipes & External Mesh Workflows](#5-practical-recipes--external-mesh-workflows)
6. [Build System, Verification Gates & Sanitizers](#6-build-system-verification-gates--sanitizers)

---

## 1. Architectural Overview & Design Invariants

![64-Byte Cache Line Packing and End-to-End Pipeline](fig_architecture_bvh.png)

`echo-rf` is structured as a single static C++20 library (`libecho_rf.a`) built around four engineering invariants:

1. **Zero required external dependencies**: Ships a self-contained iterative Cooley–Tukey radix-2 FFT (`src/dsp.cpp`), binary `P6` Inferno heatmap & Pauli RGB writer, and ASCII Stanford `.ply` point-cloud writer (`src/image.cpp`). CMake automatically detects optional `OpenMP` (`ECHO_RF_USE_OPENMP=ON`) and `FFTW3F` (`ECHO_RF_USE_FFTW=ON`) when present.
2. **Flat, pointer-free hot data structures**: The BVH tree, triangle list, I/Q frames, SAR range profiles, and 3D voxel volumes all reside in flat contiguous `std::vector` allocations—zero per-node heap allocations, zero virtual dispatch, and zero nested `std::vector<std::vector<T>>` indirections in hot loops.
3. **Deterministic reproducibility**: Noise synthesis (`mt19937_64(noise_seed)`) and surface-scatterer Monte Carlo sampling (`mt19937(0xEC405A2u)`) use explicit fixed seeds so benchmarks, images, and regression tests are bit-for-bit reproducible across runs.
4. **Hardened boundary checks & warning-clean builds**: Every public entry point validates dimensions, non-power-of-two FFT sizes, zero/negative frequencies or bandwidths, and degenerate vectors before allocating or indexing memory. The entire tree compiles cleanly under `-Wall -Wextra -Werror -Wpedantic -Wshadow` and passes AddressSanitizer + UndefinedBehaviorSanitizer with zero findings.

---

## 2. 32-Byte Cache-Aligned Flat SAH BVH

### 2.1 Cache-Line Memory Layout

As shown in **Fig. 1(a)**, each `BVHNode` (`include/echo_rf/bvh.hpp`) is explicitly aligned to 32 bytes—exactly half of an x86-64 / ARM64 64-byte L1 cache line:

```cpp
struct alignas(32) BVHNode {
    Vec3     bmin;           // Bytes [ 0..11]: AABB lower corner (3 x float32)
    uint32_t left_first = 0; // Bytes [12..15]: Leaf -> first tri index; Internal -> left child index
    Vec3     bmax;           // Bytes [16..27]: AABB upper corner (3 x float32)
    uint32_t tri_count  = 0; // Bytes [28..31]: 0 -> internal node; >0 -> leaf triangle count
};
static_assert(sizeof(BVHNode) == 32);
```

During recursive subdivision (`BVH::subdivide`), left and right child nodes are pushed consecutively (`left_idx = nodes_.size()`, `right_idx = left_idx + 1`), eliminating the need to store a `right_child` index and guaranteeing that both sibling bounding boxes are fetched together in a single cache-line load when testing an internal node.

### 2.2 8-Bin Surface Area Heuristic (SAH) Construction

At each internal node containing $N > 4$ triangles (up to `kMaxDepth = 32`), `BVH::subdivide()` evaluates 7 candidate split planes across each axis $a \in \{X, Y, Z\}$ (`kSahBins = 8`):

1. **Binning ($`O(N)`$)**: Triangles are mapped to bins via their precomputed centroids, accumulating per-bin counts and bounding boxes.
2. **Bidirectional prefix sweep ($`O(K)`$)**: A single pass accumulates left-prefix counts/areas $(N_L[i], A(B_L[i]))$ and right-suffix counts/areas $(N_R[i], A(B_R[i]))$.
3. **SAH cost & termination**: Candidate split cost $C_i = N_L[i]\,A(B_L[i]) + N_R[i]\,A(B_R[i])$ is compared against the unsplit parent leaf cost $C_{\mathrm{parent}} = N \cdot A(B_{\mathrm{parent}})$. If $\min C_i \ge C_{\mathrm{parent}}$, subdivision stops early rather than creating unprofitable splits.
4. **In-place partition & transient memory**: Triangles and centroids are partitioned in place around `best_pos`; the temporary `centroids` array is local to `BVH::build()` and freed immediately upon completion.

### 2.3 Zero-Allocation Iterative Traversal & Safe Slab Math

- **Finite inverse-direction slab test**: `Ray::make()` precomputes `inv_dir` clamping near-zero direction components ($|d_a| \le 10^{-12}$) to $\pm 10^{12}$, preventing `0.0 * inf = NaN` when a ray origin lies exactly on an axis-aligned bounding plane.
- **Nearest-child-first ordering (`BVH::intersect`)**: Both child AABBs are tested; the nearer child (`d_near`) is visited immediately while the farther child (`d_far`) is pushed onto a fixed `uint32_t stack[64]` only if `d_far < ray.t_max`. Tightening `ray.t_max` on every triangle hit prunes distant subtrees early.
- **Early-exit occlusion (`BVH::occluded`)**: Shadow queries for Next-Event Estimation and SAR surface visibility return `true` immediately on the first triangle intersection in $[t_{\min}, t_{\max})$ without sorting hit distances or computing surface normals.

### 2.4 Throughput Scaling Benchmarks

Measured on an Intel Core i5-14400 (`g++ 13.3 -O3 -march=native`, 40 spheres, 19,200 triangles, 11,687 BVH nodes = 365 KB total tree footprint, fitting entirely in L2 cache):

| Traversal Mode | Threads | Throughput | Speedup vs. Brute-Force |
| :--- | :---: | :---: | :---: |
| Reference Brute-Force (`intersect_brute_force`) | 1 | `0.009 MRays/s` | `1.0x` |
| Flat 8-Bin SAH BVH (`BVH::intersect`) | 1 | `11.513 MRays/s` | `1,250.4x` |
| Flat 8-Bin SAH BVH (`BVH::intersect`) | 10 | `42.259 MRays/s` | `4,589.5x` |

*BVH build time for 19,200 triangles: `14.73 ms`.*

---

## 3. Concurrency, Memory Footprint & Algorithmic Complexity

| Pipeline Stage | Time Complexity | Working Memory | Parallelization Axis (`OpenMP` / `std::jthread`) |
| :--- | :--- | :--- | :--- |
| `BVH::build` ($N_t$ tris) | $O(N_t \log N_t)$ | $76 N_t + 32 N_{\mathrm{nodes}}$ B | Single-threaded ($< 15\;\mathrm{ms}$ @ 20k tris) |
| `trace_radar_echoes` ($R_{\mathrm{az}} \times R_{\mathrm{el}}$ rays) | $O(R_{\mathrm{az}} R_{\mathrm{el}} B_{\max} \log N_t)$ | Per-thread return bins | Elevation rows `rays_el` |
| `synthesize_fmcw_iq` ($N_{\mathrm{ret}}$ echoes) | $O(N_{\mathrm{ret}} N_c N_s)$ | $8 N_c N_s$ B (`Complex`) | Sequential phasor recurrence |
| `process_range_doppler` | $O(N_c N_s \log(N_c N_s))$ | $8 N_c (N_s/2) + 4 N_c (N_s/2)$ B | Sequential ($< 1\;\mathrm{ms}$ @ $64 \times 256$) |
| 2D SAR pulse synthesis (SBR or $M$ scatterers) | $O(N_p M \log N_t)$ | $8 N_p N_{\mathrm{bins}}$ B (flat) | Outer aperture pulses `num_pulses` |
| 2D SAR TDBP (+ $K$ progressive snapshots) | $O(N_p N_x N_y)$ | $12 N_x N_y$ B (`accum` + `db`) | Image rows `img_ny` |
| 3D Volumetric SAR TDBP ($N_x \times N_y \times N_z$) | $O(N_p N_x N_y N_z)$ | $8 N_p N_{\mathrm{bins}} + 4 N_x N_y N_z$ B | Outer pulses, then Z-slices `nz` |

> **Design lesson (avoiding nested thread pools):** Parallelizing across aperture pulses once at the outer loop (with `tcfg.num_threads = 1` per pulse) and flattening `range_profiles` into a single contiguous allocation reduced 3D Volumetric SAR runtime ($64 \times 64 \times 48$, 140 pulses) from **`9,570 ms` to `2,171 ms` ($4.4\times$ speedup)**.

---

## 4. Complete C++20 Public API Reference

### 4.1 Geometry & Scene Construction (`geometry.hpp`)

- **`Material`**: `{ float permittivity_r, conductivity, roughness, rcs_gain; }`
  - `Material::metal(roughness = 0.02f, rcs_gain = 1.0f)` — PEC conductor ($\sigma = 10^7\;\mathrm{S/m}$, $|\Gamma_\perp| = 1$).
  - `Material::concrete(eps_r = 5.3f, roughness = 0.35f)` — Lossy dielectric ($\sigma = 0.05\;\mathrm{S/m}$, `rcs_gain = 0.35`).
- **`Scene`**:
  - `uint32_t add_material(const Material& m)`
  - `void add_triangle(a, b, c, mat_id, velocity = {})` — Counter-clockwise outward normal $(b-a)\times(c-a)$.
  - `void add_quad(p0, p1, p2, p3, mat_id, velocity = {})`
  - `void add_box(center, size, mat_id, velocity = {})` — 12 triangles, all 6 faces guaranteed outward-pointing.
  - `void add_sphere(center, radius, stacks, slices, mat_id, velocity = {})`
  - `void add_corner_reflector(apex, side, mat_id, velocity = {})` — Trihedral retro-reflector opening toward $(-X, -Y, +Z)$.
  - `size_t load_obj(path, mat_id, offset = {}, scale = 1.0f, velocity = {})` — Native Wavefront `.obj` parser supporting quads/n-gons (fan triangulation), `v/vt/vn`, negative indices, and whitespace/CRLF tolerance.

### 4.2 RF Ray Tracer (`rf_physics.hpp`)

- `Complex fresnel_te(float cos_theta_i, const Material& mat, float freq_hz)`
- `Complex fresnel_tm(float cos_theta_i, const Material& mat, float freq_hz)` — Exhibits exact Brewster-angle null on dielectrics and `+1` in the PEC limit.
- `Complex bragg_hh(float cos_theta_i, const Material& mat, float freq_hz)` / `bragg_vv(...)` — First-order Bragg/SPM rough-surface co-pol scattering amplitudes (in-phase across all angles).
- `float friis_power_ratio(float range_m, float freq_hz, float gt = 1.0f, float gr = 1.0f)`
- `Complex coherent_field_1way(float dist_m, float freq_hz, Complex gamma = {1, 0})`
- `std::vector<RadarReturn> trace_radar_echoes(const BVH& bvh, const Scene& scene, const TraceConfig& cfg)`
  - Automatically handles nadir boresight (`{0, 0, ±1}`) via fallback up-axis selection.

### 4.3 FMCW Range-Doppler & Micro-Doppler Pipeline (`fmcw.hpp`, `dsp.hpp`)

- `std::vector<Complex> synthesize_fmcw_iq(returns, const FmcwConfig& cfg, uint64_t noise_seed = 42)`
- `RangeDopplerMap process_range_doppler(iq_frame, const FmcwConfig& cfg)` — Requires power-of-two `num_samples` and `num_chirps`; returns empty map (`num_range_bins == 0`) otherwise.
- `std::vector<DetectedTarget> detect_rd_targets(const RangeDopplerMap& map, float threshold_below_peak_db = 20.0f, size_t max_targets = 8)` — Circularly wraps Doppler bin neighbors across $0 \leftrightarrow N_c - 1$.
- `std::vector<DetectedTarget> detect_rd_cfar(const RangeDopplerMap& map, const CfarConfig& cfg = {})` — 2D Cell-Averaging CFAR detector with circular Doppler wrap and safe small-map window clamping.
- `MicroDopplerSpectrogram compute_micro_doppler_stft(iq_stream, window_len, hop_len, prf_hz, carrier_hz)` — Hann-windowed STFT for rotating/vibrating targets.

### 4.4 2D, Polarimetric & 3D SAR Backprojection (`sar.hpp`)

- `SarImage simulate_sar_backprojection(const BVH& bvh, const Scene& scene, const SarConfig& cfg, std::vector<SarImage>* snapshots = nullptr, uint32_t num_snapshots = 0)`
  - Set `cfg.surface_scatterers = 0` for multi-bounce angular SBR, or `> 0` (e.g. `24000`) for smear-free ground mapping with exact BVH shadow occlusion.
- `PolSarImage simulate_polsar_backprojection(const BVH& bvh, const Scene& scene, const SarConfig& cfg)` — Coherent HH/VV/HV TDBP decomposed into Pauli Red (`|HH-VV|`), Green (`2|HV|`), and Blue (`|HH+VV|`).
- `SarVolume simulate_sar_3d_backprojection(const BVH& bvh, const Scene& scene, const Sar3DConfig& cfg)`
  - Orthogonal projections: `vol.mip_xy()`, `vol.mip_xz()`, `vol.mip_yz()`.

### 4.5 Visualization Exporters (`image.hpp`)

- `bool write_heatmap_ppm(path, data_db, width, height, dynamic_range_db = 45.0f)` — Writes binary `P6` PPM mapped through a 6-stop perceptual Inferno LUT over $[\mathrm{peak} - \mathrm{DR},\; \mathrm{peak}]$.
- `bool write_pauli_ppm(path, const PolSarImage& img, dynamic_range_db = 42.0f)` — Exports shared-peak-normalized Pauli RGB `.ppm`.
- `size_t write_sar_volume_ply(path, const SarVolume& vol, threshold_below_peak_db = 16.0f)` — Exports ASCII `.ply` vertices `(x, y, z, red, green, blue, intensity_db)`.

---

## 5. Practical Recipes & External Mesh Workflows

### Loading External Wavefront `.obj` Meshes

`Scene::load_obj()` natively parses arbitrary Wavefront `.obj` files (including quads/n-gons, `v/vt/vn` indices, and negative relative indices) with optional scale and 3D translation:

```cpp
Scene scene;
const uint32_t metal_id = scene.add_material(Material::metal(0.65f, 4.5f));
const size_t n_tris = scene.load_obj("stanford_bunny.obj", metal_id, {25.0f, 0.0f, 0.0f}, 30.0f);
BVH bvh;
bvh.build(scene.triangles);
```

See [`examples/obj_sar_demo.cpp`](../examples/obj_sar_demo.cpp) for a complete CLI scanner that auto-normalizes any `.obj` mesh, places it on a rough ground plane, and outputs both ground-truth and coherent SAR heatmaps.

### Selecting Alias-Free SAR Parameters

When configuring a new 2D or 3D SAR scene at carrier wavelength $\lambda = c_0 / f_c$ and nominal center range $R_0$:
1. Choose bandwidth $B = c_0 / (2\,\Delta R)$ for your target range resolution $\Delta R$, and set `range_bins` so $\Delta r = R_{\max} / N_{\mathrm{bins}} \le \Delta R / 2$.
2. Choose aperture length $L \approx \frac{\lambda R_0}{2\,\Delta y_{\mathrm{az}}}$ for your desired cross-range resolution $\Delta y_{\mathrm{az}}$.
3. Set `num_pulses` so pulse spacing $\Delta y_p = L / (N - 1)$ satisfies $\Delta y_p \le \frac{\lambda R_0}{2 W_y}$ across swath width $W_y$ to prevent azimuth grating lobes.

---

## 6. Build System, Verification Gates & Sanitizers

| Test Suite in `tests/test_physics.cpp` | Physical / Algorithmic Invariant Enforced |
| :--- | :--- |
| `test_bvh_parity` | Exact hit validity & distance ($\lvert\Delta t\rvert < 10^{-4}\;\mathrm{m}$) between 8-bin SAH BVH and $O(N)$ brute-force across 9,840 triangles and 1,000 random rays |
| `test_friis_and_two_ray` | Free-space Friis power ratio and Two-Ray PEC ground-reflection complex field interference ($< 10^{-5}$ relative error) |
| `test_fmcw_range_doppler` | End-to-end 77 GHz ray tracing, I/Q synthesis, 2D Hann FFT, and simultaneous Range + Doppler localization of receding and oncoming 3D targets |
| `test_sar_backprojection` | 10 GHz 2D Stripmap SAR localization accuracy ($< 0.85\;\mathrm{m}$ on a $0.60\;\mathrm{m}$-radius sphere) |
| `test_sar_3d_volumetric` | 2D-aperture 3D Volumetric SAR localization in $(x, y, z)$ ($0.61\;\mathrm{m}$ 3D error) |
| `test_occlusion_multibounce_and_edge_cases` | `BVH::occluded()` shadow rays, nadir boresight `{0,0,-1}` fan-out, 2-bounce bistatic Doppler preservation, non-power-of-two FFT rejection, Doppler bin-0 circular wrap, and degenerate/undersized input guards |
| `test_ppm_and_ply_export` | Binary `P6` PPM and ASCII `ply` header & point-count verification |
| `test_box_normals_and_scatterer_sar` | Outward normal orientation on all 12 `add_box()` triangles, fixed-scatterer SAR energy, progressive `snapshots` consistency, and zero-bandwidth / undersized-PLY guards |
| `test_obj_cfar_polsar_and_micro_doppler` | `.obj` quad/negative-index/corrupt-face parsing, TM Fresnel Brewster null & PEC `+1`, Bragg/SPM post-Brewster phase invariance, 2D CA-CFAR + tiny-map window clamping, Pauli RGB export, and STFT exact Doppler bin localization |

Run Release + Sanitizer builds:

```bash
# Optimized native Release build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# AddressSanitizer + UndefinedBehaviorSanitizer build
cmake -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DECHO_RF_ENABLE_NATIVE=OFF \
      -DCMAKE_CXX_FLAGS="-O1 -fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-san -j
ctest --test-dir build-san --output-on-failure
```
