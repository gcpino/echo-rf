# `echo-rf` — C++20 Ray-Tracing RF & Radar Simulator (FMCW + 2D/3D SAR)

A data-oriented **C++20** electromagnetic ray-tracing and radar signal simulator featuring a **32-byte cache-aligned SAH BVH**, coherent multi-bounce RF physics (Fresnel reflection, Friis path loss, phase, Doppler), and three full radar DSP pipelines:

- **FMCW Range-Doppler, Micro-Doppler & Multi-Target Kalman Tracking** (coherent I/Q beat-signal synthesis, 2D Hann-windowed FFT, 2D CA-CFAR, STFT Micro-Doppler spectrograms, and a 2D Constant-Velocity Kalman tracker with Mahalanobis gating, GNN association, and coasting through BVH occlusions — [`docs/tracking_demo.html`](docs/tracking_demo.html))
- **2D Stripmap, Ground-Mapping & Polarimetric SAR** (angular SBR or fixed-phase-center scatterers with BVH shadow rays, complex TE/TM Fresnel + Bragg/SPM rough-surface scattering, Pauli RGB PolSAR decomposition, and progressive aperture focusing)
- **3D Volumetric SAR & Interactive Viewer** (2D planar synthetic aperture → OpenMP-accelerated 3D voxel Backprojection → ASCII `.ply` point cloud, orthogonal MIP heatmaps, and browser-based [`docs/sar3d_viewer.html`](docs/sar3d_viewer.html))
- **Built-in Wavefront `.obj` Mesh Loader** (`Scene::load_obj()` supporting quads/n-gons, `v/vt/vn`, and negative indices)

Compiles out-of-the-box with zero required external dependencies (built-in C++20 radix-2 FFT, Inferno `.ppm` heatmap & Pauli RGB writer, and `.ply` point-cloud exporter), with optional `OpenMP` and `FFTW3F` auto-detection via CMake.

## Airborne Ground-Mapping SAR Demo

7,236-triangle procedural airfield (`40 m × 40 m` swath, `0.125 m` range resolution, 360 pulses, 24,000 fixed surface scatterers + BVH shadow rays) reconstructed in **641 ms**:

![Airborne UWB Stripmap SAR vs Ground Truth](docs/airfield_comparison.png)

Progressive synthetic aperture focusing (integrating from 15 to 360 pulses across a 48 m flight path):

![Synthetic Aperture Focusing](docs/airfield_sar_focusing.gif)

Polarimetric Pauli RGB SAR decomposition (Red: dihedral double-bounce, Green: cross-pol volume, Blue: single-bounce surface) and 24 GHz hovering 2-blade UAV Micro-Doppler STFT spectrogram:

![Polarimetric Pauli RGB SAR and UAV Rotor Micro-Doppler](docs/fig_polsar_microdoppler.png)

External Wavefront `.obj` mesh scans via `Scene::load_obj()` (Utah Teapot, Cow, and 69,451-triangle Stanford Bunny — BVH built in `40.1 ms`, 300-pulse coherent SAR in `597.9 ms`):

![Wavefront .obj Mesh SAR Scans](docs/fig_obj_sar_gallery.png)

## Documentation

- **[Electromagnetic & Radar Theory (`docs/THEORY.md`)](docs/THEORY.md)** ([PDF](docs/THEORY.pdf)) — Mathematical formulation of Friis / Two-Ray propagation, complex TE/TM Fresnel & Bragg/SPM scattering, multi-bounce bistatic Doppler, FMCW Range-Doppler, 2D CA-CFAR & Micro-Doppler STFT, 2D/3D Time-Domain Backprojection, and Polarimetric Pauli SAR.
- **[Architecture & API Guide (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** ([PDF](docs/ARCHITECTURE.pdf)) — 32-byte cache-aligned SAH BVH layout, OpenMP / `std::jthread` threading model, complete C++20 API reference (including `.obj` mesh loading), and ASan/UBSan build instructions.

## Architecture

```text
3D Scene (Meshes + Materials + Velocities)
   -> 32-byte Cache-Aligned Flat SAH BVH (2 nodes / 64B cache line)
   -> Multi-Bounce Coherent RF Ray Tracer (Fresnel TE, 1/R^2, NEE shadow rays, Doppler)
        ├──> FMCW Synthesizer -> 2D Range-Doppler FFT -> Target Detector + Heatmap
        ├──> 2D SAR Aperture Pulses -> Multithreaded Backprojection -> 2D SAR Image + Focus Frames
        └──> 3D SAR Planar Aperture -> 3D Voxel Backprojection -> .ply Point Cloud + MIP Heatmaps
```

## Benchmarks (`Intel Core i5-14400`, `-O3 -march=native`, 19,200 triangles)

```text
====================================================================
 echo-rf Benchmark | Triangles: 19200 | BVH Nodes: 11687 (32 B/node)
 SAH BVH Build Time: 14.73 ms
====================================================================
 Brute-Force (1T)   :  0.009 MRays/s  (hits=46 / 2000)
 SAH BVH     (1T)   : 11.513 MRays/s  (1250.4x speedup, hits=10093)
 SAH BVH     (10T)  : 42.259 MRays/s  (4589.5x speedup, hits=10093)
====================================================================
```

## Analytical Validation (`ctest`)

```text
[PASS] test_bvh_parity (9840 triangles, 6047 nodes, 1000 rays, 343 hits exact)
[PASS] test_friis_and_two_ray (rel_err = 3.02e-07)
[PASS] test_fmcw_range_doppler (returns=904, dR=0.20 m, dv=0.76 m/s)
[PASS] test_sar_backprojection (peak=(21.41, 2.78) vs true=(22.00, 3.00), err=0.63 m)
[PASS] test_sar_3d_volumetric (peak=(19.49, 2.15, 4.20) vs true=(20.00, 2.00, 4.50), err3D=0.61 m)
[PASS] test_occlusion_multibounce_and_edge_cases
[PASS] test_ppm_and_ply_export
[PASS] test_box_normals_and_scatterer_sar
[PASS] test_obj_cfar_polsar_and_micro_doppler
[PASS] test_kalman_tracker_and_occlusion (coasted=9 frames, ID=1 continuous)
ALL ECHO-RF ANALYTICAL & PHYSICS GATES PASSED
```

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Analytical physics & BVH parity tests
ctest --test-dir build --output-on-failure

# MRays/s benchmark
./build/bench_echo_rf

# Demos (Range-Doppler, 2D Stripmap SAR, 3D Volumetric SAR, Airfield Ground-Mapping SAR)
./build/fmcw_demo
./build/sar_demo
./build/sar3d_demo
./build/airfield_sar_demo output
./build/polsar_microdoppler_demo output
./build/obj_sar_demo path/to/mesh.obj output/mesh
./build/tracking_demo docs/tracking_demo.html
```

## Repository Layout

- `include/echo_rf/` — Public C++20 headers (`math.hpp`, `geometry.hpp`, `bvh.hpp`, `rf_physics.hpp`, `dsp.hpp`, `fmcw.hpp`, `tracker.hpp`, `sar.hpp`, `image.hpp`)
- `src/` — Flat SAH BVH, RF physics ray tracer, pluggable FFT/DSP, FMCW Range-Doppler, 2D Kalman tracker, 2D/3D SAR Backprojection, and Inferno PPM/PLY writers
- `tests/test_physics.cpp` — BVH parity, Friis + Two-Ray Ground Reflection, FMCW, 2D/3D SAR, occlusion, nadir, multi-bounce Doppler, and PPM/PLY export gates
- `bench/bench_echo_rf.cpp` — Brute-force vs 1T/MT SAH BVH throughput benchmark
- `examples/` — `fmcw_demo.cpp`, `sar_demo.cpp`, `sar3d_demo.cpp`, `airfield_sar_demo.cpp`, `polsar_microdoppler_demo.cpp`, and `obj_sar_demo.cpp`
- `docs/` — [`THEORY.md`](docs/THEORY.md)/[`THEORY.pdf`](docs/THEORY.pdf), [`ARCHITECTURE.md`](docs/ARCHITECTURE.md)/[`ARCHITECTURE.pdf`](docs/ARCHITECTURE.pdf), interactive 3D viewer [`sar3d_viewer.html`](docs/sar3d_viewer.html), and publication-grade figures

## License

MIT.
