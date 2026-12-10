# Electromagnetic Propagation & Coherent Radar Signal Processing Theory

**Technical Reference Monograph for `echo-rf`**  
*Data-Oriented C++20 Ray-Tracing Simulator for FMCW Range-Doppler, 2D Stripmap SAR, and 3D Volumetric SAR*

---

## Contents

1. [Nomenclature & Physical Constants](#1-nomenclature--physical-constants)
2. [Electromagnetic Wave Propagation & Surface Scattering](#2-electromagnetic-wave-propagation--surface-scattering)
   - [2.1 Helmholtz Propagator & Friis Free-Space Link Budget](#21-helmholtz-propagator--friis-free-space-link-budget)
   - [2.2 Analytical Two-Ray Ground Reflection & Interference Nulls](#22-analytical-two-ray-ground-reflection--interference-nulls)
   - [2.3 Lossy Dielectrics, TE/TM Fresnel Reflection & Bragg/SPM Scattering](#23-lossy-dielectrics-tetm-fresnel-reflection--braggspm-scattering)
   - [2.4 Shooting-and-Bouncing-Rays (SBR) & Next-Event Estimation](#24-shooting-and-bouncing-rays-sbr--next-event-estimation)
   - [2.5 Multi-Bounce Bistatic Doppler Kinematics](#25-multi-bounce-bistatic-doppler-kinematics)
3. [Linear FMCW Range-Doppler & Micro-Doppler Signal Processing](#3-linear-fmcw-range-doppler--micro-doppler-signal-processing)
   - [3.1 Linear Frequency-Modulated Chirp & Dechirp Mixing](#31-linear-frequency-modulated-chirp--dechirp-mixing)
   - [3.2 Fast-Time / Slow-Time 2D Baseband Signal Model](#32-fast-time--slow-time-2d-baseband-signal-model)
   - [3.3 Floating-Point Carrier Phase Precision at Millimeter-Wave](#33-floating-point-carrier-phase-precision-at-millimeter-wave)
   - [3.4 Resolution, Ambiguity & 2D Windowed FFT Processing](#34-resolution-ambiguity--2d-windowed-fft-processing)
   - [3.5 2D Cell-Averaging CFAR & Micro-Doppler STFT Analysis](#35-2d-cell-averaging-cfar--micro-doppler-stft-analysis)
4. [2D Stripmap, Ground-Mapping & Polarimetric SAR](#4-2d-stripmap-ground-mapping--polarimetric-sar)
   - [4.1 Bandlimited Range Compression & Hann-Tapered Sinc Kernel](#41-bandlimited-range-compression--hann-tapered-sinc-kernel)
   - [4.2 Coherent Time-Domain Backprojection (TDBP)](#42-coherent-time-domain-backprojection-tdbp)
   - [4.3 Cross-Range Resolution & Azimuth Nyquist Sampling](#43-cross-range-resolution--azimuth-nyquist-sampling)
   - [4.4 Phase-Center Sliding vs. Fixed Surface Scatterer Sampling](#44-phase-center-sliding-vs-fixed-surface-scatterer-sampling)
   - [4.5 SAR Radiometric & Geometric Phenomenology](#45-sar-radiometric--geometric-phenomenology)
   - [4.6 Polarimetric Pauli RGB Decomposition & External Mesh Scans](#46-polarimetric-pauli-rgb-decomposition--external-mesh-scans)
5. [3D Volumetric SAR Tomography](#5-3d-volumetric-sar-tomography)
   - [5.1 Elevation Ambiguity of 1D Apertures & Cylindrical Iso-Range Shells](#51-elevation-ambiguity-of-1d-apertures--cylindrical-iso-range-shells)
   - [5.2 2D Planar Synthetic Apertures & 3D Voxel Backprojection](#52-2d-planar-synthetic-apertures--3d-voxel-backprojection)
6. [Equation-to-Code Traceability Matrix](#6-equation-to-code-traceability-matrix)
7. [References](#7-references)

---

## 1. Nomenclature & Physical Constants

| Symbol | Definition | Unit | Code Identifier |
| :--- | :--- | :--- | :--- |
| $c_0$ | Speed of light in vacuum ($299\,792\,458$) | $\mathrm{m/s}$ | `kC0` (`math.hpp`) |
| $\varepsilon_0$ | Vacuum electric permittivity ($8.8541878 \times 10^{-12}$) | $\mathrm{F/m}$ | `kEps0` (`rf_physics.hpp`) |
| $f_c$ | Radar carrier frequency | $\mathrm{Hz}$ | `carrier_hz` / `freq_hz` |
| $\lambda$ | Carrier wavelength ($c_0 / f_c$) | $\mathrm{m}$ | `wavelength_m()` |
| $k$ | One-way free-space wavenumber ($2\pi / \lambda$) | $\mathrm{rad/m}$ | `k` |
| $k_{2\mathrm{w}}$ | Two-way monostatic phase constant ($4\pi f_c / c_0$) | $\mathrm{rad/m}$ | `k_2way` (`sar.cpp`) |
| $B$ | Chirp or pulse RF bandwidth | $\mathrm{Hz}$ | `bandwidth_hz` |
| $T_c$ | Single FMCW chirp duration | $\mathrm{s}$ | `chirp_s` |
| $S$ | FMCW chirp rate ($B / T_c$) | $\mathrm{Hz/s}$ | `slope_hz_per_s()` |
| $\varepsilon_r, \sigma$ | Relative permittivity and bulk conductivity | $-,\; \mathrm{S/m}$ | `permittivity_r`, `conductivity` |
| $\tilde{\varepsilon}_r$ | Complex relative dielectric constant | $-$ | `eps_c` (`rf_physics.cpp`) |
| $\Gamma_{\perp}, \Gamma_{\parallel}$ | Complex TE (H-pol) and TM (V-pol) Fresnel reflection coefficients | $-$ | `fresnel_te()`, `fresnel_tm()` |
| $\alpha_{HH}, \alpha_{VV}$ | First-order Bragg / SPM rough-surface co-pol amplitudes | $-$ | `bragg_hh()`, `bragg_vv()` |
| $\alpha, g_{\mathrm{rcs}}$ | Surface roughness factor $\in [0, 1]$ and RCS scale | $-,\; -$ | `roughness`, `rcs_gain` |
| $\Delta R, \Delta y_{\mathrm{az}}$ | Slant-range and azimuth cross-range spatial resolution | $\mathrm{m}$ | `range_res_m()`, `bw_res` |

---

## 2. Electromagnetic Wave Propagation & Surface Scattering

### 2.1 Helmholtz Propagator & Friis Free-Space Link Budget

In a homogeneous, lossless, isotropic medium (free space), each Cartesian component of a time-harmonic electric field $\mathbf{E}(\mathbf{r})\,e^{+j\omega t}$ satisfies the scalar Helmholtz equation $(\nabla^2 + k^2)\psi(\mathbf{r}) = 0$ with wavenumber $k = \omega / c_0 = 2\pi / \lambda$. The outward-propagating spherical Green's function from an isotropic point radiator at distance $R$ carries amplitude decay $1/R$ and linear phase retardation $-kR$.

Normalizing to transmit antenna gain $G_t$ and effective receive aperture $A_e = G_r \lambda^2 / (4\pi)$ yields the **Friis free-space transmission power ratio**:

$$\frac{P_r}{P_t} = G_t G_r \left(\frac{\lambda}{4\pi R}\right)^2$$

Taking the complex square root (with $G_t = G_r = 1$ for isotropic reference elements) and incorporating a complex boundary reflection factor $\Gamma \in \mathbb{C}$ gives the **coherent one-way complex field transfer ratio**:

$$\frac{E(R)}{E_0} = \Gamma \cdot \frac{\lambda}{4\pi R} \exp(-j k R)$$

### 2.2 Analytical Two-Ray Ground Reflection & Interference Nulls

Consider a transmitter at $`\mathbf{r}_t = (0, 0, h_t)`$ and a receiver at $`\mathbf{r}_r = (d, 0, h_r)`$ above a flat ground plane at $z = 0$. Coherent superposition sums the line-of-sight path $`R_{\mathrm{dir}} = \sqrt{d^2 + (h_r - h_t)^2}`$ and the ground-reflected specular path $`R_{\mathrm{ref}} = \sqrt{d^2 + (h_r + h_t)^2}`$:

$$\frac{E_{\mathrm{tot}}(d)}{E_0} = \frac{\lambda}{4\pi} \left[ \frac{\exp(-j k R_{\mathrm{dir}})}{R_{\mathrm{dir}}} + \Gamma_{\perp}(\theta_i)\,\frac{\exp(-j k R_{\mathrm{ref}})}{R_{\mathrm{ref}}} \right]$$

Over a Perfect Electric Conductor (PEC) plane ($\Gamma_{\perp} = -1$), when $d \gg h_t, h_r$, Taylor expansion gives $\Delta R = R_{\mathrm{ref}} - R_{\mathrm{dir}} \approx \frac{2 h_t h_r}{d}$, yielding constructive $+6\;\mathrm{dB}$ maxima when $k\Delta R = (2m+1)\pi$ and deep destructive nulls when $k\Delta R = 2m\pi$, followed by an asymptotic $1/d^4$ ($-40\;\mathrm{dB/decade}$) roll-off beyond the critical breakpoint distance $d_b = 4 h_t h_r / \lambda$.

![Two-Ray PEC Ground Reflection Validation and Complex TE Fresnel Reflection](fig_propagation_fresnel.png)

As shown in **Fig. 1(a)** and enforced in `test_friis_and_two_ray`, `echo-rf`'s BVH ray-traced ground bounce reproduces the exact analytical interference curve to a relative complex-field error of $3.02 \times 10^{-7}$.

### 2.3 Lossy Dielectrics, TE/TM Fresnel Reflection & Bragg/SPM Scattering

In a conductive dielectric governed by Ampère–Maxwell's law $\nabla \times \mathbf{H} = (\sigma + j\omega\varepsilon_0\varepsilon_r)\mathbf{E}$, conduction current and displacement current combine into an effective **complex relative permittivity**:

$$\tilde{\varepsilon}_r(\omega) = \varepsilon_r - j \frac{\sigma}{\omega \varepsilon_0} = \varepsilon_r - j \frac{\sigma}{2\pi f_c \varepsilon_0}$$

The loss tangent $\tan\delta = \sigma / (2\pi f_c \varepsilon_0 \varepsilon_r)$ separates low-loss dielectrics (dry asphalt, $\tan\delta \ll 1$) from good conductors (metals, $\sigma \sim 10^7\;\mathrm{S/m}$, $\tan\delta \gg 1$). Enforcing tangential $\mathbf{E}$ and $\mathbf{H}$ continuity across a planar interface at incidence angle $\theta_i$ ($\cos\theta_i = -\hat{\mathbf{d}}_{\mathrm{in}} \cdot \hat{\mathbf{n}}$) yields the **complex TE (H-pol) and TM (V-pol) Fresnel reflection coefficients**:

$$\Gamma_{\perp}(\theta_i) = \frac{\cos\theta_i - \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}{\cos\theta_i + \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}, \qquad \Gamma_{\parallel}(\theta_i) = \frac{\tilde{\varepsilon}_r\cos\theta_i - \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}{\tilde{\varepsilon}_r\cos\theta_i + \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}$$

where $\operatorname{Re}\sqrt{\cdot} \ge 0$. On low-loss dielectrics, $\Gamma_{\parallel}$ vanishes at the **Brewster angle** $\theta_B = \arctan(\sqrt{\varepsilon_r})$ and flips sign beyond it; in the PEC limit ($\sigma \ge 10^5\;\mathrm{S/m}$), `fresnel_te()` returns $-1$ and `fresnel_tm()` returns $+1$ (**Fig. 1(b)**).

While specular Fresnel governs mirror-like reflections and dihedral walls, oblique diffuse backscatter from rough dielectric terrain (such as grass or soil) is governed by the **first-order Bragg / Small-Perturbation Model (SPM)**:

$$\alpha_{HH}(\theta_i) = \frac{\tilde{\varepsilon}_r - 1}{\big(\cos\theta_i + \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}\big)^2}, \qquad \alpha_{VV}(\theta_i) = \frac{(\tilde{\varepsilon}_r - 1)\big[(\tilde{\varepsilon}_r - 1)\sin^2\theta_i + \tilde{\varepsilon}_r\big]}{\big(\tilde{\varepsilon}_r\cos\theta_i + \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}\big)^2}$$

Unlike specular $\Gamma_{\parallel}$, $\alpha_{HH}$ and $\alpha_{VV}$ remain strictly **in phase across all incidence angles** ($0^\circ\text{--}89^\circ$, including past $\theta_B$) with $|\alpha_{VV}| \ge |\alpha_{HH}|$, ensuring rough dielectric ground maps physically to odd-bounce surface scattering in PolSAR.

### 2.4 Shooting-and-Bouncing-Rays (SBR) & Next-Event Estimation

Pure specular ray tracing misses monostatic radar returns unless a ray strikes a facet at exact normal incidence ($\theta_i = 0^\circ$) or completes a retro-reflective multi-bounce corner path. `echo-rf` therefore combines **deterministic Next-Event Estimation (NEE)** at every bounce with **forward specular ray continuation**:

1. **Antenna pattern weighting**: Rays span the azimuth/elevation field of view $(u, v) \in [-0.5, 0.5]^2$ with a Gaussian main-lobe taper $w_{\mathrm{beam}}(u,v) = \exp[-2(u^2 + v^2)]$ normalized by $1/\sqrt{N_{\mathrm{az}} N_{\mathrm{el}}}$ so total integrated power is invariant to ray density.
2. **NEE monostatic visibility**: At hit point $`\mathbf{p}_b`$ with outward normal $`\hat{\mathbf{n}}_b`$, a shadow ray is traced toward the radar $`\hat{\mathbf{d}}_{\mathrm{back}} = (\mathbf{r}_{\mathrm{radar}} - \mathbf{p}_b) / R_{\mathrm{back}}`$ via `BVH::occluded()`.
3. **Two-lobe surface scattering**: Unoccluded hits evaluate a Phong-like coherent retro-reflection lobe plus a diffuse micro-roughness backscatter lobe:

$$w_{\mathrm{scatter}} = g_{\mathrm{rcs}} \left[ (1 - \alpha)\,\max\!\big(0, \hat{\mathbf{r}}_{\mathrm{spec}} \cdot \hat{\mathbf{d}}_{\mathrm{back}}\big)^{24} + \alpha\,\max\!\big(0, \hat{\mathbf{n}}_b \cdot \hat{\mathbf{d}}_{\mathrm{back}}\big) \right]$$

where $`\hat{\mathbf{r}}_{\mathrm{spec}} = \hat{\mathbf{d}}_{\mathrm{in}} - 2(\hat{\mathbf{d}}_{\mathrm{in}}\cdot\hat{\mathbf{n}}_b)\hat{\mathbf{n}}_b`$. The return weight incorporates round-trip monostatic spreading $`1 / R_{\mathrm{eff}}^2`$ ($`1 / R_{\mathrm{eff}}^4`$ in power), with $`R_{\mathrm{eff}} = L_{2\mathrm{w}} / 2`$.
4. **Specular bounce continuation**: If $`b < B_{\max}`$, the ray continues along $`\hat{\mathbf{r}}_{\mathrm{spec}}`$ with throughput attenuated by $`\Gamma_{\perp}(\theta_i)(1 - 0.5\alpha)`$, naturally capturing **dihedral ground-wall** ($b=2$) and **trihedral corner-reflector** ($b=3$) retro-reflections.

### 2.5 Multi-Bounce Bistatic Doppler Kinematics

Consider an $M$-bounce ray path leaving a stationary monostatic radar at $`\mathbf{r}_0`$, reflecting sequentially at moving points $`\mathbf{p}_1(t), \dots, \mathbf{p}_M(t)`$ with instantaneous velocities $`\mathbf{v}_1, \dots, \mathbf{v}_M`$, and returning to $`\mathbf{r}_{M+1} = \mathbf{r}_0`$. Let $`L_k(t) = \|\mathbf{p}_k(t) - \mathbf{p}_{k-1}(t)\|_2`$ and $`\hat{\mathbf{d}}_k = (\mathbf{p}_k - \mathbf{p}_{k-1}) / L_k`$. Differentiating the total optical path length $`L_{\mathrm{tot}}(t) = \sum_{k=1}^{M+1} L_k(t)`$ with respect to time gives:

$$\frac{d L_{\mathrm{tot}}}{dt} = \sum_{k=1}^{M+1} \hat{\mathbf{d}}_k \cdot (\mathbf{v}_k - \mathbf{v}_{k-1}) = \sum_{k=1}^{M} \mathbf{v}_k \cdot \big(\hat{\mathbf{d}}_k - \hat{\mathbf{d}}_{k+1}\big)$$

since $`\mathbf{v}_0 = \mathbf{v}_{M+1} = \mathbf{0}`$. Equating the instantaneous Doppler shift $`f_D = -\frac{1}{\lambda}\frac{d L_{\mathrm{tot}}}{dt}`$ to the standard monostatic convention $`f_D = -\frac{2 v_{r,\mathrm{eff}}}{\lambda}`$ (or $`+2 v_{r,\mathrm{eff}}/\lambda`$ depending on sign convention; in `echo-rf`, $v_r > 0$ denotes receding path growth $\frac{dR}{dt} > 0$) yields the **exact multi-bounce effective radial velocity**:

$$v_{r,\mathrm{eff}} = \frac{1}{2} \sum_{k=1}^{M} \mathbf{v}_k \cdot \big(\hat{\mathbf{d}}_{\mathrm{in},k} - \hat{\mathbf{d}}_{\mathrm{out},k}\big)$$

- **Single bounce** ($M=1$): $`\hat{\mathbf{d}}_{\mathrm{out},1} = -\hat{\mathbf{d}}_{\mathrm{in},1} \implies v_{r,\mathrm{eff}} = \mathbf{v}_1 \cdot \hat{\mathbf{d}}_{\mathrm{in},1}`$.
- **Ground-to-target multipath** ($M=2$, static ground $`\mathbf{v}_1 = \mathbf{0}`$, moving target $`\mathbf{v}_2`$): $`v_{r,\mathrm{eff}} = \frac{1}{2}\mathbf{v}_2 \cdot (\hat{\mathbf{d}}_{\mathrm{in},2} - \hat{\mathbf{d}}_{\mathrm{back}})`$, preserving the full bistatic Doppler shift without artificial $1/M$ dilution.

---

## 3. Linear FMCW Range-Doppler & Micro-Doppler Signal Processing

### 3.1 Linear Frequency-Modulated Chirp & Dechirp Mixing

During chirp $m \in \{0, \dots, N_c - 1\}$, an up-chirp FMCW transmitter radiates a linear frequency-modulated (LFM) waveform over $t \in [0, T_c)$:

$$s_{\mathrm{tx}}(t) = \exp\!\left(j 2\pi \left[ f_c t + \frac{1}{2} S t^2 \right]\right), \qquad S = \frac{B}{T_c}$$

A scatterer at initial slant range $R_0$ receding at radial velocity $v_r$ has round-trip delay $\tau(m, t) = \frac{2(R_0 + v_r (m T_c + t))}{c_0} \approx \tau_0 + \frac{2 v_r}{c_0} m T_c$ (under the standard stop-and-hop approximation $v_r T_c \ll \Delta R$). Dechirp mixing (multiplying $s_{\mathrm{tx}}(t) \cdot s_{\mathrm{rx}}^*(t)$ and low-pass filtering) yields the complex beat signal:

$$s_b(m, t) = A \exp\!\left(j 2\pi \left[ f_c \tau_0 + S\tau_0 t + \frac{2 f_c v_r}{c_0} m T_c - \frac{1}{2} S \tau_0^2 \right]\right)$$

For short- and medium-range microwave radar ($R < 250\;\mathrm{m}$, $\tau_0 < 1.7\;\mu\mathrm{s}$), the residual video phase (RVP) term $\pi S \tau_0^2$ is negligible or constant per range bin.

### 3.2 Fast-Time / Slow-Time 2D Baseband Signal Model

Sampling fast time at $t_n = n \Delta t$ ($\Delta t = T_c / N_s$, $f_s = N_s / T_c$) produces the discrete $N_c \times N_s$ baseband frame synthesized in `synthesize_fmcw_iq()`:

$$x[m, n] = \sum_{i=1}^{N_{\mathrm{ret}}} A_i \exp\!\Big(j\big(\phi_{0,i} + n\,\Delta\phi_{\mathrm{fast},i} + m\,\Delta\phi_{\mathrm{slow},i}\big)\Big) + w[m, n]$$

with incremental phase steps:

$$\Delta\phi_{\mathrm{fast},i} = 2\pi (S \tau_i) \Delta t, \qquad \Delta\phi_{\mathrm{slow},i} = 2\pi \left(\frac{2 f_c v_{r,i}}{c_0}\right) T_c, \qquad \phi_{0,i} = (2\pi f_c \tau_i) \bmod 2\pi$$

Rather than calling `std::sin` and `std::cos` inside the $O(N_{\mathrm{ret}} N_c N_s)$ inner loop, `echo-rf` precomputes unit complex rotators $z_{\mathrm{fast}} = e^{j\Delta\phi_{\mathrm{fast}}}$ and $z_{\mathrm{slow}} = e^{j\Delta\phi_{\mathrm{slow}}}$ once per return and advances the inner loop via a single complex multiplication `phasor *= step_fast`.

### 3.3 Floating-Point Carrier Phase Precision at Millimeter-Wave

At $f_c = 77\;\mathrm{GHz}$ ($\lambda \approx 3.89\;\mathrm{mm}$) and $R = 100\;\mathrm{m}$, the raw carrier phase is:

$$\Phi = 2\pi f_c \tau \approx 2\pi (7.7 \times 10^{10})(6.67 \times 10^{-7}) \approx 3.23 \times 10^5\;\mathrm{rad}$$

An IEEE-754 `float32` has a 24-bit significand ($\epsilon_{\mathrm{mach}} = 2^{-23} \approx 1.19 \times 10^{-7}$), so at $|\Phi| \approx 3.23 \times 10^5$ the unit in the last place (ULP) is $2^{18} \cdot 2^{-23} = 2^{-5} \approx 0.031\;\mathrm{rad}$ ($\sim 1.8^\circ$), degrading to $> 0.25\;\mathrm{rad}$ at kilometer ranges! Computing and wrapping $\phi_0 = \operatorname{fmod}(2\pi f_c \tau,\, 2\pi)$ in 64-bit `double` (53-bit significand, ULP $\approx 10^{-11}\;\mathrm{rad}$) preserves exact coherent interferometric phase before converting to `float32` phasors.

### 3.4 Resolution, Ambiguity & 2D Windowed FFT Processing

Applying a separable 2D **Hann window** $w_H[n] = \frac{1}{2}\big(1 - \cos\frac{2\pi n}{N - 1}\big)$ along both fast time ($N_s$) and slow time ($N_c$) suppresses first-sidelobe leakage from $-13.3\;\mathrm{dB}$ (rectangular) to **$-31.5\;\mathrm{dB}$** (at a modest $1.5\times$ mainlobe 3-dB width trade-off), preventing intense stationary ground clutter from masking weak moving targets such as small UAVs.

![77 GHz Automotive FMCW Range-Doppler Spectrum](fig_fmcw_range_doppler.png)

| Radar Parameter | Analytical Expression | `fmcw_demo` Value |
| :--- | :--- | :--- |
| Carrier frequency / wavelength | $f_c,\; \lambda = c_0 / f_c$ | $77.0\;\mathrm{GHz},\; 3.89\;\mathrm{mm}$ |
| Bandwidth & chirp duration | $B,\; T_c$ | $375\;\mathrm{MHz},\; 40\;\mu\mathrm{s}$ |
| Frame dimensions | $N_c \times N_s$ | $64 \times 256$ |
| Slant-range resolution | $\Delta R = \dfrac{c_0}{2 B}$ | $0.40\;\mathrm{m}$ |
| Max unambiguous range (real beat / half-spectrum) | $R_{\max} = \dfrac{N_s}{2}\,\Delta R$ | $51.16\;\mathrm{m}$ |
| Radial velocity resolution | $\Delta v_r = \dfrac{\lambda}{2 N_c T_c}$ | $0.76\;\mathrm{m/s}$ |
| Max unambiguous radial velocity | $v_{r,\max} = \pm \dfrac{\lambda}{4 T_c}$ | $\pm 24.33\;\mathrm{m/s}$ |

**Fig. 2** displays the resulting Range-Doppler map from `fmcw_demo`: all three moving targets (receding car at $+10.7\;\mathrm{m/s}$, oncoming truck at $-5.3\;\mathrm{m/s}$, and low-RCS approaching drone at $-13.7\;\mathrm{m/s}$) separate cleanly from the extended $v_r = 0$ ground-clutter ridge.

### 3.5 2D Cell-Averaging CFAR & Micro-Doppler STFT Analysis

Fixed-threshold peak detection fails in non-stationary clutter. `detect_rd_cfar()` implements a **2D Cell-Averaging Constant False Alarm Rate (CA-CFAR)** detector over linear power $P[d, r] = 10^{P_{\mathrm{dB}}[d, r]/10}$: for each Cell Under Test (CUT), a guard ring $(G_d, G_r)$ isolates target sidelobes while a surrounding training annulus $(T_d, T_r)$ with circular Doppler wrap estimates local noise power $\hat{\mu}$ and enforces $P_{\mathrm{CUT}} > \alpha_{\mathrm{CFAR}} \hat{\mu}$, where $\alpha_{\mathrm{CFAR}} = N_{\mathrm{train}}(P_{\mathrm{fa}}^{-1/N_{\mathrm{train}}} - 1)$.

For rotating or vibrating structures (such as UAV propellers), bulk Doppler splits into time-varying **micro-Doppler** sidebands. A blade of length $L_b$ rotating at $f_{\mathrm{rot}}$ produces periodic tip velocity flashes $v_{\mathrm{tip}}(t) = 2\pi f_{\mathrm{rot}} L_b \sin(2\pi f_{\mathrm{rot}} t)$. `compute_micro_doppler_stft()` resolves these instantaneous frequencies via a Hann-windowed **Short-Time Fourier Transform (STFT)** with hop size $H$ and fftshifted velocity bins $v_r \in [-\frac{\lambda\,\mathrm{PRF}}{4}, +\frac{\lambda\,\mathrm{PRF}}{4})$.

---

## 4. 2D Stripmap, Ground-Mapping & Polarimetric SAR

### 4.1 Bandlimited Range Compression & Hann-Tapered Sinc Kernel

After matched-filtering a transmitted pulse of bandwidth $B$ centered at $f_c$, an ideal point scatterer at one-way slant range $r_i$ produces a complex range-compressed response proportional to $\exp(-j k_{2\mathrm{w}} r_i)\operatorname{sinc}\!\big(\frac{r - r_i}{\Delta R}\big)$ with $\Delta R = c_0 / (2B)$ and $\operatorname{sinc}(u) = \frac{\sin(\pi u)}{\pi u}$. To bound computational support while suppressing range sidelobes below $-35\;\mathrm{dB}$, `splat_echo_to_profile()` windows the sinc kernel over $|u| \le 3$ with a raised-cosine (Hann) taper:

$$h_{\mathrm{rg}}(u) = \operatorname{sinc}(u) \cdot \frac{1}{2}\left[1 + \cos\!\left(\frac{\pi}{3}\,\operatorname{clamp}(u, -3, 3)\right)\right], \qquad u = \frac{b\,\Delta r - r_i}{\Delta R}$$

where $\Delta r = R_{\max} / N_{\mathrm{bins}}$ is the range-profile bin spacing and the half-support spans $\lceil 3 \Delta R / \Delta r \rceil$ bins.

### 4.2 Coherent Time-Domain Backprojection (TDBP)

Given $N$ aperture positions $`\{\mathbf{p}_n\}_{n=1}^{N}`$ along a flight trajectory and their complex range-compressed profiles $`\{s_n(r)\}_{n=1}^{N}`$, **Time-Domain Backprojection** evaluates the exact matched-filter correlation over every reconstruction pixel $`\mathbf{x} = (x, y, z_{\mathrm{grid}})`$:

$$I(\mathbf{x}) = \frac{1}{N} \sum_{n=1}^{N} s_n\!\big(R_n(\mathbf{x})\big)\,\exp\!\big(+j k_{2\mathrm{w}} R_n(\mathbf{x})\big), \qquad R_n(\mathbf{x}) = \|\mathbf{x} - \mathbf{p}_n\|_2$$

where $s_n(R_n)$ is evaluated by sub-bin linear interpolation between adjacent range bins $\lfloor R_n / \Delta r \rfloor$ and $\lfloor R_n / \Delta r \rfloor + 1$.

**Why TDBP over Frequency-Domain SAR ($`\omega\text{-}k`$ / RDA / PFA)?**
- **Exact hyperbolic range migration**: Frequency-domain algorithms assume a strictly linear, constant-velocity flight track and require Stolt interpolation or secondary range compression. TDBP handles arbitrary 3D UAV trajectories, wide fractional bandwidths ($B / f_c > 50\%$, UWB), and wide integration angles without wavefront-curvature approximations.
- **Embarrassingly parallel**: Each output pixel/voxel is independent, scaling linearly across CPU cores (`std::jthread`) with contiguous L1/L2 cache reads over `range_profiles`.
- **Zero-cost progressive snapshots**: Partitioning the sum $\sum_{n=1}^{N}$ into $K$ cumulative sub-apertures updates a single complex accumulator `accum[idx]` in place, generating $K$-frame focusing animations (`snapshots`) with zero redundant pulse evaluations.

### 4.3 Cross-Range Resolution & Azimuth Nyquist Sampling

Consider a radar flying along $y \in [-L/2, +L/2]$ viewing a target at broadside range $R_0$. Expanding $R(y) = \sqrt{R_0^2 + (y - y_t)^2} \approx R_0 + \frac{(y - y_t)^2}{2 R_0}$ gives an instantaneous spatial azimuth frequency:

$$k_y(y) = \frac{\partial}{\partial y}\big(2 k R(y)\big) \approx \frac{2 k (y - y_t)}{R_0} = \frac{4\pi (y - y_t)}{\lambda R_0}$$

Over synthetic aperture $y \in [-L/2, +L/2]$, the spatial bandwidth is $\Delta k_y = \frac{2 k L}{R_0} = \frac{4\pi L}{\lambda R_0}$, yielding the **azimuth cross-range resolution**:

$$\Delta y_{\mathrm{az}} = \frac{2\pi}{\Delta k_y} = \frac{\lambda R_0}{2 L} = \frac{\lambda}{4 \sin(\Delta\theta / 2)}$$

To image a cross-range swath of width $W_y$ without azimuth grating-lobe aliasing, the pulse spacing $\Delta y_p = L / (N - 1)$ must satisfy the **spatial Nyquist criterion** $\Delta k_{y,\max} \cdot \Delta y_p \le 2\pi$:

$$\Delta y_p \le \frac{\lambda R_0}{2 W_y} \quad \Longleftrightarrow \quad W_{y,\mathrm{unamb}} = \frac{\lambda R_0}{2\,\Delta y_p}$$

![Progressive Synthetic Aperture Integration Strip](fig_sar_focusing_strip.png)

**Fig. 3** illustrates Eq. ($\Delta y_{\mathrm{az}} \propto 1/L$) empirically across `airfield_sar_demo`: at $N = 15$ ($L = 2\;\mathrm{m}$), targets smear along wide iso-range arcs; doubling the integrated aperture progressively collapses the azimuth point-spread function until all buildings, aircraft, vehicles, and runway edge lights resolve at $N = 360$ ($L = 48\;\mathrm{m}$).

### 4.4 Phase-Center Sliding vs. Fixed Surface Scatterer Sampling

A subtle but critical numerical artifact arises when applying angular Shooting-and-Bouncing-Rays directly to coherent SAR imaging of extended flat surfaces:

- **Angular SBR (`surface_scatterers == 0`)**: At pulse $n$, ray $(u, v)$ leaves $`\mathbf{p}_n`$ at a fixed angle relative to boresight and intersects a large flat facet (e.g., ground or roof) at $`\mathbf{q}_n`$. At pulse $n+1$, the *same* angular ray intersects the facet at a *shifted* coordinate $`\mathbf{q}_{n+1} \neq \mathbf{q}_n`$. Because the intersection point slides continuously across the surface, the phase history $`-k_{2\mathrm{w}}\|\mathbf{q}_n - \mathbf{p}_n\|`$ does not correspond to any fixed scatterer's hyperbola and fails to focus coherently.
- **Fixed-Phase-Center Surface Sampling (`surface_scatterers > 0`)**: Following established coherent ray-SAR methodologies (e.g., *RaySAR* / *CohRaS*), `sample_surface_scatterers()` builds an area-weighted cumulative distribution over `scene.triangles` and draws $M$ spatially fixed 3D scattering centers $`\{(\mathbf{q}_m, \hat{\mathbf{n}}_m, \varphi_m)\}_{m=1}^{M}`$ once before aperture synthesis, assigning each point an independent uniform micro-roughness phase $`\varphi_m \sim \mathcal{U}[0, 2\pi)`$. At each pulse $n$, `splat_scatterer_profile()` tests exact geometric visibility from $`\mathbf{p}_n`$ to $`\mathbf{q}_m`$ via `BVH::occluded()`, evaluates Fresnel TE reflectivity and incidence weighting, applies Sensitivity Time Control (STC, $\propto 1/\sqrt{R}$) for uniform radiometric swath balance, and splats the coherent echo.

![Airborne UWB Stripmap SAR vs Ground Truth](airfield_comparison.png)

### 4.5 SAR Radiometric & Geometric Phenomenology

**Fig. 4** (`airfield_sar_demo`: $40\;\mathrm{m} \times 40\;\mathrm{m}$ swath, $f_c = 2.0\;\mathrm{GHz}$, $B = 1.2\;\mathrm{GHz}$, $N = 360$ pulses, $M = 24\,000$ scatterers) reproduces five canonical physical signatures of real airborne SAR imagery:

1. **Geometric Radar Shadows**: Regions occluded from the side-looking radar behind the hangar, control tower, spherical fuel tanks, and trucks receive zero incident rays (`BVH::occluded() == true`), carving crisp dark down-range shadows proportional to structure height $h \tan\theta_{\mathrm{inc}}$.
2. **Specular Runway Darkening**: The smooth asphalt runway ($\alpha = 0.04$) reflects oblique incident energy away from the monostatic receiver, appearing as a dark strip flanked by 18 high-RCS metallic edge-marker lights.
3. **Dihedral Ground-Wall Bright Lines**: Vertical building and vehicle walls facing $-x$ intersect the ground plane at $90^\circ$, forming corner retro-reflectors whose double-bounce path length equals the corner's slant range and concentrates intense linear returns along leading edges.
4. **Foreshortening & Layover**: Because 2D Backprojection projects slant-range spheres onto the horizontal $z = 0$ plane, an elevated scatterer at $(x_0, y_0, h)$ maps to ground range $x_{\mathrm{proj}} = \sqrt{(x_0 - x_a)^2 + (h - z_a)^2}$—displacing tall structures (such as the control tower cab at $h = 5.6\;\mathrm{m}$) *toward* the radar ($\Delta x \approx -h \cot\theta_{\mathrm{inc}}$).
5. **Fully Developed Rayleigh Speckle**: Coherent summation of multiple sub-resolution scatterers with random micro-relief phases $\varphi_m \in [0, 2\pi)$ inside a resolution cell yields complex Gaussian field statistics $\mathcal{CN}(0, \sigma^2)$ and Rayleigh-distributed amplitude envelopes, producing the characteristic granular texture across the grass terrain.

### 4.6 Polarimetric Pauli RGB Decomposition & External Mesh Scans

Full-polarimetric SAR measures the complex $2 \times 2$ Sinclair scattering matrix $\mathbf{S}$ in the Backscatter Alignment (BSA) convention (with monostatic reciprocity $S_{HV} = S_{VH}$). Projecting $\mathbf{S}$ onto the orthonormal **Pauli spin basis** separates physical scattering mechanisms into an RGB composite (`simulate_polsar_backprojection()`, `write_pauli_ppm()`):

$$k_R = \frac{|S_{HH} - S_{VV}|}{\sqrt{2}} \;\;(\text{even-bounce dihedral}), \qquad k_G = \sqrt{2}\,|S_{HV}| \;\;(\text{cross-pol / volume}), \qquad k_B = \frac{|S_{HH} + S_{VV}|}{\sqrt{2}} \;\;(\text{odd-bounce surface})$$

In `write_pauli_ppm()`, all three Pauli channels are normalized against a **shared global peak** so relative polarimetric power ratios remain physically faithful: rough grass terrain (Bragg/SPM) and flat roofs render **Blue**, vertical wall-ground dihedrals render **Red**, oblique depolarizing edges render **Green**, and smooth runways/radar shadows remain **Black** (**Fig. 5(a)**).

![Polarimetric Pauli RGB SAR and 24 GHz UAV Rotor Micro-Doppler](fig_polsar_microdoppler.png)

Using `Scene::load_obj()`, the same TDBP engine scans arbitrary external Wavefront `.obj` meshes (quads/n-gons, `v/vt/vn`, negative indices) at high triangle counts—for example, the 69,451-triangle Stanford Bunny builds an 8-bin SAH BVH in `40.1 ms` and focuses a 300-pulse coherent UWB SAR image in `597.9 ms` (**Fig. 6**).

![Wavefront .obj Mesh SAR Scans](fig_obj_sar_gallery.png)

---

## 5. 3D Volumetric SAR Tomography

### 5.1 Elevation Ambiguity of 1D Apertures & Cylindrical Iso-Range Shells

A 1D linear trajectory along the $y$-axis measures slant range $R(y_a) = \sqrt{(x - x_a)^2 + (y - y_a)^2 + (z - z_a)^2}$. Notice that $x$ and $z$ enter *only* through the transverse radial distance $\rho = \sqrt{(x - x_a)^2 + (z - z_a)^2}$. Consequently, all points lying on a cylinder of radius $\rho$ coaxial with the flight line produce **identical** phase histories across every pulse—causing 2D SAR layover and preventing height separation.

### 5.2 2D Planar Synthetic Apertures & 3D Voxel Backprojection

Scanning a **2D planar synthetic aperture** $`\mathbf{p}_{j,k} = (x_a, y_j, z_k)`$ of span $L_y \times L_z$ (`Sar3DConfig`, $`N_p = N_{ay} N_{az}`$) breaks cylindrical symmetry by varying $z_k$, yielding full 3D voxel localization via Volumetric TDBP (`simulate_sar_3d_backprojection()`):

$$I(x, y, z) = \frac{1}{N_{ay} N_{az}} \sum_{k=1}^{N_{az}} \sum_{j=1}^{N_{ay}} s_{j,k}\!\big(R_{j,k}(x,y,z)\big)\,\exp\!\big(+j k_{2\mathrm{w}} R_{j,k}(x,y,z)\big)$$

with 3D spatial resolution cells:

$$\Delta x = \frac{c_0}{2 B}, \qquad \Delta y \approx \frac{\lambda R_0}{2 L_y}, \qquad \Delta z \approx \frac{\lambda R_0}{2 L_z}$$

![3D Volumetric SAR Tomography Orthogonal MIPs](fig_sar3d_tomography.png)

**Fig. 5** demonstrates 3D Volumetric SAR reconstruction (`sar3d_demo`: $22 \times 18$ aperture, $64 \times 64 \times 48$ voxel grid, $f_c = 1.5\;\mathrm{GHz}$, $B = 1.5\;\mathrm{GHz}$): the orthogonal XY, XZ, and YZ Maximum Intensity Projections cleanly separate the low target ($z = 1.0\;\mathrm{m}$), the elevated drone ($z = 5.2\;\mathrm{m}$), and the continuous $4\;\mathrm{m}$ vertical metallic tower ($z \in [0.5, 4.5]\;\mathrm{m}$), exporting thresholded voxels directly to an ASCII `.ply` point cloud.

---

## 6. Equation-to-Code Traceability Matrix

| Physical Model / Algorithm | Section | Source File & Function | Validation Test (`tests/test_physics.cpp`) |
| :--- | :---: | :--- | :--- |
| Möller–Trumbore & 8-bin SAH BVH | — | `src/bvh.cpp` (`intersect_triangle`, `BVH::intersect`, `BVH::occluded`) | `test_bvh_parity`, `test_occlusion_multibounce_and_edge_cases` |
| Friis path loss & 1-way coherent phasor | §2.1–2.2 | `src/rf_physics.cpp` (`friis_power_ratio`, `coherent_field_1way`) | `test_friis_and_two_ray` ($3.02 \times 10^{-7}$ rel. error) |
| Complex TE/TM Fresnel & Bragg/SPM scattering | §2.3 | `src/rf_physics.cpp` (`fresnel_te`, `fresnel_tm`, `bragg_hh`, `bragg_vv`) | `test_friis_and_two_ray`, `test_obj_cfar_polsar_and_micro_doppler` |
| Multi-bounce SBR, NEE & bistatic Doppler | §2.4–2.5 | `src/rf_physics.cpp` (`trace_radar_echoes`) | `test_fmcw_range_doppler`, `test_occlusion_multibounce_and_edge_cases` |
| Coherent FMCW I/Q beat synthesis (`double` phase) | §3.1–3.3 | `src/fmcw.cpp` (`synthesize_fmcw_iq`) | `test_fmcw_range_doppler` |
| 2D Hann Range-Doppler FFT, CA-CFAR & STFT | §3.4–3.5 | `src/fmcw.cpp` (`process_range_doppler`, `detect_rd_cfar`, `compute_micro_doppler_stft`) | `test_fmcw_range_doppler`, `test_obj_cfar_polsar_and_micro_doppler` |
| Hann-tapered sinc range splatting | §4.1 | `src/sar.cpp` (`splat_echo_to_profile`) | `test_sar_backprojection`, `test_sar_3d_volumetric` |
| 2D Stripmap TDBP, PolSAR Pauli RGB & `.obj` loader | §4.2–4.6 | `src/sar.cpp` (`simulate_sar_backprojection`, `simulate_polsar_backprojection`), `src/geometry.cpp` (`load_obj`) | `test_sar_backprojection`, `test_box_normals_and_scatterer_sar`, `test_obj_cfar_polsar_and_micro_doppler` |
| Fixed-phase-center surface sampling + BVH shadows | §4.4–4.5 | `src/sar.cpp` (`sample_surface_scatterers`, `splat_scatterer_profile`) | `test_box_normals_and_scatterer_sar` |
| 3D Volumetric TDBP, MIPs & `.ply` export | §5.2 | `src/sar.cpp` (`simulate_sar_3d_backprojection`), `src/image.cpp` | `test_sar_3d_volumetric`, `test_ppm_and_ply_export` |

---

## 7. References

1. M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
2. I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture Radar Data: Algorithms and Implementation*, Artech House, 2005.
3. M. Soumekh, *Synthetic Aperture Radar Signal Processing with MATLAB Algorithms*, Wiley-Interscience, 1999.
4. C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012.
5. H. Ling, R.-C. Chou, and S.-W. Lee, "Shooting and bouncing rays: calculating the RCS of an arbitrarily shaped cavity," *IEEE Transactions on Antennas and Propagation*, vol. 37, no. 2, pp. 194–205, Feb. 1989.
6. S. Auer, R. Bamler, and P. Reinartz, "RaySAR — 3D SAR simulator: now open source," in *Proc. IEEE IGARSS*, 2016, pp. 6730–6733.
7. T. Möller and B. Trumbore, "Fast, minimum storage ray-triangle intersection," *Journal of Graphics Tools*, vol. 2, no. 1, pp. 21–28, 1997.
8. I. Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies," in *Proc. IEEE Symposium on Interactive Ray Tracing*, 2007, pp. 33–40.
