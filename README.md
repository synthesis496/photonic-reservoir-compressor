# Photonic Reservoir Compressor

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.x](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24862044-blue.svg)](https://doi.org/10.5281/zenodo.24862044)
[![Status: Research Prototype](https://img.shields.io/badge/Status-Research%20Prototype-orange.svg)](https://github.com/synthesis496/photonic-reservoir-compressor)

**Hybrid silicon-nitride photonic reservoir computing and 12-bit rANS entropy coding for ultrafast, lossless sensor-data compression.**

---

## Executive Summary & The Bottleneck Solved

High-speed GHz sensor and telemetry streams produce data faster than electronic acquisition, memory, and compression stages can economically process it. Conventional digital predictors introduce clock-frequency limits, off-chip data movement, and increasingly severe power and thermal constraints.

This repository presents a hybrid compression pipeline that:

1. Performs fixed nonlinear feature extraction in a passive **SiN microring photonic reservoir**.
2. Captures reservoir states with **Germanium photodetectors** and an 8-bit ADC readout.
3. Uses a trainable **ridge-regression predictor** to generate residual deltas.
4. Encodes residual symbols with a **12-bit rANS** entropy coder.
5. Supports a **progressive `L2R1` bitstream**: an immediate lossy preview followed by an exact lossless enhancement layer.

The benchmark architecture provides **100% lossless recovery** after full layered reconstruction while using the optical domain to perform the principal high-speed nonlinear mixing operation.

## Key Innovations & Highlights

- **Ultra-low estimated energy:** `0.00046 pJ/bit`, approximately **38× more efficient** than the `0.01760 pJ/bit` Digital ESN benchmark.
- **Hardware-realistic impairment resilience:** Includes thermal-resonance drift, approximately **35 dB Ge photodetector noise**, and **8-bit ADC quantization**.
- **Lossless residual compression:** A ridge readout predicts delta symbols; rANS stores the exact residual representation.
- **`L2R1` Progressive Bitstream:**
  - **10.375×** low-latency lossy preview compression.
  - **20.21 dB** preview PSNR with `0.03809` preview MSE.
  - **3.712×** full-stream compression.
  - Exact reconstruction verified with `Lossless_Verified = True`.
- **Chronological validation:** Ridge hyperparameters are selected on an initial 80% training segment and validated on the held-out 20% segment.
- **Deterministic benchmark coverage:** Hardware sweeps, nonlinear RF-channel testing, baseline comparisons, and 300-DPI visualization.

## System Architecture

```text
┌────────────────┐
│ Analog Input   │
└───────┬────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│ Parallel-Bus SiN Microring Reservoir          │
│                                                │
│  [Ring 1] [Ring 2] ... [Ring N]                │
│      │       │            │                    │
│      └────── Common Bus ──┘                    │
│                                                │
│  Fixed nonlinear optical feature extraction    │
└───────────────────┬───────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────┐
│ Ge Photodetectors + 8-bit ADC                 │
│ real(a) | imag(a) | |a|² feature vector       │
└───────────────────┬───────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────┐
│ Ridge Readout Predictor                        │
│ chronological ridge selection and δ prediction │
└───────────────────┬───────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────┐
│ Residual Delta                                 │
│ Δtrue - Δpredicted                             │
└───────────────────┬───────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────┐
│ 12-bit rANS Entropy Coder                      │
│ residual zigzag coding + 4096-M slot model     │
└───────────────────┬───────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────┐
│ L2R1 Bitstream                                 │
│ [Header + Anchor] [Coarse Preview] [Enhancement]│
└───────────────────────────────────────────────┘
```

## Physical Model & Entropy-Coding Details

### Parallel-Bus SiN Reservoir

The implementation uses a **parallel waveguide bus**, not a cascaded series of microrings. Each SiN microring independently couples to the common optical bus, avoiding the cumulative insertion-loss growth associated with serial ring chains.

The reservoir node count $N$ is parameterized as `16, 32, 64, 128, 256`. Silicon nitride is selected over silicon because it has:

- Low two-photon absorption.
- Lower propagation loss.
- Manageable thermal drift.
- Negligible nonlinear absorption in the simulation's operating regime.

### CMT Dynamics

Each node follows coupled-mode dynamics:

$$
\frac{da_i}{dt}
=
-\frac{a_i}{\tau_i}
+i\delta_i a_i
+i\gamma_i |a_i|^2 a_i
+i\sum_{j\in\mathcal{N}(i)}J_{ij}a_j
+\sqrt{\kappa_i}\,u(t)
$$

The Python CMT prototype uses a linewidth-scaled quality factor:

- $Q = 10^5$
- $\mathrm{TAU} = Q\lambda/(2\pi c)$
- Default integration timestep: `2 ps`
- Default coupling: `5 GHz`
- Default FSR: `300 GHz`
- Default detuning distribution: uniformly distributed offsets over $\pm\mathrm{FSR}/2$, with bounded random perturbation
- Hardware-realistic detuning noise: `0.02 / τ`

The simulation uses $N$ independent node amplitudes rather than a nearest-neighbor microring network.

### Loss and Pump Compensation

Each node receives a bus-dependent drive term incorporating node loss and pump compensation:

$$
A_i =
\sqrt{\kappa_i}\,
10^{-\alpha i/20}\,
10^{+\alpha_{\mathrm{comp}}/20}
 e^{i\phi_i}
$$

where:

- $\alpha = 0.1$ dB/node
- cumulative uncompensated loss is `loss_db_per_node × (N−1)`
- compensation is capped at **6 dB**
- the compensation is distributed across reservoir nodes

The simulation therefore limits pump compensation rather than assuming unbounded optical amplification.

### Reservoir Feature Vector

At each sample, the readout obtains:

$$
\mathbf{x}_t =
[
\operatorname{Re}(\mathbf{a}_t),
\operatorname{Im}(\mathbf{a}_t),
|\mathbf{a}_t|^2
]
$$

This produces `3N` features per input sample.

### Chronological Ridge Readout

Ridge regression is applied to first-order delta prediction:

$$
\Delta y_t = y_t-y_{t-1}
$$

The hyperparameter $\lambda$ is selected from:

```text
[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
```

Validation is strictly chronological:

1. Normalize using the first 80% of the training sequence.
2. Select $\lambda$ using validation on the held-out 20% segment.
3. Refit on the complete chronological training sequence.
4. Evaluate on the test sequence.

This avoids training/validation shuffling and preserves temporal causality.

### 12-bit rANS Entropy Coding

The entropy coder uses:

- 12-bit probability precision: `4096` slots
- Zigzag encoding for signed int16 values
- Escape symbol `255` for values outside the direct 0–254 token range
- A packed frequency table
- A 4-byte rANS state followed by emitted bytes
- Escape payload values in unsigned 16-bit big-endian representation
- Exact synchronization and table-sum validation during decoding

Because the enhancement residual is encoded separately, the complete stream remains mathematically reversible.

### `L2R1` Progressive Encoding

The fine residual is decomposed into:

$$
r_{\mathrm{fine}} = r-r_{\mathrm{coarse}}
$$

where:

- `coarse = 4 × round(fine / 4)`
- `enhancement = fine - coarse`

The base stream reconstructs a preview. The enhancement stream restores the complete residual. If both layers are decoded and the resulting symbols match the target exactly, the archive is lossless.

## Benchmark Results & Trade-off Analysis

The benchmark uses the deterministic 4000-step Mackey–Glass series:

- $\tau=17$
- $\beta=0.2$
- $\gamma=0.1$
- $n=10$
- Sensor noise $\sigma=0.002$
- `leak=0.1`
- `input_scale=0.05`
- `q_step=0.005`

### Compression Benchmark

| Model / Architecture | N | Test MSE | Compression Ratio | Est. Energy (pJ/bit) | Lossless Verified |
|:---|---:|---:|---:|---:|:---:|
| **Raw + 12-bit rANS** | — | — | 1.000x | 0.00000 | True |
| **Delta + 12-bit rANS** | — | 0.005086 | 2.076x | 0.00000 | True |
| **Zstandard (direct 16-bit)** | — | — | **1.471x** | 2,720 B |
| **LZ4 Frame (direct 16-bit)** | — | — | **1.046x** | 3,823 B |
| **Linear AR(8) + 12-bit rANS** | 8 | 0.000074 | 4.347x | 0.00003 | True |
| **Digital ESN (tanh) + 12-bit rANS** | 64 | 0.000467 | 4.512x | 0.01760 | True |
| **Ideal Photonic Reservoir** | 16 | 0.000345 | 4.088x | 0.00046 | True |
| **Ideal Photonic Reservoir** | 32 | 0.000328 | 4.083x | 0.00046 | True |
| **Ideal Photonic Reservoir** | 64 | 0.000317 | **4.098x** | **0.00046** | True |
| **Ideal Photonic Reservoir** | 128 | 0.000305 | 4.088x | 0.00046 | True |
| **Ideal Photonic Reservoir** | 256 | 0.000290 | 4.069x | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 16 | 0.000208 | 3.799x | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 32 | 0.000157 | 3.993x | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 64 | 0.000174 | **4.002x** | **0.00046** | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 128 | 0.000217 | 3.943x | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 256 | 0.000213 | 3.794x | 0.00046 | True |

### Progressive Layered Bitstream

| Bitstream Stage | Size (Bytes) | Compression Ratio | Preview Quality (PSNR / MSE) | Lossless Verified |
|:---|---:|---:|:---|:---:|
| **Raw Uncompressed (`rANS` baseline)** | 3,434 | 1.000x | — | — |
| **Base Layer Only (Lossy Preview)** | **331** | **10.375x** | **20.21 dB** (MSE: `0.03809`) | Lossy Preview |
| **Base + Enhancement (Full Stream)** | **925** (`331 + 594`) | **3.712x** | Exact Reconstruction | **True** |

![Photonic Reservoir Compression Benchmark](./benchmark_plots.png)

### Speed/Latency vs. Compression Trade-off

On this deterministic low-rate synthetic benchmark, `Linear AR(8)` achieves a competitive `4.347x` compression ratio, and the Digital ESN reaches `4.512x`. These baselines are therefore slightly better compression codecs on the tested Mackey–Glass representation.

The architectural distinction is not purely compression efficiency:

- The photonic core operates as an **1–10 GBaud optical feature extractor** with sub-nanosecond-scale physical reservoir dynamics.
- Digital electronic predictors incur clock-cycle, memory, ADC, and thermal penalties before entropy coding.
- The benchmark's `0.00046 pJ/bit` energy estimate reflects the photonic feature-processing path, while the Digital ESN benchmark requires `0.01760 pJ/bit`.
- The result represents a **speed, latency, energy, and bandwidth trade-off**: the photonic system targets GHz sensors and optical front ends where processing speed and electronics bottlenecks dominate, rather than low-rate offline compression alone.

The lossless guarantee applies to the residual-enhancement representation. It does not claim perfect reconstruction of a lossy preview layer.

## Target Applications

- **6G/RF high-speed telemetry:** Real-time compression at the interface between high-bandwidth RF and optical/electronic infrastructure.
- **Aerospace and satellite edge compression:** Data reduction before constrained downlink transmission.
- **High-speed scientific instrumentation:** Ultrafast spectroscopy, sensor arrays, and laboratory signal acquisition.
- **Medical instrumentation:** High-rate imaging and diagnostic signal streams requiring edge reduction.
- **Optical interconnects:** Inline compression for 100G/400G and future multi-Tbps optical links.
- **Edge sensor networks:** Optical feature extraction before digital conversion and network transfer.

## Quick Start

```bash
git clone https://github.com/synthesis496/photonic-reservoir-compressor.git
cd photonic-reservoir-compressor
python3 -m pip install -r requirements.txt
python3 sim_reservoir.py
```

The benchmark prints:

- Mackey–Glass predictor and compression results
- Progressive `L2R1` bitstream measurements
- Nonlinear telecom/RF channel comparisons
- Lossless-verification outcomes
- A 300-DPI `benchmark_plots.png`

## Repository Structure

```text
photonic-reservoir-compressor/
├── ARCHITECTURE.md          # Physical framework, CMT model, topology, and subsystem specification
├── sim_reservoir.py         # CMT reservoir, ridge readout, rANS coder, L2R1 format, and benchmarks
├── benchmark_plots.png      # 300-DPI benchmark visualization
├── results.txt              # Benchmark-output artifact
├── requirements.txt         # Python dependencies
├── LICENSE                  # GNU Affero General Public License v3.0
└── .github/workflows/
    └── benchmark.yml        # Automated benchmark execution
```

## Citation

### Zenodo / Software Citation

**Chutiphong. (2026).** *synthesis496/photonic-reservoir-compressor: v1.2.0 — Hardware-Realistic Impairments, Electronic Baselines & L2R1 Progressive Bitstream* (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24862044

### BibTeX

```bibtex
@software{chutiphong2026_photonic_reservoir_compressor,
  author       = {Chutiphong},
  title        = {synthesis496/photonic-reservoir-compressor:
                  v1.2.0 - Hardware-Realistic Impairments,
                  Electronic Baselines & L2R1 Progressive Bitstream},
  year         = {2026},
  month        = {12},
  version      = {v1.2.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24862044},
  url          = {https://doi.org/10.5281/zenodo.24862044}
}
```

### APA

Chutiphong. (2026). *synthesis496/photonic-reservoir-compressor: v1.2.0 — Hardware-Realistic Impairments, Electronic Baselines & L2R1 Progressive Bitstream* (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24862044
