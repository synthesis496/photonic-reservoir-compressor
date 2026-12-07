# Photonic Reservoir Compressor — Hardware-Realistic Impairments, Industrial Codecs, 64-QAM RF & End-to-End Energy Budget

[![Version: v2.1.0](https://img.shields.io/badge/Version-v2.1.0-blue.svg)](https://github.com/synthesis496/photonic-reservoir-compressor)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.x](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24890966-blue.svg)](https://doi.org/10.5281/zenodo.24890966)
[![Status: Research Prototype](https://img.shields.io/badge/Status-Research%20Prototype-orange.svg)](https://github.com/synthesis496/photonic-reservoir-compressor)

**Hybrid silicon-nitride photonic reservoir computing and 12-bit rANS entropy coding for ultrafast, lossless sensor-data compression.**

---

## Executive Summary & The Bottleneck Solved

High-speed GHz sensor and telemetry streams produce data faster than electronic acquisition, memory, and compression stages can economically process it. Conventional digital predictors introduce clock-cycle, ADC, memory, and thermal penalties, while conventional codecs may not exploit the nonlinear structure of bursty telemetry.

This repository presents a hybrid compression pipeline that:

1. Performs fixed nonlinear feature extraction in a passive **SiN microring photonic reservoir**.
2. Captures reservoir states with **Germanium photodetectors** and an 8-bit ADC readout.
3. Uses a trainable **ridge-regression predictor** to generate residual deltas.
4. Encodes residual symbols with a **12-bit rANS** entropy coder.
5. Supports a **progressive `L2R1` bitstream**: an immediate lossy preview followed by an exact lossless enhancement layer.

The benchmark architecture provides **100% lossless recovery** after full layered reconstruction while using the optical domain to perform the principal high-speed nonlinear mixing operation.

## Key Innovations & Highlights — v2.1.0

- **Real-world high-speed burst telemetry superiority:** `L2R1` and hardware-photonic prediction outperform Zstd, LZ4, Linear AR(8), and Digital ESN on the 4,800-step training / 1,200-step held-out burst-telemetry benchmark.
- **All-Optical Single-ADC Readout:** Reduces the illustrative pipeline energy by **150.6×**, from **3,236.17 pJ/bit** in the coherent 192-ADC architecture to **21.49 pJ/bit** with all-optical weighting and one ADC.
- **Monte Carlo 100-chip nanofabrication yield:** In-situ per-chip ridge calibration achieves **88.0% yield** versus Zstd and AR(8); **100/100 chips** remain lossless-verified and calibrated chips beat Zstd without active micro-heaters.
- **Standalone CPU/Edge deployment:** The zero-dependency `L2R1Codec` module (NumPy plus the Python standard library) requires no photonic simulator for immediate encoding and decoding on 1-D sensor arrays.
- **Hardware-realistic impairment resilience:** Includes thermal-resonance drift, approximately **35 dB Ge photodetector noise**, and **8-bit ADC quantization**.
- **Lossless residual compression:** A ridge readout predicts delta symbols; rANS stores the exact residual representation.
- **`L2R1` Progressive Bitstream:**
  - **10.375×** low-latency lossy preview compression.
  - **20.21 dB** preview PSNR with `0.03809` preview MSE.
  - **3.712×** full-stream compression.
  - Exact reconstruction verified with `Lossless_Verified = True`.
- **Chronological validation:** Ridge hyperparameters are selected on an initial 80% training segment and validated on the held-out 20% segment.
- **Deterministic benchmark coverage:** Hardware sweeps, nonlinear RF-channel testing, baseline comparisons, Monte Carlo yield analysis, and 300-DPI visualization.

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

The implementation uses a **parallel waveguide bus**, not a cascaded series of microrings. Each SiN microring independently couples to the common optical bus, avoiding the cumulative insertion-loss accumulation of cascaded-ring architectures.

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

### Standalone `L2R1Codec` for Python / Edge

`l2r1_codec.py` provides a zero-dependency (Python stdlib + NumPy) progressive lossless compressor for 1-D sensor and telemetry arrays, featuring bit-exact integer arithmetic across platforms:

```python
import numpy as np
from l2r1_codec import L2R1Codec

# Example 1-D sensor stream
sensor_samples = np.sin(np.linspace(0, 8 * np.pi, 1200))

# Automatically selects the smallest encoded packet among:
# "none", "delta", "ar8", and 2nd-order nonlinear "volterra"
packet = L2R1Codec.encode(
    sensor_samples,
    q_step=0.005,
    coarse_step=4,
    predictor="auto",
)

# 1. Fast coarse preview (base layer only)
preview = L2R1Codec.decode_preview(packet)

# 2. Bit-exact lossless reconstruction (base + enhancement layers)
recovered = L2R1Codec.decode_full(packet)
```

#### Predictor Modes & Standalone Demo Benchmark (`12-bit rANS`)

| Predictor | Description | Preview PSNR (dB) | Preview Ratio | Full Lossless Ratio | Packet Bytes | Verified |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`none`** | Direct delta-free symbol coding | 22.08 | 16.73x | 9.78x | 982 | `True` |
| **`delta`** | First-order difference predictor (0 weight overhead) | 28.72 | 27.83x | 12.77x | 752 | `True` |
| **`ar8`** | 8-tap linear autoregressive predictor (9 weights) | 9.90 | 3.97x | 3.32x | 2,890 | `True` |
| **`volterra`** | 2nd-order nonlinear polynomial AR predictor (15 weights) | 24.23 | **37.65x** | 12.21x | 786 | `True` |
| **`auto`** | Automatic minimum-packet selector across all modes | **28.72** | 27.83x | **12.77x** | **752** | `True` |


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

### 1. Synthetic Baselines

#### Mackey–Glass Benchmark

The benchmark uses the deterministic 4000-step Mackey–Glass series:

- $\tau=17$
- $\beta=0.2$
- $\gamma=0.1$
- $n=10$
- Sensor noise $\sigma=0.002$
- `leak=0.1`
- `input_scale=0.05`
- `q_step=0.005`

| Model / Architecture | N | Test MSE | Compression Ratio | Encoded / Residual Bytes | Est. Energy (pJ/bit) | Lossless Verified |
|:---|---:|---:|---:|---:|---:|:---:|
| **Raw + 12-bit rANS** | — | — | 1.000x | 3,434 | 0.00000 | True |
| **Delta + 12-bit rANS** | — | 0.005086 | 2.076x | 1,654 | 0.00000 | True |
| **Zstandard + 12-bit symbols** | — | — | **1.471x** | **2,720** | — | — |
| **LZ4 + 12-bit symbols** | — | — | **1.046x** | **3,823** | — | — |
| **Linear AR(8) + 12-bit rANS** | 8 | 0.0000838 | 4.347x | 790 | 0.00003 | True |
| **Digital ESN (tanh) + 12-bit rANS** | 64 | 0.0007492 | 4.386x | 783 | 0.01760 | True |
| **Ideal Photonic Reservoir** | 16 | 0.0003279 | 4.088x | 840 | 0.00046 | True |
| **Ideal Photonic Reservoir** | 32 | 0.0003078 | 4.122x | 833 | 0.00046 | True |
| **Ideal Photonic Reservoir** | 64 | 0.0002918 | 4.078x | 842 | 0.00046 | True |
| **Ideal Photonic Reservoir** | 128 | 0.0002912 | 4.021x | 854 | 0.00046 | True |
| **Ideal Photonic Reservoir** | 256 | 0.0002907 | 4.031x | 852 | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 16 | 0.0001710 | 3.938x | 872 | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 32 | 0.0001649 | 4.078x | 842 | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 64 | 0.0001830 | 3.988x | 861 | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 128 | 0.0001557 | 3.984x | 862 | 0.00046 | True |
| **Hardware-Realistic Photonic (8-bit ADC + Noise)** | 256 | 0.0001589 | 3.828x | 897 | 0.00046 | True |

#### Progressive Layered Bitstream

| Bitstream Stage | Size (Bytes) | Compression Ratio | Preview Quality (PSNR / MSE) | Lossless Verified |
|:---|---:|---:|:---|:---:|
| **Raw Uncompressed (`rANS` baseline)** | 3,434 | 1.000x | — | — |
| **Base Layer Only (Lossy Preview)** | **331** | **10.375x** | **20.21 dB** (MSE: `0.03809`) | Lossy Preview |
| **Base + Enhancement (Full Stream)** | **925** (`331 + 594`) | **3.712x** | Exact Reconstruction | **True** |

![Photonic Reservoir Compression Benchmark](./benchmark_plots.png)

#### Speed/Latency vs. Compression Trade-off

On this deterministic low-rate synthetic benchmark, `Linear AR(8)` achieves a competitive `4.347x` compression ratio, and the Digital ESN reaches `4.386x`. These baselines provide useful comparisons against the photonic architecture.

The architectural distinction is not purely compression efficiency:

- The photonic core operates as an **1–10 GBaud optical feature extractor** with sub-nanosecond-scale physical reservoir dynamics.
- Digital electronic predictors incur clock-cycle, memory, ADC, and thermal penalties before entropy coding.
- The benchmark's `0.00046 pJ/bit` energy estimate reflects the photonic feature-processing path, while the Digital ESN benchmark requires `0.01760 pJ/bit`.
- The result represents a **speed, latency, energy, and bandwidth trade-off**: the photonic system targets GHz sensors and optical front ends where processing speed and electronics bottlenecks dominate.

The lossless guarantee applies to the residual-enhancement representation. It does not claim perfect reconstruction of a lossy preview layer.

#### 64-QAM RF Channel Benchmark

The oversampled **64-QAM / root-raised-cosine (RRC)** channel benchmark includes **Saleh/Rapp nonlinear amplifier effects and multipath**. Results are reported on the held-out test data:

| Predictor | Test MSE | Compression Ratio | Residual Bytes |
|:---|---:|---:|---:|
| **Linear AR(8) + rANS** | **0.000612** | **2.571x** | 928 |
| **Hardware-Realistic Photonic N=64 + rANS** | **0.000773** | **2.457x** | 971 |

#### Illustrative System Energy Budget

At **10 GBaud**, uncoded 64-QAM carries **60 Gbit/s** gross. These are budget assumptions, not measured hardware results.

| Energy-budget item | Estimate (pJ/bit) |
|:---|---:|
| Photonic reservoir core | **0.00046** |
| Full optical-electronic pipeline (Laser, Modulator, Ge PD/TIA, 8-bit ADC, and 12-bit rANS) | **21.00** |
| CPU Zstandard baseline | **83.33** |

The full-pipeline estimate sums the assumed laser wall-plug, modulator, Ge photodetector/TIA, ADC, and rANS backend costs in `results.txt`.

### 2. Real-world High-speed Telemetry Benchmark

To evaluate performance on non-stationary signals with burst noise and outliers (4,800 train / 1,200 chronological test split), `telemetry_benchmark.py` compares standard compressors against predictor-enhanced residual codecs.

| Method | Test MSE | Compression Ratio | Encoded Bytes | Escape Symbols | Lossless Verified |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw + 12-bit rANS | — | 1.0000x | 2,792 | 814 | `True` |
| Delta + 12-bit rANS | 0.011627 | 1.5477x | 1,804 | 22 | `True` |
| Zstandard | — | 1.5502x | 1,801 | 814 | `True` |
| LZ4 | — | 1.1721x | 2,382 | 814 | `True` |
| Linear AR(8) + 12-bit rANS | 0.009574 | 1.6223x | 1,721 | 15 | `True` |
| Digital ESN (N=64) + 12-bit rANS | 0.007713 | 1.7461x | 1,599 | 18 | `True` |
| **Hardware Photonic (N=64, 8-bit ADC + noise)** | **0.005770** | **1.8177x** | **1,536** | **18** | **`True`** |
| **L2R1 Progressive (Full Layers)** | **0.002268** | **2.1216x** | **1,316** | **18** | **`True`** |

![Real-world High-speed Telemetry Benchmark](telemetry_comparison.png)

### 3. All-Optical Single-ADC Readout Benchmark

To resolve the electronic ADC power bottleneck (where 192 parallel 10 GS/s ADCs consume >3,200 pJ/bit), `optical_readout_benchmark.py` evaluates **All-Optical Weighting** (applying 6-bit quantized optical weights directly to reservoir features) against coherent and direct-detection multi-ADC readouts.

| Dataset | Readout Architecture | ADC Channels | Test MSE | 12-bit rANS Ratio | Encoded Bytes | Total Pipeline Energy (pJ/bit) | Lossless Verified |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mackey-Glass** | Coherent Multi-ADC | 192 | 0.000175 | 3.4826x | 1,235 | 3,236.17 | `True` |
| **Mackey-Glass** | Direct-Detection Multi-ADC | 64 | 0.005090 | 1.9039x | 2,259 | 1,081.50 | `True` |
| **Mackey-Glass** | **All-Optical Weighting + Single-ADC** | **1** | **0.003128** | **2.1955x** | **1,959** | **21.49** | **`True`** |
| **Real-world Burst Telemetry** | Coherent Multi-ADC | 192 | 0.005770 | 1.8177x | 1,536 | 3,236.17 | `True` |
| **Real-world Burst Telemetry** | Direct-Detection Multi-ADC | 64 | 0.011627 | 1.5477x | 1,804 | 1,081.50 | `True` |
| **Real-world Burst Telemetry** | **All-Optical Weighting + Single-ADC** | **1** | **0.011770** | **1.5563x** | **1,794** | **21.49** | **`True`** |

![All-Optical Single-ADC Readout Benchmark](optical_readout_comparison.png)

### 4. Monte Carlo 100-Chip Fabrication Yield Benchmark

To evaluate resilience against real-world nanofabrication process variations (wafer-scale resonance detuning up to `0.05 FSR`, `±10%` coupling variation, and `0.05–0.20 dB/node` propagation loss), `fabrication_yield_benchmark.py` compares fixed nominal weights against in-situ calibrated ridge models across 100 independent Monte Carlo chips.

| Calibration Mode | Metric | Mean | Std | Min | Max | P5 | P95 | Yield % (vs. Zstd & AR8) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated (Fixed Nominal Weights)** | Test MSE | 0.262247 | 0.241652 | 0.014128 | 1.217987 | 0.036294 | 0.783182 | **0.0%** |
| **Uncalibrated (Fixed Nominal Weights)** | Compression Ratio | 1.0721x | 0.1001x | 1.0022x | 1.5240x | 1.0133x | 1.2322x | **0.0%** |
| **In-Situ Calibrated (Per-Chip Ridge)** | Test MSE | **0.009204** | 0.000943 | 0.007566 | 0.012374 | 0.007874 | 0.010716 | **88.0%** |
| **In-Situ Calibrated (Per-Chip Ridge)** | Compression Ratio | **1.6594x** | 0.0293x | **1.5927x** | **1.7256x** | 1.6074x | 1.7056x | **88.0%** |
| **All 100 Chips (Both Modes)** | Lossless Verified | **100/100** | — | — | — | — | — | **`True`** |

*(Note: 100/100 calibrated chips outperform Zstandard `1.5502x`, and 88.0% outperform both Zstandard and Linear AR(8) `1.6223x` without requiring active thermal micro-heaters.)*

![Monte Carlo 100-Chip Fabrication Yield](fabrication_yield.png)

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

### Standalone `L2R1Codec` for Python / Edge

`l2r1_codec.py` uses NumPy and the Python standard library only; it does not require the photonic simulator or any benchmark dependencies.

```python
import numpy as np
from l2r1_codec import L2R1Codec

# Any 1-D integer or floating-point NumPy sensor array.
sensor_samples = np.array(
    [1.20, 1.21, 1.19, 1.24, 1.23, 1.30, 1.28, 1.27],
    dtype=np.float64,
)

packet = L2R1Codec.encode(
    sensor_samples,
    predictor="ar8",  # also supports: "delta", "none"
    q_step=0.005,
    coarse_step=4,
)

preview = L2R1Codec.decode_preview(packet)
recovered = L2R1Codec.decode_full(packet)

quantized = np.rint(sensor_samples / 0.005) * 0.005
assert np.array_equal(recovered, quantized)
print("Preview:", preview)
print("Lossless reconstruction:", recovered)
```

For integer arrays, `q_step` is ignored and the values are preserved as `int64` symbols.

## Repository Structure

```text
photonic-reservoir-compressor/
├── .github/
│   └── workflows/
│       └── benchmark.yml          # Automated benchmark execution
├── ARCHITECTURE.md                # Physical framework, CMT model, topology, and specification
├── CITATION.cff                   # Machine-readable citation metadata
├── sim_reservoir.py               # CMT reservoir, ridge readout, rANS coder, and L2R1 benchmarks
├── telemetry_benchmark.py         # Real-world high-speed burst telemetry benchmark
├── optical_readout_benchmark.py   # Coherent, direct-detection, and single-ADC readout benchmark
├── fabrication_yield_benchmark.py# Monte Carlo 100-chip nanofabrication yield benchmark
├── l2r1_codec.py                  # Zero-dependency standalone L2R1 Python codec
├── benchmark_plots.png            # 300-DPI synthetic benchmark visualization
├─��� telemetry_comparison.png       # 300-DPI telemetry benchmark visualization
├── optical_readout_comparison.png # 300-DPI optical-readout benchmark visualization
├── fabrication_yield.png          # 300-DPI Monte Carlo yield visualization
├── results.txt                    # Recorded benchmark and energy-budget output
├── requirements.txt               # Python dependencies
├── README.md                      # Publication-grade project documentation
└── LICENSE                        # GNU Affero General Public License v3.0
```

## BibTeX

@software{bunloed_2026_24890966,
  author       = {Bunloed, Chutiphong},
  title        = {{photonic-reservoir-compressor: v2.1.0 --- All-Optical Single-ADC Readout, Real-World Telemetry, 100-Chip Fabrication Yield \& Standalone L2R1 Codec}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v2.1.0},
  doi          = {10.5281/zenodo.24890966},
  url          = {https://doi.org/10.5281/zenodo.24890966}
}


## Citation

Bunloed, C. (2026). photonic-reservoir-compressor: v2.1.0 — All-Optical Single-ADC Readout, Real-World Telemetry, 100-Chip Fabrication Yield & Standalone L2R1 Codec (Version v2.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24890966
