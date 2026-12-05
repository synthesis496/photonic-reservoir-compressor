# photonic-reservoir-compressor — simulation prototype

## Engineering framework

For the complete physical specifications, material selection (SiN vs. Si), chaotic clocking, and layered bitstream architecture, see the **[Full Engineering Blueprint (`ARCHITECTURE.md`)](./ARCHITECTURE.md)**.

This repository describes a hybrid photonic-reservoir and digital entropy-coding architecture. The optical layer performs nonlinear signal mixing in silicon-nitride microring resonators; an electronic readout predicts the next sample, and a lossless residual stream is encoded digitally.

### Physical model and topology

The CMT prototype uses a parallel waveguide bus: all microrings are driven from the common bus rather than arranged as a 1D nearest-neighbor ring. Each node has a distinct resonance detuning distributed across a representative free spectral range, varied bus coupling, and a phase delay based on position along the waveguide. Per-node attenuation is 0.1 dB. Common pump compensation is capped at 6 dB, so increasing N cannot cause exponentially increasing drive in the near-bus rings. The model treats the bus as an undepleted, unidirectional pump and does not model reflections, amplifier noise, or full Maxwell propagation; it is a reduced-order simulation, not a fabrication-ready device model.

### Readout and entropy coding

The readout uses each node's real field, imaginary field, and intensity. A ridge-regression readout predicts first-order signal deltas. Ridge strength is selected from `[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]` using the last 20% of the training samples as a chronological validation set, then refit on all training samples. Signal values are quantized at `q_step=0.005` and encoded as signed int16 symbols with a self-contained 12-bit rANS stream, including its frequency table and escaped outliers. The benchmark verifies exact reconstruction for raw, delta, and AI-residual streams. Delta and AI sizes include the initial sample needed to invert the deltas.

## Simulation Prototype Quick Start

The benchmark generates a deterministic 4000-step discrete Mackey–Glass series (`tau=17`, `beta=0.2`, `gamma=0.1`, `n=10`) with low sensor noise (`sigma=0.002`). It sweeps `N = 16, 32, 64, 128, 256` on the parallel-bus model and reports raw, first-order-delta, and AI-residual rANS sizes, test MSE, compression ratio, lossless verification, and elapsed time.

### Install and run

```bash
python3 -m pip install -r requirements.txt
python3 sim_reservoir.py
```


### Benchmark results

![Photonic Reservoir Compression Benchmark](./benchmark_plots.png)

Reference measurements on the deterministic 4000-step Mackey–Glass benchmark (`tau=17, beta=0.2, gamma=0.1, n=10`, `sensor sigma=0.002`, `leak=0.1`, `in_scale=0.05`, `q_step=0.005`, ridge validation on last 20% of train, bus attenuation `0.1 dB/node` capped at `6 dB`). Hardware-realistic mode adds thermal resonance drift, Germanium photodetector noise (SNR ~35 dB), and 8-bit ADC readout quantization. All compression ratios guarantee exact 100% lossless reconstruction:

| Model / Architecture | N | Test MSE | Compression Ratio | Est. Energy (pJ/bit) | Lossless Verified |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw + 12-bit rANS** | — | — | 1.000x | 0.00000 | True |
| **Delta + 12-bit rANS** | — | 0.005086 | 2.076x | 0.00000 | True |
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

#### Progressive Layered Bitstream (`L2R1` Format)

To support low-latency streaming previews alongside exact archival recovery (Section 5.1 of `ARCHITECTURE.md`), the 12-bit rANS coder splits the residual into a coarse lossy base layer (`q_coarse = 4 * q_step`) and a fine lossless enhancement layer (`[L2R1 header + anchor][coarse base][enhancement]`):

| Bitstream Stage | Size (Bytes) | Compression Ratio | Preview Quality (PSNR / MSE) | Lossless Verified |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Uncompressed (`rANS` baseline)** | 3,434 | 1.000x | — | — |
| **Base Layer Only (Lossy Preview)** | **331** | **10.375x** | **20.21 dB** (MSE: 0.03809) | Lossy Preview |
| **Base + Enhancement (Full Stream)** | **925** (331 + 594) | **3.712x** | Exact Reconstruction | **True** |


Chutiphong. (2026). synthesis496/photonic-reservoir-compressor: v1.2.0 — Hardware-Realistic Impairments, Electronic Baselines & L2R1 Progressive Bitstream (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24862044
