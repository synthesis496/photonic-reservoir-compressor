# photonic-reservoir-compressor — simulation prototype

## Engineering framework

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

Run the command above to generate measurements for the current machine. Results and timings from the earlier uncapped-gain, fixed-regularization run are not comparable to this updated configuration. The table below is intentionally marked pending rather than populated with unverified or fabricated values; copy the fresh script output into `results.txt` after running it.

| N | Raw_rANS_bytes | Delta_rANS_bytes | AI_rANS_bytes | MSE | Compression_Ratio | Lossless_Verified | Elapsed_sec |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| 16 | pending run | pending run | pending run | pending run | pending run | asserted at run | pending run |
| 32 | pending run | pending run | pending run | pending run | pending run | asserted at run | pending run |
| 64 | pending run | pending run | pending run | pending run | pending run | asserted at run | pending run |
| 128 | pending run | pending run | pending run | pending run | pending run | asserted at run | pending run |
| 256 | pending run | pending run | pending run | pending run | pending run | asserted at run | pending run |

Chutiphong. (2026). synthesis496/photonic-reservoir-compressor: Prototype photonic reservoir compression (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24856983
