# photonic-reservoir-compressor — simulation prototype

## Engineering framework

This repository describes a hybrid photonic-reservoir and digital entropy-coding architecture. The optical layer performs nonlinear signal mixing in silicon-nitride microring resonators; an electronic readout predicts the next sample, and a lossless residual stream is encoded digitally.

### Physical model and topology

The CMT prototype uses a parallel waveguide bus: all microrings are driven from the common bus rather than arranged as a 1D nearest-neighbor ring. Each node has a distinct resonance detuning distributed across a representative free spectral range, a varied bus coupling rate, and a phase delay determined by its position along the waveguide. The model includes 0.1 dB per-node bus attenuation and a global pump/gain factor that compensates the nominal far-end loss. The simulation treats the bus as an undepleted, unidirectional pump; it does not model reflections, amplifier noise, or full Maxwell propagation.

The hardware blueprint targets 256 parallel SiN microrings, a photon lifetime near 30 ps, 5–20 GHz interconnect-scale coupling, and a parallel layout to avoid the severe insertion loss of a long series cascade. The Python model is a reduced-order simulation, not a fabrication-ready device model.

### Readout and entropy coding

The reservoir readout uses each node's real field, imaginary field, and intensity. A ridge-regression readout predicts the first-order signal delta. Values are uniformly quantized at `q_step=0.005`; signed int16 symbols are coded with a self-contained 12-bit rANS stream, including its serialized frequency table and escaped outliers. The benchmark checks exact reconstruction of the quantized signal for raw, delta, and AI-residual streams. The reported compression ratio is `Raw_rANS_bytes / AI_rANS_bytes`; the initial sample needed to invert a delta stream is included in delta and AI byte totals.

## Simulation Prototype Quick Start

The default benchmark generates a deterministic 4000-step discrete Mackey–Glass series (`tau=17`, `beta=0.2`, `gamma=0.1`, `n=10`) with low sensor noise (`sigma=0.002`). It sweeps `N = 16, 32, 64, 128, 256` on the parallel-bus model and reports lossless 12-bit rANS sizes, prediction MSE, compression ratio, and elapsed simulation time for each reservoir size.

### Install and run

```bash
python3 -m pip install -r requirements.txt
python3 sim_reservoir.py
```

### Benchmark results

Run the command above to generate the machine-dependent runtime values and refresh `results.txt`. The script prints the following table; exact values are platform and numerical-library dependent.

| N | Raw_rANS_bytes | Delta_rANS_bytes | AI_rANS_bytes | MSE | Compression_Ratio | Lossless_Verified | Elapsed_sec |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| 16 | generated at run time | generated at run time | generated at run time | generated at run time | generated at run time | True | generated at run time |
| 32 | generated at run time | generated at run time | generated at run time | generated at run time | generated at run time | True | generated at run time |
| 64 | generated at run time | generated at run time | generated at run time | generated at run time | generated at run time | True | generated at run time |
| 128 | generated at run time | generated at run time | generated at run time | generated at run time | generated at run time | True | generated at run time |
| 256 | generated at run time | generated at run time | generated at run time | generated at run time | generated at run time | True | generated at run time |

`results.txt` records the benchmark configuration and provides a place to capture a run on the target machine. Runtime is intentionally not hard-coded because it depends on hardware and BLAS implementation.

Chutiphong. (2026). synthesis496/photonic-reservoir-compressor: Prototype photonic reservoir compression (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24856983
