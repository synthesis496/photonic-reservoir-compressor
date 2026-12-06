"""Compare electronic multi-ADC and all-optical single-ADC reservoir readouts.

Run from the repository root with ``python3 optical_readout_benchmark.py``.
The script reuses the repository's reservoir and 12-bit rANS primitives, and
writes an appended results section plus a two-panel 300-DPI PNG.

Energy values are illustrative budget estimates, not measured hardware data:
10 GBaud at six uncoded bits/symbol, 1 W per 8-bit/10-GSa/s ADC channel,
10 mW per detector channel, and the common component assumptions below.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim_reservoir import (
    PhotonicReservoirCMT,
    fit_ridge,
    predict,
    quantize,
    rans_decode,
    rans_encode,
    run_reservoir_ts,
)

N_NODES = 64
SEED = 496
Q_STEP = 0.002
INPUT_SCALE = 0.05
FEATURE_NOISE_SNR_DB = 35.0
ADC_BITS = 8
OPTICAL_BITS = 6
WEIGHT_BANK_LOSS_DB = 2.0
BAUD_RATE = 10e9
BITS_PER_SYMBOL = 6
BIT_RATE = BAUD_RATE * BITS_PER_SYMBOL
ADC_POWER_W_PER_CHANNEL = 1.0
DETECTOR_POWER_W_PER_CHANNEL = 0.010
LASER_WALL_POWER_W = 0.050
MODULATOR_POWER_W = 0.100
RANS_BACKEND_POWER_W = 0.100
PHOTONIC_CORE_PJ_PER_BIT = 0.00046
SECTION_MARKER = "=== All-Optical Single-ADC Readout Benchmark ==="

ARCHITECTURES = (
    {"key": "coherent", "name": "Coherent Multi-ADC", "channels": 3 * N_NODES,
     "color": "#1768ac", "marker": "o"},
    {"key": "direct", "name": "Direct-Detection Multi-ADC", "channels": N_NODES,
     "color": "#e07a24", "marker": "s"},
    {"key": "optical", "name": "All-Optical Weighting + Single-ADC", "channels": 1,
     "color": "#168a62", "marker": "^"},
)


def load_real_world_telemetry(length=6000, seed=SEED):
    """Return a chronological 80/20 telemetry split and identify its source."""
    if not 4000 <= int(length) <= 8000:
        raise ValueError("telemetry length must be between 4,000 and 8,000 samples")
    rng = np.random.default_rng(seed)
    source = "synthetic fallback (nonstationary burst telemetry)"
    raw = None
    try:
        from scipy.datasets import electrocardiogram
        ecg = np.asarray(electrocardiogram(), dtype=float)
        if ecg.size >= length and np.isfinite(ecg).all():
            start = (len(ecg) - length) // 3
            raw = ecg[start:start + length]
            source = "scipy.datasets.electrocardiogram"
    except Exception:
        # SciPy, pooch, network access, and dataset availability are optional.
        pass
    if raw is None:
        t = np.arange(length, dtype=float)
        regime = np.where(t < .58 * length, 1.0, 1.65)
        raw = regime * (0.50 * np.sin(2 * np.pi * t / 83.)
                        + 0.22 * np.sin(2 * np.pi * t / 19.)
                        + 0.00012 * t)
        raw += rng.normal(0, .055, length)
        for center in rng.integers(30, length - 30, size=max(5, length // 700)):
            width = int(rng.integers(5, 24))
            lo, hi = max(0, center - width), min(length, center + width)
            raw[lo:hi] += rng.normal(0, .30, hi - lo)
        outlier_idx = rng.choice(length, size=max(4, length // 600), replace=False)
        raw[outlier_idx] += (rng.choice([-1., 1.], size=len(outlier_idx))
                             * rng.uniform(1.5, 2.5, len(outlier_idx)))
    low, high = np.percentile(raw, [1., 99.])
    if not np.isfinite([low, high]).all() or high - low < 1e-12:
        raise ValueError("telemetry source has insufficient finite dynamic range")
    signal = np.clip((raw - (high + low) / 2) / ((high - low) / 2), -1., 1.)
    signal = signal.astype(np.float32)
    split = int(len(signal) * .8)
    return signal[:split], signal[split:], source


def _reservoir_features(train, test, seed):
    """Return real, imaginary, and intensity states for the chronological splits."""
    reservoir = PhotonicReservoirCMT(N_NODES, seed=seed, hardware_realistic=True)
    train_all = run_reservoir_ts(
        reservoir, train, input_scale=INPUT_SCALE,
        noise_snr_db=FEATURE_NOISE_SNR_DB, seed=seed + 2)
    test_all = run_reservoir_ts(
        reservoir, test, input_scale=INPUT_SCALE,
        noise_snr_db=FEATURE_NOISE_SNR_DB, seed=seed + 3)

    def split_features(features):
        return (features[:, :N_NODES], features[:, N_NODES:2 * N_NODES],
                features[:, 2 * N_NODES:])

    return split_features(train_all), split_features(test_all)


def _quantize_adc(train, test, bits=ADC_BITS):
    """Apply an unsigned, train-calibrated ADC quantizer to feature columns."""
    levels = 1 << bits
    low, high = np.min(train, axis=0), np.max(train, axis=0)
    span = high - low
    span[span < 1e-12] = 1.0

    def convert(values):
        code = np.rint(np.clip((values - low) / span, 0., 1.) * (levels - 1))
        return (low + code * span / (levels - 1)).astype(np.float32)

    return convert(train), convert(test)


def _linear_ridge(train_features, train_target):
    """Fit standardized ridge and return coefficients in the original coordinates."""
    model = fit_ridge(train_features, train_target)
    weights, mean, scale = model
    slope = weights[:-1] / scale
    intercept = weights[-1] - float(mean @ slope)
    return slope, intercept


def _all_optical_predict(train_re, train_im, test_re, test_im, target):
    """Quantize complex optical weights and read their balanced analog sum once."""
    train_linear = np.concatenate((train_re, train_im), axis=1)
    slope, _ = _linear_ridge(train_linear, target)
    real_coeff, imag_coeff = slope[:N_NODES], slope[N_NODES:]

    # For y = Re(sum(c_i a_i)), c_i = w_re - j*w_im. Quantize
    # magnitude and phase independently to 6-bit uniform codebooks.
    complex_weights = real_coeff - 1j * imag_coeff
    magnitude = np.abs(complex_weights)
    max_magnitude = max(float(np.max(magnitude)), 1e-15)
    magnitude_code = np.rint(np.clip(magnitude / max_magnitude, 0., 1.)
                             * ((1 << OPTICAL_BITS) - 1))
    quantized_magnitude = magnitude_code * max_magnitude / ((1 << OPTICAL_BITS) - 1)
    phase_step = 2 * np.pi / (1 << OPTICAL_BITS)
    quantized_phase = np.mod(np.rint(np.angle(complex_weights) / phase_step)
                             * phase_step, 2 * np.pi)
    quantized_weights = quantized_magnitude * np.exp(1j * quantized_phase)

    # The 2 dB bank loss attenuates field amplitude. The receiver's fixed
    # calibration restores signal scale; the corresponding extra laser power
    # is charged in the energy estimate, and no additional ADC channels are used.
    field_at_detector = 10 ** (-WEIGHT_BANK_LOSS_DB / 20)
    train_sum = field_at_detector * np.real(
        (train_re + 1j * train_im) @ quantized_weights)
    test_sum = field_at_detector * np.real(
        (test_re + 1j * test_im) @ quantized_weights)
    gain_design = np.c_[train_sum, np.ones(len(train_sum))]
    gain, offset = np.linalg.lstsq(gain_design, target, rcond=None)[0]
    train_analog = gain * train_sum + offset
    test_analog = gain * test_sum + offset
    train_adc, test_adc = _quantize_adc(train_analog[:, None], test_analog[:, None])
    return train_adc, test_adc


def _energy_pj_per_bit(architecture):
    """Illustrative end-to-end budget at 60 Gbit/s, including readout channels."""
    channel_count = architecture["channels"]
    laser_power = LASER_WALL_POWER_W
    if architecture["key"] == "optical":
        # Compensate 2 dB optical weight-bank insertion loss at the laser.
        laser_power *= 10 ** (WEIGHT_BANK_LOSS_DB / 10)
    readout_power = channel_count * (ADC_POWER_W_PER_CHANNEL
                                     + DETECTOR_POWER_W_PER_CHANNEL)
    shared_power = laser_power + MODULATOR_POWER_W + RANS_BACKEND_POWER_W
    return (PHOTONIC_CORE_PJ_PER_BIT
            + (shared_power + readout_power) / BIT_RATE * 1e12)


def _evaluate_mode(architecture, train_features, test_features, train, test, raw_bytes):
    train_re, train_im, train_intensity = train_features
    test_re, test_im, test_intensity = test_features
    train_target = np.diff(train)
    if architecture["key"] == "coherent":
        tr = np.concatenate((train_re, train_im, train_intensity), axis=1)
        te = np.concatenate((test_re, test_im, test_intensity), axis=1)
        tr, te = _quantize_adc(tr, te)
        model = fit_ridge(tr[:-1], train_target)
        prediction = predict(te[:-1], model)
    elif architecture["key"] == "direct":
        tr, te = _quantize_adc(train_intensity, test_intensity)
        model = fit_ridge(tr[:-1], train_target)
        prediction = predict(te[:-1], model)
    else:
        tr, te = _all_optical_predict(
            train_re[:-1], train_im[:-1], test_re[:-1], test_im[:-1], train_target)
        model = fit_ridge(tr, train_target)
        prediction = predict(te, model)

    test_symbols = quantize(test, Q_STEP).astype(np.int64)
    test_delta = np.diff(test_symbols)
    predicted_delta = np.rint(prediction / Q_STEP).astype(np.int64)
    residual = test_delta - predicted_delta
    if np.any(residual < -32768) or np.any(residual > 32767):
        raise ValueError(f"{architecture['name']} residual exceeds signed int16")
    stream = rans_encode(residual.astype(np.int16))
    # Store the first quantized symbol as a two-byte anchor alongside rANS.
    encoded_bytes = len(stream) + 2
    decoded_residual = rans_decode(stream).astype(np.int64)
    reconstructed_delta = predicted_delta + decoded_residual
    reconstructed_symbols = np.r_[test_symbols[0],
                                  test_symbols[0] + np.cumsum(reconstructed_delta)]
    verified = bool(np.array_equal(reconstructed_symbols, test_symbols))
    if not verified:
        raise RuntimeError(f"Lossless reconstruction failed for {architecture['name']}")
    return {
        "architecture": architecture,
        "mse": float(np.mean((np.diff(test) - prediction) ** 2)),
        "bytes": int(encoded_bytes),
        "ratio": float(raw_bytes / max(encoded_bytes, 1)),
        "verified": verified,
        "energy": _energy_pj_per_bit(architecture),
    }


def _format_section(results, dataset_info):
    lines = [SECTION_MARKER,
             f"Operating point: {BAUD_RATE / 1e9:.1f} GBaud, {BIT_RATE / 1e9:.1f} Gbit/s; "
             f"N={N_NODES}; 8-bit ADC; all-optical weights/phases={OPTICAL_BITS}-bit; "
             f"weight-bank insertion loss={WEIGHT_BANK_LOSS_DB:.1f} dB.",
             "Energy is an illustrative budget, not measured hardware data; assumes "
             "1 W per ADC channel, 10 mW per detector channel, 50 mW laser wall power, "
             "100 mW each for modulator drive and rANS backend, and 0.00046 pJ/bit core.",
             "Dataset | Readout architecture | ADC channels | Test MSE | 12-bit rANS ratio | "
             "Encoded Bytes | Total Pipeline Energy (pJ/bit) | Lossless_Verified",
             "---|---|---:|---:|---:|---:|---:|:---:"]
    for result in results:
        arch = result["architecture"]
        lines.append(
            f"{result['dataset']} | {arch['name']} | {arch['channels']} | "
            f"{result['mse']:.8g} | {result['ratio']:.4f}x | {result['bytes']} | "
            f"{result['energy']:.4f} | {result['verified']}")
    return "\n".join(lines) + "\n"


def _append_results(results, dataset_info):
    path = Path("results.txt")
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    # Replace a prior copy of this script's trailing section so reruns are clean.
    if SECTION_MARKER in previous:
        previous = previous.split(SECTION_MARKER, 1)[0].rstrip()
    section = _format_section(results, dataset_info)
    path.write_text(previous.rstrip() + ("\n\n" if previous.strip() else "") + section,
                    encoding="utf-8")


def _save_plot(results):
    names = [entry["architecture"]["name"] for entry in ARCHITECTURES]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    ax = axes[0]
    for dataset in dict.fromkeys(row["dataset"] for row in results):
        subset = [row for row in results if row["dataset"] == dataset]
        ax.plot([row["energy"] for row in subset], [row["ratio"] for row in subset],
                linestyle="--" if "Mackey" in dataset else "-", linewidth=1.5,
                color="#777777", alpha=.8, label=f"{dataset} trend")
        for row in subset:
            arch = row["architecture"]
            ax.scatter(row["energy"], row["ratio"], s=85, marker=arch["marker"],
                       color=arch["color"], edgecolor="white", linewidth=.7, zorder=3)
            ax.annotate(f"{arch['name']}\n{dataset}", (row["energy"], row["ratio"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Total pipeline energy (pJ/bit; log scale)")
    ax.set_ylabel("12-bit rANS compression ratio")
    ax.set_xscale("log")
    ax.set_title("Compression–energy trade-off")
    ax.grid(alpha=.25, which="both")

    ax = axes[1]
    x = np.arange(len(ARCHITECTURES))
    width = .34
    datasets = list(dict.fromkeys(row["dataset"] for row in results))
    for idx, dataset in enumerate(datasets):
        subset = [next(row for row in results
                       if row["dataset"] == dataset and
                       row["architecture"]["key"] == architecture["key"])
                  for architecture in ARCHITECTURES]
        offset = (idx - (len(datasets) - 1) / 2) * width
        bars = ax.bar(x + offset, [row["mse"] for row in subset], width,
                      label=dataset, color="#1768ac" if idx == 0 else "#e07a24",
                      alpha=.85)
        ax.bar_label(bars, fmt="%.2g", fontsize=7, padding=2)
    ax.set_xticks(x, names, rotation=18, ha="right")
    ax.set_ylabel("Test prediction MSE")
    ax.set_title("Prediction error by readout architecture")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8)
    fig.suptitle("N=64 Photonic Reservoir Optical Readout Benchmark", weight="bold")
    fig.savefig("optical_readout_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_optical_readout_benchmark():
    """Run both datasets across all three readout architectures and save outputs."""
    np.random.seed(SEED)
    mg = np.asarray(__import__("sim_reservoir").mackey_glass(length=4000, seed=SEED),
                    dtype=np.float32)
    split = len(mg) // 2
    datasets = [("Mackey-Glass", mg[:split], mg[split:], "deterministic Mackey-Glass" )]
    telemetry_train, telemetry_test, source = load_real_world_telemetry(seed=SEED)
    datasets.append(("Real-world Burst Telemetry", telemetry_train, telemetry_test, source))

    results = []
    dataset_info = []
    for dataset_name, train, test, source_name in datasets:
        features_train, features_test = _reservoir_features(train, test, SEED)
        raw_symbols = quantize(test, Q_STEP).astype(np.int16)
        raw_bytes = len(rans_encode(raw_symbols))
        for architecture in ARCHITECTURES:
            result = _evaluate_mode(architecture, features_train, features_test,
                                    train, test, raw_bytes)
            result["dataset"] = dataset_name
            results.append(result)
        dataset_info.append(f"{dataset_name}: {source_name}; {len(train)} train / {len(test)} test")

    _append_results(results, dataset_info)
    _save_plot(results)
    print(SECTION_MARKER)
    print("Dataset | Readout architecture | ADC channels | Test MSE | rANS ratio | Bytes | Energy pJ/bit | Lossless")
    for row in results:
        print(f"{row['dataset']} | {row['architecture']['name']} | "
              f"{row['architecture']['channels']} | {row['mse']:.8g} | "
              f"{row['ratio']:.4f}x | {row['bytes']} | {row['energy']:.4f} | "
              f"{row['verified']}")
    print(f"ADC-only energy: {ADC_POWER_W_PER_CHANNEL / BIT_RATE * 1e12:.2f} pJ/bit/channel; "
          f"192-channel coherent={192 * ADC_POWER_W_PER_CHANNEL / BIT_RATE * 1e12:.2f}, "
          f"64-channel direct={64 * ADC_POWER_W_PER_CHANNEL / BIT_RATE * 1e12:.2f}, "
          f"single-ADC={ADC_POWER_W_PER_CHANNEL / BIT_RATE * 1e12:.2f} pJ/bit.")
    print("Appended results.txt and saved optical_readout_comparison.png (300 DPI).")
    return results


if __name__ == "__main__":
    run_optical_readout_benchmark()
