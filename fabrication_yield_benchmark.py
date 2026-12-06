"""Monte Carlo fabrication-yield benchmark for an N=64 SiN reservoir.

Run from the repository root with ``python3 fabrication_yield_benchmark.py``.
The script evaluates 100 seeded fabrication instances on chronological burst
telemetry. It compares a fixed nominal readout with per-chip chronological
ridge retraining, each using noisy 8-bit feature ADCs. It appends statistics to
``results.txt`` and saves ``fabrication_yield.png`` at 300 DPI.

Fabrication and power-independent model assumptions are explicit estimates,
not measured wafer data. Chip yield is the percentage of instances whose
losslessly verified residual-rANS ratio beats both Zstandard and the linear
AR(8) reference on the same held-out quantized telemetry.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zstandard as zstd

from sim_reservoir import (
    PhotonicReservoirCMT,
    fit_ar8_delta,
    fit_ridge,
    predict,
    quantize,
    rans_decode,
    rans_encode,
    run_reservoir_ts,
    ar8_delta_predict,
)
from telemetry_benchmark import load_real_world_telemetry

N_NODES = 64
N_CHIPS = 100
SEED = 496
Q_STEP = 0.002
INPUT_SCALE = 0.05
FEATURE_NOISE_SNR_DB = 35.0
ADC_BITS = 8
FSR_HZ = 300e9
MAX_DETUNING_SIGMA_FSR = 0.15
COUPLING_SIGMA = 0.15
LOSS_RANGE_DB_PER_NODE = (0.05, 0.20)
SECTION_MARKER = "=== Monte Carlo 100-Chip Fabrication Yield Benchmark ==="
MODE_NAMES = ("Uncalibrated (fixed nominal weights)",
              "In-Situ Calibrated (per-chip ridge)")


def _adc_quantize(train, test, bits=ADC_BITS):
    """Quantize features to unsigned ADC codes using training-only calibration."""
    levels = 1 << bits
    low = np.min(train, axis=0)
    span = np.max(train, axis=0) - low
    span[span < 1e-12] = 1.0

    def convert(values):
        code = np.rint(np.clip((values - low) / span, 0.0, 1.0) * (levels - 1))
        return (low + code * span / (levels - 1)).astype(np.float32)

    return convert(train), convert(test)


def _make_chip(seed, detuning_sigma_fsr):
    """Create a seeded reservoir with ring detuning, coupling, and loss variation."""
    rng = np.random.default_rng(seed)
    reservoir = PhotonicReservoirCMT(
        N_NODES, seed=seed, hardware_realistic=False,
        loss_db_per_node=0.0, max_pump_compensation_db=0.0)
    # The simulator stores angular-frequency detunings. Add independent
    # resonance shifts with sigma expressed as a fraction of the 300 GHz FSR.
    resonance_shift_hz = rng.normal(0.0, detuning_sigma_fsr * FSR_HZ, N_NODES)
    reservoir.detuning += 2.0 * np.pi * resonance_shift_hz

    # A 15% one-sigma perturbation of each ring's coupling changes field
    # amplitude by sqrt(kappa); clip rare tails to keep coupling physical.
    coupling_scale = np.clip(1.0 + rng.normal(0.0, COUPLING_SIGMA, N_NODES), 0.1, None)
    propagation_db = rng.uniform(*LOSS_RANGE_DB_PER_NODE, N_NODES)
    cumulative_loss_db = np.cumsum(propagation_db)
    reservoir.drive *= np.sqrt(coupling_scale) * 10.0 ** (-cumulative_loss_db / 20.0)
    return reservoir


def _features_for_chip(train, test, seed, detuning_sigma_fsr):
    reservoir = _make_chip(seed, detuning_sigma_fsr)
    features_train = run_reservoir_ts(
        reservoir, train, input_scale=INPUT_SCALE,
        noise_snr_db=FEATURE_NOISE_SNR_DB, seed=seed + 1)
    features_test = run_reservoir_ts(
        reservoir, test, input_scale=INPUT_SCALE,
        noise_snr_db=FEATURE_NOISE_SNR_DB, seed=seed + 2)
    if not np.isfinite(features_train).all() or not np.isfinite(features_test).all():
        raise ValueError(f"non-finite reservoir features for chip seed {seed}")
    return features_train, features_test


def _compress_prediction(prediction, test, raw_rans_bytes):
    """Encode predicted quantized deltas and verify exact test-symbol recovery."""
    symbols = quantize(test, Q_STEP).astype(np.int64)
    true_delta = np.diff(symbols)
    predicted_delta = np.rint(np.asarray(prediction, dtype=float) / Q_STEP).astype(np.int64)
    if predicted_delta.shape != true_delta.shape:
        raise ValueError("predictor output length does not match test delta length")
    residual = true_delta - predicted_delta
    if np.any(residual < -32768) or np.any(residual > 32767):
        raise ValueError("prediction residual is outside signed-int16 rANS range")
    stream = rans_encode(residual.astype(np.int16))
    encoded_bytes = len(stream) + 2  # two-byte first-symbol anchor
    decoded_residual = rans_decode(stream).astype(np.int64)
    recovered_delta = predicted_delta + decoded_residual
    recovered_symbols = np.r_[symbols[0], symbols[0] + np.cumsum(recovered_delta)]
    verified = bool(np.array_equal(recovered_symbols, symbols))
    if not verified:
        raise RuntimeError("lossless symbol reconstruction failed")
    mse = float(np.mean((np.diff(test) - prediction) ** 2))
    return {"mse": mse, "bytes": int(encoded_bytes),
            "ratio": float(raw_rans_bytes / max(encoded_bytes, 1)),
            "verified": verified}


def _run_reference_predictors(train, test, raw_rans_bytes, zstd_bytes):
    """Calculate same-dataset Zstandard and linear AR(8) reference ratios."""
    train_symbols = quantize(train, Q_STEP).astype(np.int64)
    test_symbols = quantize(test, Q_STEP).astype(np.int64)
    test_delta = np.diff(test_symbols)

    ar_weights = fit_ar8_delta(train_symbols)
    ar_prediction = ar8_delta_predict(test_symbols, ar_weights)
    ar_residual = test_delta[7:] - np.rint(ar_prediction).astype(np.int64)
    if np.any(ar_residual < -32768) or np.any(ar_residual > 32767):
        raise ValueError("AR(8) residual is outside signed-int16 rANS range")
    ar_stream = rans_encode(ar_residual.astype(np.int16))
    ar_recovered = np.r_[test_symbols[:8], test_symbols[7] + np.cumsum(
        np.rint(ar_prediction).astype(np.int64) + rans_decode(ar_stream).astype(np.int64))]
    ar_verified = bool(np.array_equal(ar_recovered, test_symbols))
    if not ar_verified:
        raise RuntimeError("AR(8) reference failed lossless reconstruction")
    ar_bytes = len(ar_stream) + 16  # eight int16 warm-up anchors
    ar_ratio = raw_rans_bytes / max(ar_bytes, 1)
    ar_mse = float(np.mean(((test_delta[7:] - ar_prediction) * Q_STEP) ** 2))
    return {
        "zstd_bytes": int(zstd_bytes),
        "zstd_ratio": float(raw_rans_bytes / max(zstd_bytes, 1)),
        "ar8_bytes": int(ar_bytes),
        "ar8_ratio": float(ar_ratio),
        "ar8_mse": ar_mse,
        "ar8_verified": ar_verified,
    }


def _summary(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)), "max": float(np.max(values)),
            "p5": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95))}


def _append_results(results, references, source, ntrain, ntest):
    path = Path("results.txt")
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    if SECTION_MARKER in previous:
        previous = previous.split(SECTION_MARKER, 1)[0].rstrip()

    lines = [SECTION_MARKER,
             f"Dataset: {source}; chronological split: {ntrain} train / {ntest} test (80/20).",
             f"Chips: {N_CHIPS}; N={N_NODES}; ADC={ADC_BITS}-bit; detector noise="
             f"{FEATURE_NOISE_SNR_DB:.1f} dB; detuning sigma sampled up to "
             f"{MAX_DETUNING_SIGMA_FSR:.2f} FSR; coupling sigma={COUPLING_SIGMA:.0%}; "
             f"per-node propagation loss={LOSS_RANGE_DB_PER_NODE[0]:.2f}–"
             f"{LOSS_RANGE_DB_PER_NODE[1]:.2f} dB.",
             f"Reference ratios (same raw 12-bit-rANS test baseline): Zstandard="
             f"{references['zstd_ratio']:.4f}x ({references['zstd_bytes']} bytes), "
             f"Linear AR(8)={references['ar8_ratio']:.4f}x ({references['ar8_bytes']} bytes, "
             f"MSE={references['ar8_mse']:.8g}).",
             "Yield definition: verified full residual-rANS reconstruction AND ratio "
             "strictly greater than both reference ratios.",
             "Mode | Metric | Mean | Std | Min | Max | P5 | P95 | Yield %",
             "---|---|---:|---:|---:|---:|---:|---:|---:"]
    threshold = max(references["zstd_ratio"], references["ar8_ratio"])
    for mode in MODE_NAMES:
        rows = [row for row in results if row["mode"] == mode]
        yield_percent = 100.0 * sum(row["verified"] and row["ratio"] > threshold
                                    for row in rows) / len(rows)
        for metric in ("mse", "ratio", "bytes"):
            stats = _summary([row[metric] for row in rows])
            lines.append(
                f"{mode} | {metric} | {stats['mean']:.8g} | {stats['std']:.8g} | "
                f"{stats['min']:.8g} | {stats['max']:.8g} | {stats['p5']:.8g} | "
                f"{stats['p95']:.8g} | {yield_percent:.1f}")
        lines.append(f"{mode} | Lossless_Verified | "
                     f"{sum(row['verified'] for row in rows)}/{len(rows)} | — | — | — | — | — | —")
    lines.append("Per-chip detuning severity is recorded in the plot; each chip has its own "
                 "seeded ring-level detuning, coupling, and loss perturbations.")
    updated = previous.rstrip() + ("\n\n" if previous.strip() else "") + "\n".join(lines) + "\n"
    path.write_text(updated, encoding="utf-8")


def _save_plot(results, references):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax = axes[0]
    uncal = [row["ratio"] for row in results if row["mode"] == MODE_NAMES[0]]
    calibrated = [row["ratio"] for row in results if row["mode"] == MODE_NAMES[1]]
    ax.hist(uncal, bins=18, alpha=.68, color="#d1495b", label=MODE_NAMES[0])
    ax.hist(calibrated, bins=18, alpha=.62, color="#1768ac", label=MODE_NAMES[1])
    ax.axvline(references["zstd_ratio"], color="#333333", linestyle="--", linewidth=1.6,
               label=f"Zstandard ({references['zstd_ratio']:.2f}x)")
    ax.axvline(references["ar8_ratio"], color="#e07a24", linestyle="--", linewidth=1.6,
               label=f"Linear AR(8) ({references['ar8_ratio']:.2f}x)")
    ax.set_xlabel("Losslessly verified compression ratio (raw rANS bytes / encoded bytes)")
    ax.set_ylabel("Chip count")
    ax.set_title("A. Compression ratio across fabricated chips")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    styles = ((MODE_NAMES[0], "#d1495b", "o"),
              (MODE_NAMES[1], "#1768ac", "^") )
    for mode, color, marker in styles:
        subset = [row for row in results if row["mode"] == mode]
        ax.scatter([row["detuning_sigma_fsr"] for row in subset],
                   [row["mse"] for row in subset], color=color, marker=marker,
                   alpha=.75, s=35, label=mode)
    ax.set_xlabel("Per-chip resonance-detuning sigma (fraction of FSR)")
    ax.set_ylabel("Test MSE")
    ax.set_title("B. Test error vs. detuning severity")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.suptitle("Monte Carlo SiN Photonic Reservoir Fabrication Yield (N=64)",
                 fontsize=14, weight="bold")
    fig.savefig("fabrication_yield.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_fabrication_yield_benchmark(seed=SEED, length=6000):
    """Simulate 100 chips, summarize readout yield, and write table and plot."""
    train, test, source = load_real_world_telemetry(length=length, seed=seed)
    train_symbols = quantize(train, Q_STEP).astype(np.int64)
    test_symbols = quantize(test, Q_STEP).astype(np.int64)
    raw_rans = rans_encode(test_symbols.astype(np.int16))
    raw_rans_bytes = len(raw_rans)
    raw_payload = test_symbols.astype("<i2", copy=False).tobytes()
    zstd_stream = zstd.ZstdCompressor().compress(raw_payload)
    zstd_recovered = np.frombuffer(zstd.ZstdDecompressor().decompress(zstd_stream),
                                   dtype="<i2").astype(np.int64)
    if not np.array_equal(zstd_recovered, test_symbols):
        raise RuntimeError("Zstandard reference failed lossless reconstruction")
    references = _run_reference_predictors(train, test, raw_rans_bytes, len(zstd_stream))

    # Train a single fixed readout on a nominal chip, and retain its ADC range.
    nominal_seed = seed + 10000
    nominal_train, nominal_test = _features_for_chip(train, test, nominal_seed, 0.0)
    nominal_train_adc, nominal_test_adc = _adc_quantize(nominal_train, nominal_test)
    fixed_model = fit_ridge(nominal_train_adc[:-1], np.diff(train))

    rng = np.random.default_rng(seed + 50000)
    results = []
    for chip_index in range(N_CHIPS):
        chip_seed = seed + chip_index + 1
        detuning_sigma_fsr = float(rng.uniform(0.0, MAX_DETUNING_SIGMA_FSR))
        chip_train, chip_test = _features_for_chip(
            train, test, chip_seed, detuning_sigma_fsr)

        # Uncalibrated mode keeps nominal readout weights and nominal ADC range.
        _, chip_test_fixed_adc = _adc_quantize(nominal_train, chip_test)
        fixed_prediction = predict(chip_test_fixed_adc[:-1], fixed_model)
        fixed = _compress_prediction(fixed_prediction, test, raw_rans_bytes)
        fixed.update({"mode": MODE_NAMES[0], "chip": chip_index,
                      "detuning_sigma_fsr": detuning_sigma_fsr})
        results.append(fixed)

        # In-situ calibration uses this chip's chronological training data to
        # determine its ADC range and retrain a ridge readout per fabricated chip.
        chip_train_adc, chip_test_adc = _adc_quantize(chip_train, chip_test)
        calibrated_model = fit_ridge(chip_train_adc[:-1], np.diff(train))
        calibrated_prediction = predict(chip_test_adc[:-1], calibrated_model)
        calibrated = _compress_prediction(calibrated_prediction, test, raw_rans_bytes)
        calibrated.update({"mode": MODE_NAMES[1], "chip": chip_index,
                           "detuning_sigma_fsr": detuning_sigma_fsr})
        results.append(calibrated)

    if len(results) != N_CHIPS * len(MODE_NAMES) or not all(row["verified"] for row in results):
        raise RuntimeError("fabrication benchmark chip count or lossless verification failed")
    _append_results(results, references, source, len(train), len(test))
    _save_plot(results, references)

    threshold = max(references["zstd_ratio"], references["ar8_ratio"])
    print(SECTION_MARKER)
    print(f"Dataset: {source}; {N_CHIPS} chips; reference threshold={threshold:.4f}x "
          f"(Zstandard={references['zstd_ratio']:.4f}x, AR(8)={references['ar8_ratio']:.4f}x)")
    for mode in MODE_NAMES:
        rows = [row for row in results if row["mode"] == mode]
        yield_percent = 100.0 * sum(row["verified"] and row["ratio"] > threshold
                                    for row in rows) / N_CHIPS
        mse_stats = _summary([row["mse"] for row in rows])
        ratio_stats = _summary([row["ratio"] for row in rows])
        print(f"{mode}: Test MSE mean={mse_stats['mean']:.7g}, std={mse_stats['std']:.7g}; "
              f"ratio mean={ratio_stats['mean']:.4f}x, std={ratio_stats['std']:.4f}; "
              f"Yield={yield_percent:.1f}% ({sum(row['verified'] and row['ratio'] > threshold for row in rows)}/{N_CHIPS}); "
              f"Lossless_Verified={all(row['verified'] for row in rows)}")
    print("Appended statistics to results.txt and saved fabrication_yield.png (300 DPI).")
    return results, references


if __name__ == "__main__":
    run_fabrication_yield_benchmark()
