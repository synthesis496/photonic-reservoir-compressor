"""Deterministic real-world telemetry benchmark built on the v1.3.1 primitives.

Run after installing the repository requirements with ``python3 telemetry_benchmark.py``.
The SciPy ECG dataset is optional; a reproducible bursty sensor waveform is used if
SciPy, pooch, or the remote dataset is unavailable.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lz4.frame
import zstandard as zstd

from sim_reservoir import (
    PhotonicReservoirCMT, adc_quantize_features, digital_esn_features,
    encode_layered, fit_ar8_delta, fit_ridge, predict, quantize, rans_decode,
    rans_encode, run_reservoir_ts, ar8_delta_predict,
)

SEED = 496
Q_STEP = 0.002
INPUT_SCALE = 0.05


def load_real_world_telemetry(length=6000, seed=SEED):
    """Return (chronological_train, chronological_test, source) telemetry arrays.

    ECG is normalized robustly (percentile bounds suppress pathological spikes),
    then scaled to a bounded, dimensionless sensor drive suitable for the existing
    ``input_scale=0.05`` microring simulation. Dataset/network failures fall back to
    deterministic nonstationary telemetry with bursts and sparse outliers.
    """
    if not 4000 <= int(length) <= 8000:
        raise ValueError("telemetry length must be between 4,000 and 8,000 samples")
    rng = np.random.default_rng(seed)
    source = "synthetic fallback (nonstationary burst telemetry)"
    raw = None
    try:
        from scipy.datasets import electrocardiogram
        ecg = np.asarray(electrocardiogram(), dtype=float)
        if ecg.size >= length and np.isfinite(ecg).all():
            # Select a deterministic contiguous segment, retaining the actual ECG
            # time order and avoiding any train/test shuffling.
            start = (len(ecg) - length) // 3
            raw = ecg[start:start + length]
            source = "scipy.datasets.electrocardiogram"
    except Exception:
        # Includes optional SciPy absence, pooch/network failure, and dataset errors.
        raw = None
    if raw is None:
        t = np.arange(length, dtype=float)
        regime = np.where(t < .58 * length, 1.0, 1.65)
        raw = regime * (0.50*np.sin(2*np.pi*t/83.)
                        + 0.22*np.sin(2*np.pi*t/19.)
                        + 0.00012*t)
        raw += rng.normal(0, .055, length)
        burst_count = max(5, length // 700)
        for center in rng.integers(30, length-30, size=burst_count):
            width = int(rng.integers(5, 24))
            lo, hi = max(0, center-width), min(length, center+width)
            raw[lo:hi] += rng.normal(0, .30, hi-lo)
        outlier_idx = rng.choice(length, size=max(4, length//600), replace=False)
        raw[outlier_idx] += rng.choice([-1., 1.], size=len(outlier_idx))*rng.uniform(1.5, 2.5, len(outlier_idx))
    low, high = np.percentile(raw, [1., 99.])
    if not np.isfinite([low, high]).all() or high-low < 1e-12:
        raise ValueError("telemetry source has insufficient finite dynamic range")
    signal = np.clip((raw - (high+low)/2) / ((high-low)/2), -1.0, 1.0)
    signal = signal.astype(np.float32)
    split = int(len(signal)*0.8)
    assert split == int(np.floor(.8*length))
    return signal[:split], signal[split:], source


def _metric(name, mse, encoded, raw_bytes, values, verified):
    zz = ((np.asarray(values, dtype=np.int32) << 1)
          ^ (np.asarray(values, dtype=np.int32) >> 15)).astype(np.uint32)
    escapes = int(np.count_nonzero(zz > 254))
    return {"name": name, "mse": mse, "bytes": int(encoded),
            "ratio": raw_bytes / max(int(encoded), 1), "escapes": escapes,
            "verified": bool(verified)}


def run_telemetry_benchmark(seed=SEED, length=6000):
    """Run all required telemetry comparisons and append results / save plots."""
    np.random.seed(seed)
    train, test, source = load_real_world_telemetry(length, seed)
    train_sym = quantize(train, Q_STEP).astype(np.int64)
    test_sym = quantize(test, Q_STEP).astype(np.int64)
    raw_payload = test_sym.astype("<i2", copy=False).tobytes()
    raw_rans = rans_encode(test_sym.astype(np.int16))
    raw_bytes = len(raw_rans)
    rows = []

    raw_decoded = rans_decode(raw_rans)
    rows.append(_metric("Raw + 12-bit rANS", None, len(raw_rans), raw_bytes,
                        test_sym, np.array_equal(raw_decoded, test_sym)))

    delta = np.diff(test_sym)
    delta_stream = rans_encode(delta.astype(np.int16))
    delta_decoded = rans_decode(delta_stream).astype(np.int64)
    delta_exact = np.r_[test_sym[0], test_sym[0] + np.cumsum(delta_decoded)]
    rows.append(_metric("Delta + 12-bit rANS", float(np.mean(np.diff(test)**2)),
                        len(delta_stream)+2, raw_bytes, delta, np.array_equal(delta_exact, test_sym)))

    zstd_stream = zstd.ZstdCompressor().compress(raw_payload)
    zstd_exact = np.frombuffer(zstd.ZstdDecompressor().decompress(zstd_stream), dtype="<i2")
    rows.append(_metric("Zstandard", None, len(zstd_stream), raw_bytes, test_sym,
                        np.array_equal(zstd_exact, test_sym)))
    lz4_stream = lz4.frame.compress(raw_payload)
    lz4_exact = np.frombuffer(lz4.frame.decompress(lz4_stream), dtype="<i2")
    rows.append(_metric("LZ4", None, len(lz4_stream), raw_bytes, test_sym,
                        np.array_equal(lz4_exact, test_sym)))

    ar_w = fit_ar8_delta(train_sym)
    ar_pred = ar8_delta_predict(test_sym, ar_w)
    ar_resid = delta[7:] - np.rint(ar_pred).astype(np.int64)
    ar_stream = rans_encode(ar_resid.astype(np.int16))
    ar_recovered = np.r_[test_sym[:8], test_sym[7] + np.cumsum(
        np.rint(ar_pred).astype(np.int64) + rans_decode(ar_stream).astype(np.int64))]
    ar_mse = float(np.mean(((delta[7:] - ar_pred)*Q_STEP)**2))
    rows.append(_metric("Linear AR(8) + 12-bit rANS", ar_mse, len(ar_stream)+16,
                        raw_bytes, ar_resid, np.array_equal(ar_recovered, test_sym)))

    esn_train = digital_esn_features(train, n_nodes=64, seed=seed+1)
    esn_test = digital_esn_features(test, n_nodes=64, seed=seed+1)
    esn_pred = predict(esn_test[:-1], fit_ridge(esn_train[:-1], np.diff(train)))
    esn_resid = delta - np.rint(esn_pred/Q_STEP).astype(np.int64)
    esn_stream = rans_encode(esn_resid.astype(np.int16))
    esn_delta = np.rint(esn_pred/Q_STEP).astype(np.int64)+rans_decode(esn_stream).astype(np.int64)
    esn_exact = np.r_[test_sym[0], test_sym[0]+np.cumsum(esn_delta)]
    esn_mse = float(np.mean((np.diff(test)-esn_pred)**2))
    rows.append(_metric("Digital ESN N=64 + 12-bit rANS", esn_mse, len(esn_stream)+2,
                        raw_bytes, esn_resid, np.array_equal(esn_exact, test_sym)))

    reservoir = PhotonicReservoirCMT(64, seed=seed, hardware_realistic=True)
    features_train = run_reservoir_ts(reservoir, train, input_scale=INPUT_SCALE,
                                      noise_snr_db=35., seed=seed+2)
    features_test = run_reservoir_ts(reservoir, test, input_scale=INPUT_SCALE,
                                     noise_snr_db=35., seed=seed+3)
    features_train, features_test = adc_quantize_features(features_train, features_test, bits=8)
    photo_pred = predict(features_test[:-1], fit_ridge(features_train[:-1], np.diff(train)))
    photo_resid = delta - np.rint(photo_pred/Q_STEP).astype(np.int64)
    photo_stream = rans_encode(photo_resid.astype(np.int16))
    photo_delta = np.rint(photo_pred/Q_STEP).astype(np.int64)+rans_decode(photo_stream).astype(np.int64)
    photo_exact = np.r_[test_sym[0], test_sym[0]+np.cumsum(photo_delta)]
    photo_mse = float(np.mean((np.diff(test)-photo_pred)**2))
    rows.append(_metric("Hardware photonic N=64, 8-bit ADC + noise", photo_mse,
                        len(photo_stream)+2, raw_bytes, photo_resid,
                        np.array_equal(photo_exact, test_sym)))

    layered = encode_layered(photo_pred/Q_STEP, delta, test_sym[0], Q_STEP, raw_bytes)
    l2r_residual = delta - np.rint(photo_pred/Q_STEP).astype(np.int64)
    l2r_escapes = sum(int(np.count_nonzero((((np.asarray(x, dtype=np.int32)<<1)
                         ^ (np.asarray(x, dtype=np.int32)>>15)).astype(np.uint32)) > 254))
                      for x in (l2r_residual,))
    rows.append({"name": "L2R1 progressive (full layers)", "mse": layered["preview_mse"],
                 "bytes": layered["full_bytes"], "ratio": layered["full_ratio"],
                 "escapes": l2r_escapes, "verified": layered["verified"]})

    if not all(row["verified"] for row in rows):
        raise RuntimeError("At least one telemetry lossless reconstruction check failed")
    _append_results(rows, source, len(train), len(test), layered)
    _save_comparison_plot(rows, test, photo_pred)
    print(f"=== Real-world high-speed telemetry benchmark ({source}; {len(train)} train / {len(test)} test) ===")
    print(f"{'Method':46s} {'Test MSE':>12s} {'Ratio':>9s} {'Bytes':>8s} {'Escapes':>8s} {'Lossless':>9s}")
    for row in rows:
        mse = "—" if row["mse"] is None else f"{row['mse']:.6g}"
        print(f"{row['name']:46s} {mse:>12s} {row['ratio']:9.3f} {row['bytes']:8d} {row['escapes']:8d} {str(row['verified']):>9s}")
    print(f"L2R1 preview MSE={layered['preview_mse']:.7g}; full lossless={layered['verified']}")
    return rows


def _append_results(rows, source, ntrain, ntest, layered):
    path = Path("results.txt")
    prior = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "=== Real-world high-speed telemetry benchmark ==="
    section = [marker, f"Dataset: {source}; chronological split: {ntrain} train / {ntest} test (80/20)",
               "Method | Test MSE | Compression Ratio | Encoded Bytes | Escape Symbols | Lossless_Verified",
               "---|---:|---:|---:|---:|:---:"]
    for row in rows:
        mse = "—" if row["mse"] is None else f"{row['mse']:.8g}"
        section.append(f"{row['name']} | {mse} | {row['ratio']:.4f}x | {row['bytes']} | {row['escapes']} | {row['verified']}")
    section.append(f"L2R1 preview: {layered['base_bytes']} bytes, {layered['preview_ratio']:.4f}x, MSE={layered['preview_mse']:.8g}; full stream {layered['full_bytes']} bytes, Lossless_Verified={layered['verified']}")
    updated = prior.split(marker)[0].rstrip() + "\n\n" + "\n".join(section) + "\n"
    path.write_text(updated, encoding="utf-8")


def _save_comparison_plot(rows, test, photo_pred):
    names = [r["name"] for r in rows]
    ratios = [r["ratio"] for r in rows]
    mse_rows = [(r["name"], r["mse"]) for r in rows if r["mse"] is not None]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    axes[0, 0].barh(names, ratios, color="#1768ac")
    axes[0, 0].set_xlabel("Compression ratio (rANS raw baseline / encoded bytes)")
    axes[0, 0].set_title("Telemetry compression comparison")
    axes[0, 0].grid(axis="x", alpha=.25)
    axes[0, 1].barh([x[0] for x in mse_rows], [x[1] for x in mse_rows], color="#d1495b")
    axes[0, 1].set_xlabel("Test MSE (signal units)"); axes[0, 1].set_title("Predictor / preview MSE")
    axes[0, 1].grid(axis="x", alpha=.25)
    count = min(500, len(test)-1, len(photo_pred))
    axes[1, 0].plot(np.arange(count), test[1:count+1], label="Telemetry (next sample)", lw=1.2)
    axes[1, 0].plot(np.arange(count), test[:count] + photo_pred[:count],
                    label="Photonic one-step-ahead prediction", lw=1.0)
    axes[1, 0].set_title("Held-out telemetry and photonic prediction")
    axes[1, 0].set_xlabel("Chronological test sample"); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(alpha=.25)
    axes[1, 1].axis("off")
    axes[1, 1].text(.02, .98, "All encoded streams are checked for exact symbol reconstruction.\n"
                    "Photonic readout: N=64, 8-bit ADC, 35 dB feature noise.\n"
                    "L2R1 lossless status applies after decoding base + enhancement.",
                    va="top", fontsize=11, linespacing=1.6)
    fig.suptitle("Real-world High-speed Telemetry Benchmark", fontsize=15, weight="bold")
    fig.savefig("telemetry_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_telemetry_benchmark()
