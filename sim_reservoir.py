"""Photonic reservoir compression benchmark with hardware and digital baselines."""
import struct
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 2.998e8
LAMBDA = 1550e-9
Q = 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)
RANS_SCALE_BITS = 12
RANS_M = 1 << RANS_SCALE_BITS
RANS_BYTE_L = 1 << 23
RANS_ESCAPE = 255
RANS_DIRECT_MAX = RANS_ESCAPE - 1
RIDGE_LAM_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

# ARCHITECTURE.md specifies a 10–50 mW pump, 1–10 uW detector optical power,
# and 10 GSPS ADC, but not electrical ADC/laser-wall-plug or MAC energy. These
# documented benchmark assumptions make estimates reproducible, not measured.
PHOTONIC_PUMP_W = 10e-3
GE_PD_ADC_W = 100e-3  # assumed combined Ge-PD/TIA/10-GSPS ADC electrical power
DIGITAL_MAC_PJ = 0.1  # assumed energy per multiply-accumulate
SYMBOL_RATE = 10e9


class PhotonicReservoirCMT:
    """Vectorized parallel-bus reservoir; optionally include thermal drift."""
    def __init__(self, N, kappa_Hz=5e9, gamma=0.05, tau=TAU, dt=2e-12,
                 seed=42, leak=0.1, fsr_Hz=300e9, loss_db_per_node=0.1,
                 max_pump_compensation_db=6.0, bus_spacing_m=50e-6,
                 effective_index=1.9, hardware_realistic=False):
        if N < 1:
            raise ValueError("N must be positive")
        rng = np.random.default_rng(seed)
        self.N, self.dt, self.tau = N, dt, tau
        self.gamma, self.leak = gamma, leak
        offsets_hz = np.linspace(-fsr_Hz / 2, fsr_Hz / 2, N)
        offsets_hz += rng.normal(0.0, fsr_Hz / max(100.0 * N, 1.0), N)
        detuning = 2 * np.pi * offsets_hz
        if hardware_realistic:
            # Cavity angular linewidth is approximately 1/tau (HWHM scale).
            detuning += rng.normal(0.0, 0.02 / tau, N)
        self.detuning = detuning
        self.kappa_i = 2 * np.pi * kappa_Hz * rng.uniform(0.8, 1.2, N)
        z = np.arange(N, dtype=np.float64) * bus_spacing_m
        self.phase = (2 * np.pi * effective_index / LAMBDA) * z
        total_loss_db = loss_db_per_node * max(N - 1, 0)
        self.bus_gain = 10.0 ** (min(total_loss_db, max_pump_compensation_db) / 20.0)
        self.bus_attenuation = 10.0 ** (-loss_db_per_node * np.arange(N) / 20.0)
        self.bus_drive = (np.sqrt(self.kappa_i) * self.bus_attenuation
                          * self.bus_gain * np.exp(1j * self.phase))
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        self.a.fill(0.0)

    def _da(self, a, u):
        return ((-1.0 / self.tau + 1j * self.detuning) * a
                + 1j * self.gamma * np.abs(a) ** 2 * a + self.bus_drive * u)

    def step(self, u):
        a = self.a
        k1 = self._da(a, u)
        k2 = self._da(a + 0.5 * self.dt * k1, u)
        k3 = self._da(a + 0.5 * self.dt * k2, u)
        k4 = self._da(a + self.dt * k3, u)
        a_next = a + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.a = (1.0 - self.leak) * a + self.leak * a_next
        return np.concatenate((self.a.real, self.a.imag, np.abs(self.a) ** 2))


def run_reservoir_ts(res, signal, spb, input_scale, noise_snr_db=None, seed=0):
    res.reset()
    S = np.empty((len(signal), 3 * res.N), dtype=np.float32)
    for i, val in enumerate(signal):
        for _ in range(spb):
            features = res.step(val * input_scale)
        S[i] = features
    if noise_snr_db is not None:
        rng = np.random.default_rng(seed)
        rms = np.sqrt(np.mean(S.astype(np.float64) ** 2, axis=0, keepdims=True))
        S += rng.normal(0.0, rms / (10.0 ** (noise_snr_db / 20.0)), S.shape).astype(np.float32)
    if not np.isfinite(S).all():
        raise ValueError("Reservoir state contains non-finite values")
    return S


def adc_quantize_features(train, test, bits=8):
    """Uniform per-channel ADC quantizer calibrated from training observations."""
    levels = 1 << bits
    low, high = train.min(axis=0), train.max(axis=0)
    span = high - low
    span[span < 1e-12] = 1.0
    def convert(values):
        code = np.rint(np.clip((values - low) / span, 0.0, 1.0) * (levels - 1))
        return (low + code * span / (levels - 1)).astype(np.float32)
    return convert(train), convert(test)


def _ridge_fit_svd(S, y, lam):
    S, y = np.asarray(S, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mean, std = S.mean(axis=0), S.std(axis=0)
    std[std < 1e-12] = 1.0
    X, y_mean = (S - mean) / std, float(y.mean())
    U, singular, Vh = np.linalg.svd(X, full_matrices=False)
    coefficients = Vh.T @ ((singular / (singular**2 + lam)) * (U.T @ (y - y_mean)))
    return np.concatenate((coefficients, [y_mean])), mean, std


def fit_ridge(S, y, lam_grid=RIDGE_LAM_GRID, validation_fraction=0.2):
    S, y = np.asarray(S), np.asarray(y)
    if S.ndim != 2 or y.ndim != 1 or len(S) != len(y) or len(y) < 5:
        raise ValueError("Expected matching 2-D features and 1-D target with >=5 samples")
    end = min(max(2, int(len(y) * (1.0 - validation_fraction))), len(y) - 1)
    a, b = S[:end].astype(np.float64), y[:end].astype(np.float64)
    mean, std = a.mean(axis=0), a.std(axis=0)
    std[std < 1e-12] = 1.0
    X = (a - mean) / std
    U, singular, Vh = np.linalg.svd(X, full_matrices=False)
    projected_y = U.T @ (b - b.mean())
    X_val = (S[end:].astype(np.float64) - mean) / std
    best_lam, best_mse = None, np.inf
    for lam in lam_grid:
        coeff = Vh.T @ ((singular / (singular**2 + lam)) * projected_y)
        mse = np.mean((y[end:] - (X_val @ coeff + b.mean())) ** 2)
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    return _ridge_fit_svd(S, y, best_lam)


def predict(S, w, mean, std):
    X = (np.asarray(S, dtype=np.float64) - mean) / std
    return np.hstack((X, np.ones((len(X), 1)))) @ w


def quantize(x, q_step):
    values = np.rint(np.asarray(x, dtype=np.float64) / q_step)
    if not np.isfinite(values).all() or np.any(values < -32768) or np.any(values > 32767):
        raise ValueError("Values cannot be represented as signed int16")
    return values.astype(np.int16)


def _zigzag_encode(values):
    x = np.asarray(values, dtype=np.int32)
    return ((x << 1) ^ (x >> 15)).astype(np.uint32)


def _zigzag_decode(values):
    z = np.asarray(values, dtype=np.int32)
    return ((z >> 1) ^ -(z & 1)).astype(np.int16)


def _normalized_frequencies(tokens):
    counts = np.bincount(tokens, minlength=RANS_ESCAPE + 1).astype(np.int64)
    active = np.flatnonzero(counts)
    if len(active) > RANS_M:
        raise ValueError("Alphabet exceeds 12-bit rANS probability scale")
    frequencies = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    frequencies[active] = 1
    remaining = RANS_M - len(active)
    if remaining:
        scaled = remaining * counts[active] / counts[active].sum()
        whole = np.floor(scaled).astype(np.int64)
        frequencies[active] += whole
        left = remaining - int(whole.sum())
        if left:
            order = np.argsort(-(scaled - whole), kind="stable")
            frequencies[active[order[:left]]] += 1
    assert int(frequencies.sum()) == RANS_M
    return active, frequencies


def rans_encode(values):
    source = np.asarray(values)
    if source.ndim != 1 or not np.issubdtype(source.dtype, np.integer):
        raise ValueError("rANS input must be a one-dimensional integer array")
    if np.any(source < -32768) or np.any(source > 32767):
        raise ValueError("rANS input values must fit signed int16")
    source = source.astype(np.int16, copy=False)
    zigzag = _zigzag_encode(source)
    tokens = np.where(zigzag <= RANS_DIRECT_MAX, zigzag, RANS_ESCAPE).astype(np.uint8)
    escapes = zigzag[tokens == RANS_ESCAPE].astype(np.uint16)
    active, frequencies = _normalized_frequencies(tokens)
    cumulative, running = np.zeros(RANS_ESCAPE + 1, dtype=np.int64), 0
    for symbol in active:
        cumulative[symbol], running = running, running + int(frequencies[symbol])
    state, emitted = RANS_BYTE_L, bytearray()
    for symbol in tokens[::-1]:
        symbol = int(symbol)
        frequency = int(frequencies[symbol])
        threshold = ((RANS_BYTE_L >> RANS_SCALE_BITS) << 8) * frequency
        while state >= threshold:
            emitted.append(state & 0xFF)
            state >>= 8
        state = ((state // frequency) << RANS_SCALE_BITS) + (state % frequency) + int(cumulative[symbol])
    stream = state.to_bytes(4, "big") + bytes(reversed(emitted))
    header = struct.pack(">4sIHI", b"R12A", len(source), len(active), len(stream))
    table = b"".join(bytes([int(s)]) + int(frequencies[s]).to_bytes(2, "big") for s in active)
    return header + table + stream + escapes.astype(">u2", copy=False).tobytes()


def rans_decode(encoded):
    view = memoryview(encoded)
    hs = struct.calcsize(">4sIHI")
    if len(view) < hs:
        raise ValueError("Truncated rANS header")
    magic, count, table_count, stream_size = struct.unpack(">4sIHI", view[:hs])
    if magic != b"R12A" or table_count > RANS_ESCAPE + 1:
        raise ValueError("Invalid rANS stream header")
    offset = hs
    if len(view) < offset + table_count * 3 + stream_size:
        raise ValueError("Truncated rANS table or payload")
    frequencies = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    for _ in range(table_count):
        symbol = int(view[offset]); frequency = int.from_bytes(view[offset + 1:offset + 3], "big")
        if frequency == 0 or frequencies[symbol] != 0:
            raise ValueError("Invalid rANS frequency table entry")
        frequencies[symbol] = frequency; offset += 3
    if int(frequencies.sum()) != RANS_M:
        raise ValueError("rANS frequencies do not sum to 4096")
    cumulative, running = np.zeros(RANS_ESCAPE + 1, dtype=np.int64), 0
    slots = np.empty(RANS_M, dtype=np.uint8)
    for symbol in np.flatnonzero(frequencies):
        cumulative[symbol] = running
        slots[running:running + int(frequencies[symbol])] = symbol
        running += int(frequencies[symbol])
    stream_end = offset + stream_size
    stream = view[offset:stream_end]
    if len(stream) < 4:
        raise ValueError("Truncated rANS state")
    state, stream_offset = int.from_bytes(stream[:4], "big"), 4
    tokens = np.empty(count, dtype=np.uint8)
    for i in range(count):
        slot = state & (RANS_M - 1); symbol = int(slots[slot])
        state = int(frequencies[symbol]) * (state >> RANS_SCALE_BITS) + slot - int(cumulative[symbol])
        while state < RANS_BYTE_L:
            if stream_offset >= len(stream):
                raise ValueError("Truncated rANS renormalization data")
            state = (state << 8) | int(stream[stream_offset]); stream_offset += 1
        tokens[i] = symbol
    escape_count = int(np.count_nonzero(tokens == RANS_ESCAPE))
    if len(view) != stream_end + 2 * escape_count:
        raise ValueError("Invalid rANS escape payload size")
    escapes = np.frombuffer(view[stream_end:], dtype=">u2").astype(np.uint32)
    zigzag = tokens.astype(np.uint32); mask = tokens == RANS_ESCAPE
    if escape_count:
        zigzag[mask] = escapes
    return _zigzag_decode(zigzag)


def mackey_glass(length=4000, tau=17, beta=0.2, gamma=0.1, n=10,
                 transient=1000, seed=42, sensor_noise=0.002):
    total = length + transient
    x = np.full(total + 1, 1.2, dtype=np.float64)
    for t in range(total):
        delayed = x[t - tau] if t >= tau else x[0]
        x[t + 1] = x[t] + beta * delayed / (1.0 + delayed**n) - gamma * x[t]
    clean = x[transient + 1:transient + length + 1]
    clean = 2.0 * (clean - clean.min()) / (clean.max() - clean.min()) - 1.0
    return np.clip(clean + np.random.default_rng(seed).normal(0, sensor_noise, length), -1, 1).astype(np.float32)


def with_anchor(encoded, anchor):
    return len(encoded) + np.asarray([anchor], dtype=np.int16).nbytes


def encode_prediction_residual(pred_delta, true_delta_symbols, first_symbol):
    pred_symbols = np.rint(pred_delta).astype(np.int64)
    residual = np.asarray(true_delta_symbols, dtype=np.int64) - pred_symbols
    if np.any(residual < -32768) or np.any(residual > 32767):
        raise ValueError("Prediction residuals exceed signed int16")
    encoded = rans_encode(residual.astype(np.int16))
    recovered = pred_symbols + rans_decode(encoded).astype(np.int64)
    assert np.array_equal(recovered, true_delta_symbols)
    return pred_symbols, residual, with_anchor(encoded, first_symbol)


def fit_ar8(train_symbols):
    values = np.asarray(train_symbols, dtype=np.float64)
    X = np.array([values[i-8:i][::-1] for i in range(8, len(values))])
    y = np.diff(values)[7:]
    return np.linalg.lstsq(np.column_stack((X, np.ones(len(X)))), y, rcond=None)[0]


def ar8_predict(test_symbols, weights):
    vals = np.asarray(test_symbols, dtype=np.float64)
    return np.array([np.r_[vals[i-8:i][::-1], 1.0] @ weights for i in range(8, len(vals))])


def fit_digital_esn(train_symbols, N=64, seed=2026):
    """Digital tanh ESN trained to predict next quantized-symbol delta."""
    x = np.asarray(train_symbols, dtype=np.float64) / 400.0
    rng = np.random.default_rng(seed)
    win = rng.uniform(-0.5, 0.5, N)
    W = rng.normal(0, 1, (N, N))
    radius = max(abs(np.linalg.eigvals(W)))
    W *= 0.9 / radius
    states, state = np.empty((len(x)-1, N)), np.zeros(N)
    for i in range(len(x)-1):
        state = np.tanh(W @ state + win * x[i])
        states[i] = state
    target = np.diff(x) * 400.0
    w, mean, std = fit_ridge(states[10:], target[10:])
    return win, W, w, mean, std


def digital_esn_predict(test_symbols, model):
    win, W, w, mean, std = model
    x = np.asarray(test_symbols, dtype=np.float64) / 400.0
    state = np.zeros(len(win)); predictions = []
    for value in x[:-1]:
        state = np.tanh(W @ state + win * value)
        predictions.append(predict(state[None, :], w, mean, std)[0])
    return np.asarray(predictions)


def energy_per_bit(kind, N, input_bits):
    if kind == "photonic":
        joules_per_symbol = (PHOTONIC_PUMP_W + GE_PD_ADC_W) / SYMBOL_RATE
    else:
        macs = 8 if kind == "ar8" else (N * N + 2 * N)
        joules_per_symbol = macs * DIGITAL_MAC_PJ * 1e-12
    return joules_per_symbol * 1e12 / input_bits


def main():
    n_steps, leak, in_scale, q_step = 4000, 0.1, 0.05, 0.005
    signal = mackey_glass(length=n_steps)
    split = len(signal) // 2
    train_sig, test_sig = signal[:split], signal[split:]
    raw_symbols = quantize(test_sig, q_step)
    raw_encoded = rans_encode(raw_symbols)
    assert np.array_equal(raw_symbols, rans_decode(raw_encoded))
    raw_bytes = len(raw_encoded)
    true_delta = np.diff(test_sig)
    true_delta_symbols = np.diff(raw_symbols.astype(np.int32)).astype(np.int64)
    delta_encoded = rans_encode(true_delta_symbols.astype(np.int16))
    delta_bytes = with_anchor(delta_encoded, raw_symbols[0])

    train_q = quantize(train_sig, q_step).astype(np.int32)
    ar_w = fit_ar8(train_q)
    ar_pred = ar8_predict(raw_symbols, ar_w)
    ar_pred_symbols, _, ar_bytes = encode_prediction_residual(ar_pred, true_delta_symbols[7:], raw_symbols[0])
    ar_mse = float(np.mean((true_delta[7:] - ar_pred * q_step) ** 2))

    esn_model = fit_digital_esn(train_q, N=64)
    esn_pred = digital_esn_predict(raw_symbols, esn_model)
    esn_pred_symbols, _, esn_bytes = encode_prediction_residual(esn_pred, true_delta_symbols, raw_symbols[0])
    esn_mse = float(np.mean((true_delta - esn_pred * q_step) ** 2))

    print("=== Mackey-Glass Photonic + Electronic Baselines / 12-bit rANS ===")
    print("Energy is estimated; ADC+TIA power and digital MAC energy are explicit assumptions.")
    print(f"{'Model':40s} {'N':>4} {'MSE':>12} {'Compression_Ratio':>19} {'Energy_pJ/bit':>15}")
    print("-" * 96)
    results = {}
    def report(name, N, mse, size, kind):
        ratio = raw_bytes / size
        e = energy_per_bit(kind, N, len(raw_symbols) * 12)
        results[name, N] = ratio
        print(f"{name:40s} {N:4d} {mse:12.7g} {ratio:19.3f} {e:15.5f}")
    report("Linear AR(8) + rANS", 8, ar_mse, ar_bytes, "ar8")
    report("Digital ESN tanh + rANS", 64, esn_mse, esn_bytes, "digital")
    report("Delta + rANS", 0, float(np.mean(true_delta**2)), delta_bytes, "digital")
    report("Raw + rANS", 0, float(np.mean(test_sig**2)), raw_bytes, "digital")

    sizes = [16, 32, 64, 128, 256]
    plot_data = {"Ideal Photonic": [], "Hardware-Realistic Photonic (8-bit ADC + Noise)": []}
    hw_trace = None
    for N in sizes:
        for hardware, label in ((False, "Ideal Photonic"), (True, "Hardware-Realistic Photonic (8-bit ADC + Noise)")):
            started = time.perf_counter()
            res = PhotonicReservoirCMT(N=N, leak=leak, seed=42, hardware_realistic=hardware)
            noise = 35.0 if hardware else None
            S_tr = run_reservoir_ts(res, train_sig, 50, in_scale, noise, seed=700 + N)
            S_te = run_reservoir_ts(res, test_sig, 50, in_scale, noise, seed=900 + N)
            if hardware:
                S_tr, S_te = adc_quantize_features(S_tr, S_te, bits=8)
            w, mean, std = fit_ridge(S_tr[:-1], np.diff(train_sig))
            pred_delta = predict(S_te[:-1], w, mean, std)
            mse = float(np.mean((true_delta - pred_delta) ** 2))
            pred_symbols, residual, size = encode_prediction_residual(
                pred_delta / q_step, true_delta_symbols, raw_symbols[0])
            plot_data[label].append(raw_bytes / size)
            report(label, N, mse, size, "photonic")
            if hardware and N == 64:
                cumulative = np.r_[raw_symbols[0], raw_symbols[0] + np.cumsum(pred_symbols)]
                hw_trace = (test_sig, cumulative.astype(np.float64) * q_step, residual)
            print(f"  N={N} elapsed={time.perf_counter()-started:.2f}s; lossless residual reconstruction verified")

    # Electronic and entropy-only baselines are repeated across N for direct comparison.
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    colors = {"Ideal Photonic": "#1768ac", "Hardware-Realistic Photonic (8-bit ADC + Noise)": "#d1495b"}
    for label, vals in plot_data.items():
        ax_a.plot(sizes, vals, marker="o", linewidth=2.2, label=label, color=colors[label])
    ax_a.plot(sizes, [raw_bytes/ar_bytes]*len(sizes), "--", marker="s", label="Linear AR(8) + rANS")
    ax_a.plot(sizes, [raw_bytes/esn_bytes]*len(sizes), "--", marker="D", label="Digital ESN (N=64) + rANS")
    ax_a.plot(sizes, [raw_bytes/delta_bytes]*len(sizes), ":", linewidth=2, label="Delta + rANS")
    ax_a.plot(sizes, [1.0]*len(sizes), ":", linewidth=2, label="Raw + rANS")
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(sizes, labels=[str(n) for n in sizes])
    ax_a.set_xlabel("Photonic reservoir size, N")
    ax_a.set_ylabel("Compression ratio (raw+rANS bytes / encoded bytes)")
    ax_a.set_title("A. Compression performance (lossless reconstruction)")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=8, loc="best")

    if hw_trace is not None:
        truth, prediction, residual = hw_trace
        idx = np.arange(min(200, len(truth), len(prediction)))
        ax_b.plot(idx, truth[idx], color="#222222", linewidth=1.8, label="Ground truth")
        ax_b.plot(idx, prediction[idx], color="#d1495b", linewidth=1.5, label="Hardware-realistic prediction (N=64)")
        ax_b.set_xlabel("Test step")
        ax_b.set_ylabel("Signal amplitude")
        ax_b.set_title("B. Hardware-realistic prediction and residual")
        ax_b.grid(True, alpha=0.25)
        ax_res = ax_b.twinx()
        ax_res.plot(idx, (truth[:len(idx)] - prediction[:len(idx)]), color="#1768ac",
                        linewidth=1.0, alpha=0.8, label="Prediction error")
        ax_res.set_ylabel("Ground truth − prediction")
        lines = ax_b.get_lines() + ax_res.get_lines()
        ax_b.legend(lines, [line.get_label() for line in lines], fontsize=8, loc="upper right")
    fig.suptitle("Photonic Reservoir Compression Benchmark", fontsize=14, fontweight="bold")
    fig.savefig("benchmark_plots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved publication-quality figure: benchmark_plots.png (300 DPI)")


if __name__ == "__main__":
    main()
