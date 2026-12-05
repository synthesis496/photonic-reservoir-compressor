import struct
import time
import numpy as np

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


class PhotonicReservoirCMT:
    """Vectorized parallel-bus reservoir with diverse microring nodes.

    This reduced-order model treats the bus as an undepleted, unidirectional
    pump. Per-node attenuation is retained, while common pump compensation is
    capped to prevent the near-bus rings from receiving N-dependent gain.
    """

    def __init__(self, N, kappa_Hz=5e9, gamma=0.05, tau=TAU,
                 dt=2e-12, seed=42, leak=0.1, fsr_Hz=300e9,
                 loss_db_per_node=0.1, max_pump_compensation_db=6.0,
                 bus_spacing_m=50e-6, effective_index=1.9):
        if N < 1:
            raise ValueError("N must be positive")
        rng = np.random.default_rng(seed)
        self.N, self.dt, self.tau = N, dt, tau
        self.gamma = gamma
        self.leak = leak
        offsets_hz = np.linspace(-fsr_Hz / 2, fsr_Hz / 2, N)
        offsets_hz += rng.normal(0.0, fsr_Hz / max(100.0 * N, 1.0), N)
        self.detuning = 2 * np.pi * offsets_hz
        self.kappa_i = 2 * np.pi * kappa_Hz * rng.uniform(0.8, 1.2, N)
        z = np.arange(N, dtype=np.float64) * bus_spacing_m
        beta = 2 * np.pi * effective_index / LAMBDA
        self.phase = beta * z

        self.loss_db_per_node = loss_db_per_node
        total_loss_db = loss_db_per_node * max(N - 1, 0)
        # Cap common gain (6 dB by default); uncapped compensation caused
        # early-node drive to grow exponentially with reservoir size.
        self.pump_compensation_db = min(total_loss_db, max_pump_compensation_db)
        self.bus_gain = 10.0 ** (self.pump_compensation_db / 20.0)
        self.bus_attenuation = 10.0 ** (
            -loss_db_per_node * np.arange(N, dtype=np.float64) / 20.0)
        self.bus_drive = (np.sqrt(self.kappa_i) * self.bus_attenuation
                          * self.bus_gain * np.exp(1j * self.phase))
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        self.a.fill(0.0)

    def _da(self, a, u):
        return ((-1.0 / self.tau + 1j * self.detuning) * a
                + 1j * self.gamma * np.abs(a) ** 2 * a
                + self.bus_drive * u)

    def step(self, u):
        a = self.a
        k1 = self._da(a, u)
        k2 = self._da(a + 0.5 * self.dt * k1, u)
        k3 = self._da(a + 0.5 * self.dt * k2, u)
        k4 = self._da(a + self.dt * k3, u)
        a_next = a + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.a = (1.0 - self.leak) * a + self.leak * a_next
        return np.concatenate((self.a.real, self.a.imag, np.abs(self.a) ** 2))


def run_reservoir_ts(res, signal, spb, input_scale):
    res.reset()
    S = np.empty((len(signal), 3 * res.N), dtype=np.float32)
    for i, val in enumerate(signal):
        for _ in range(spb):
            features = res.step(val * input_scale)
        S[i] = features
    assert np.isfinite(S).all(), "Reservoir state contains non-finite values"
    return S


def _ridge_fit_svd(S, y, lam):
    """Fit normalized ridge regression, leaving the intercept unpenalized."""
    S = np.asarray(S, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = S.mean(axis=0)
    std = S.std(axis=0)
    std[std < 1e-12] = 1.0
    X = (S - mean) / std
    y_mean = float(y.mean())
    y_centered = y - y_mean
    U, singular, Vh = np.linalg.svd(X, full_matrices=False)
    coefficients = Vh.T @ ((singular / (singular**2 + lam)) * (U.T @ y_centered))
    weights = np.concatenate((coefficients, [y_mean]))
    return weights, mean, std


def fit_ridge(S, y, lam_grid=RIDGE_LAM_GRID, validation_fraction=0.2):
    """Select ridge strength on a chronological holdout, then refit all data."""
    S = np.asarray(S)
    y = np.asarray(y)
    if S.ndim != 2 or y.ndim != 1 or len(S) != len(y):
        raise ValueError("S must be 2-D and y must be a matching 1-D target")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(y) < 5:
        raise ValueError("At least five samples are required for validation")

    fit_end = max(2, int(len(y) * (1.0 - validation_fraction)))
    fit_end = min(fit_end, len(y) - 1)
    S_fit, y_fit = S[:fit_end], y[:fit_end]
    S_val, y_val = S[fit_end:], y[fit_end:]

    mean = S_fit.astype(np.float64).mean(axis=0)
    std = S_fit.astype(np.float64).std(axis=0)
    std[std < 1e-12] = 1.0
    X_fit = (S_fit.astype(np.float64) - mean) / std
    y_mean = float(y_fit.mean())
    y_centered = y_fit.astype(np.float64) - y_mean
    U, singular, Vh = np.linalg.svd(X_fit, full_matrices=False)
    projected_y = U.T @ y_centered
    X_val = (S_val.astype(np.float64) - mean) / std

    best_lam = None
    best_mse = np.inf
    for lam in lam_grid:
        coefficients = Vh.T @ ((singular / (singular**2 + lam)) * projected_y)
        validation_prediction = X_val @ coefficients + y_mean
        validation_mse = float(np.mean((y_val - validation_prediction) ** 2))
        if validation_mse < best_mse:
            best_mse, best_lam = validation_mse, lam

    # Refit on the complete training sequence at the validation-selected lambda.
    weights, mean, std = _ridge_fit_svd(S, y, best_lam)
    return weights, mean, std


def predict(S, w, mean, std):
    S_norm = (np.asarray(S, dtype=np.float64) - mean) / std
    X = np.hstack((S_norm, np.ones((len(S_norm), 1), dtype=np.float64)))
    return X @ w


def quantize(x, q_step):
    values = np.rint(np.asarray(x, dtype=np.float64) / q_step)
    if not np.isfinite(values).all():
        raise ValueError("Cannot quantize non-finite values")
    if np.any(values < -32768) or np.any(values > 32767):
        raise ValueError("Quantized values exceed signed int16")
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
    """Encode signed int16 symbols with a serialized 12-bit rANS model."""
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
    cumulative = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    running = 0
    for symbol in active:
        cumulative[symbol] = running
        running += int(frequencies[symbol])

    state = RANS_BYTE_L
    emitted = bytearray()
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
    table = b"".join(bytes([int(s)]) + int(frequencies[s]).to_bytes(2, "big")
                     for s in active)
    return header + table + stream + escapes.astype(">u2", copy=False).tobytes()


def rans_decode(encoded):
    """Decode an rANS stream emitted by :func:`rans_encode`."""
    view = memoryview(encoded)
    header_size = struct.calcsize(">4sIHI")
    if len(view) < header_size:
        raise ValueError("Truncated rANS header")
    magic, count, table_count, stream_size = struct.unpack(">4sIHI", view[:header_size])
    if magic != b"R12A" or table_count > RANS_ESCAPE + 1:
        raise ValueError("Invalid rANS stream header")
    offset = header_size
    if len(view) < offset + table_count * 3 + stream_size:
        raise ValueError("Truncated rANS table or payload")
    frequencies = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    for _ in range(table_count):
        symbol = int(view[offset])
        frequency = int.from_bytes(view[offset + 1:offset + 3], "big")
        if frequency == 0 or frequencies[symbol] != 0:
            raise ValueError("Invalid rANS frequency table entry")
        frequencies[symbol] = frequency
        offset += 3
    if int(frequencies.sum()) != RANS_M:
        raise ValueError("rANS frequencies do not sum to 4096")
    cumulative = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    running = 0
    for symbol in np.flatnonzero(frequencies):
        cumulative[symbol] = running
        running += int(frequencies[symbol])
    slots = np.empty(RANS_M, dtype=np.uint8)
    for symbol in np.flatnonzero(frequencies):
        start = int(cumulative[symbol])
        slots[start:start + int(frequencies[symbol])] = symbol

    stream_end = offset + stream_size
    stream = view[offset:stream_end]
    if len(stream) < 4:
        raise ValueError("Truncated rANS state")
    state = int.from_bytes(stream[:4], "big")
    stream_offset = 4
    tokens = np.empty(count, dtype=np.uint8)
    for i in range(count):
        slot = state & (RANS_M - 1)
        symbol = int(slots[slot])
        state = (int(frequencies[symbol]) * (state >> RANS_SCALE_BITS)
                 + slot - int(cumulative[symbol]))
        while state < RANS_BYTE_L:
            if stream_offset >= len(stream):
                raise ValueError("Truncated rANS renormalization data")
            state = (state << 8) | int(stream[stream_offset])
            stream_offset += 1
        tokens[i] = symbol

    escape_count = int(np.count_nonzero(tokens == RANS_ESCAPE))
    if len(view) != stream_end + 2 * escape_count:
        raise ValueError("Invalid rANS escape payload size")
    escapes = np.frombuffer(view[stream_end:], dtype=">u2").astype(np.uint32)
    zigzag = tokens.astype(np.uint32)
    escape_mask = tokens == RANS_ESCAPE
    if escape_count:
        zigzag[escape_mask] = escapes
    return _zigzag_decode(zigzag)


def mackey_glass(length=4000, tau=17, beta=0.2, gamma=0.1, n=10,
                 transient=1000, seed=42, sensor_noise=0.002):
    """Generate a normalized discrete Mackey-Glass sequence with sensor noise."""
    total = length + transient
    x = np.full(total + 1, 1.2, dtype=np.float64)
    for t in range(total):
        delayed = x[t - tau] if t >= tau else x[0]
        x[t + 1] = x[t] + beta * delayed / (1.0 + delayed**n) - gamma * x[t]
    clean = x[transient + 1:transient + length + 1]
    clean = 2.0 * (clean - clean.min()) / (clean.max() - clean.min()) - 1.0
    rng = np.random.default_rng(seed)
    return np.clip(clean + rng.normal(0.0, sensor_noise, length), -1.0, 1.0).astype(np.float32)


def _with_anchor_bytes(encoded, anchor):
    return len(encoded) + np.asarray([anchor], dtype=np.int16).nbytes


def main():
    n_steps, leak, in_scale, q_step = 4000, 0.1, 0.05, 0.005
    signal = mackey_glass(length=n_steps, tau=17, beta=0.2, gamma=0.1,
                          n=10, sensor_noise=0.002)
    split = len(signal) // 2
    train_sig, test_sig = signal[:split], signal[split:]
    raw_symbols = quantize(test_sig, q_step)
    raw_encoded = rans_encode(raw_symbols)
    assert np.array_equal(raw_symbols, rans_decode(raw_encoded))
    raw_bytes = len(raw_encoded)

    delta_symbols = np.diff(raw_symbols.astype(np.int32))
    if np.any(delta_symbols < -32768) or np.any(delta_symbols > 32767):
        raise ValueError("First-order deltas exceed signed int16")
    delta_symbols = delta_symbols.astype(np.int16)
    delta_encoded = rans_encode(delta_symbols)
    decoded_delta = rans_decode(delta_encoded)
    delta_reconstruction = np.concatenate((
        raw_symbols[:1], raw_symbols[:1].astype(np.int32)
        + np.cumsum(decoded_delta.astype(np.int32))))
    assert np.array_equal(raw_symbols, delta_reconstruction.astype(np.int16))
    delta_bytes = _with_anchor_bytes(delta_encoded, raw_symbols[0])

    print("=== Mackey-Glass Parallel-Bus Reservoir + 12-bit rANS ===")
    print(f"Steps: {n_steps} | tau=17, beta=0.2, gamma=0.1, n=10 | "
          f"sensor sigma=0.002 | leak={leak} | in_scale={in_scale} | q_step={q_step}")
    print(f"Ridge validation: last 20% of train; lambda candidates={list(RIDGE_LAM_GRID)}")
    print(f"Bus attenuation: 0.1 dB/node; common compensation capped at 6 dB")
    print(f"{'N':>3} | {'Raw_rANS_bytes':>14} | {'Delta_rANS_bytes':>16} | "
          f"{'AI_rANS_bytes':>13} | {'MSE':>11} | {'Compression_Ratio':>17} | "
          f"{'Lossless_Verified':>17} | {'Elapsed_sec':>11}")
    print("-" * 126)

    for N in [16, 32, 64, 128, 256]:
        started = time.perf_counter()
        res = PhotonicReservoirCMT(N=N, leak=leak, seed=42)
        S_tr = run_reservoir_ts(res, train_sig, spb=50, input_scale=in_scale)
        S_te = run_reservoir_ts(res, test_sig, spb=50, input_scale=in_scale)
        train_delta = np.diff(train_sig)
        w, mean, std = fit_ridge(S_tr[:-1], train_delta)
        pred_delta = predict(S_te[:-1], w, mean, std)
        true_delta = np.diff(test_sig)
        mse = float(np.mean((true_delta - pred_delta) ** 2))

        pred_delta_symbols = np.rint(pred_delta / q_step).astype(np.int64)
        true_delta_symbols = np.diff(raw_symbols.astype(np.int32)).astype(np.int64)
        residual = true_delta_symbols - pred_delta_symbols
        if np.any(residual < -32768) or np.any(residual > 32767):
            raise ValueError("AI residuals exceed signed int16")
        residual = residual.astype(np.int16)
        ai_encoded = rans_encode(residual)
        decoded_residual = rans_decode(ai_encoded)
        ai_reconstruction = np.concatenate((
            raw_symbols[:1], raw_symbols[:1].astype(np.int32)
            + np.cumsum(pred_delta_symbols + decoded_residual.astype(np.int32))))
        lossless = bool(np.array_equal(raw_symbols, ai_reconstruction.astype(np.int16)))
        assert lossless, "AI residual stream did not reconstruct the quantized signal"
        ai_bytes = _with_anchor_bytes(ai_encoded, raw_symbols[0])
        elapsed = time.perf_counter() - started
        print(f"{N:>3} | {raw_bytes:>14} | {delta_bytes:>16} | {ai_bytes:>13} | "
              f"{mse:>11.7f} | {raw_bytes / ai_bytes:>17.3f} | "
              f"{str(lossless):>17} | {elapsed:>11.3f}")


if __name__ == "__main__":
    main()
