import struct
import numpy as np

C = 2.998e8
LAMBDA = 1550e-9
Q = 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)

# 12-bit rANS probability precision and a byte-renormalized 32-bit state.
RANS_SCALE_BITS = 12
RANS_M = 1 << RANS_SCALE_BITS
RANS_BYTE_L = 1 << 23
# ZigZag values [0, 254] are coded directly; 255 is the escape token.
RANS_ESCAPE = 255
RANS_DIRECT_MAX = RANS_ESCAPE - 1


class PhotonicReservoirCMT:
    def __init__(self, N, J_Hz=10e9, kappa_Hz=5e9, gamma=0.05,
                 tau=TAU, dt=2e-12, seed=42, coup_p=0.7, leak=0.3):
        rng = np.random.default_rng(seed)
        self.N, self.dt, self.tau = N, dt, tau
        self.kappa = kappa_Hz * 2 * np.pi
        self.gamma = gamma
        self.leak = leak
        J = np.zeros((N, N), dtype=np.complex128)
        for i in range(N):
            for off in [-1, 1]:
                j = (i + off) % N
                if rng.random() < coup_p:
                    J[i, j] = J_Hz * 2 * np.pi
        self.J = J
        self.detuning = rng.normal(0, 0.1e9 * 2 * np.pi, N)
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        self.a = np.zeros(self.N, dtype=np.complex128)

    def _da(self, a, u):
        return ((-1/self.tau + 1j*self.detuning) * a
                + 1j*self.gamma*np.abs(a)**2 * a
                + 1j*(self.J @ a)
                + np.sqrt(self.kappa)*u*(np.arange(self.N) == 0))

    def step(self, u):
        a = self.a
        k1 = self._da(a, u)
        k2 = self._da(a + 0.5*self.dt*k1, u)
        k3 = self._da(a + 0.5*self.dt*k2, u)
        k4 = self._da(a + self.dt*k3, u)
        a_next = a + (self.dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        self.a = (1 - self.leak) * a + self.leak * a_next
        return np.concatenate([self.a.real, self.a.imag, np.abs(self.a)**2])


def run_reservoir_ts(res, signal, spb, input_scale):
    res.reset()
    S = np.zeros((len(signal), 3 * res.N), dtype=np.float32)
    for i, val in enumerate(signal):
        u = val * input_scale
        for _ in range(spb):
            features = res.step(u)
        S[i] = features
    assert not np.isnan(S).any(), "Reservoir state contains NaN values"
    return S


def fit_ridge(S, y, lam):
    mean = np.mean(S, axis=0)
    std = np.std(S, axis=0) + 1e-12
    S_norm = (S - mean) / std
    X = np.hstack([S_norm, np.ones((len(S_norm), 1), dtype=np.float32)])
    A = X.T @ X + lam*np.eye(X.shape[1], dtype=np.float32)
    w = np.linalg.solve(A, X.T @ y.astype(np.float32))
    return w, mean, std


def predict(S, w, mean, std):
    S_norm = (S - mean) / std
    X = np.hstack([S_norm, np.ones((len(S_norm), 1), dtype=np.float32)])
    return X @ w


def quantize(x, q_step):
    """Uniformly quantize finite values to signed int16 without wraparound."""
    values = np.rint(np.asarray(x, dtype=np.float64) / q_step)
    if not np.isfinite(values).all():
        raise ValueError("Cannot quantize non-finite values")
    if np.any(values < np.iinfo(np.int16).min) or np.any(values > np.iinfo(np.int16).max):
        raise ValueError("Quantized values exceed the signed int16 range")
    return values.astype(np.int16)


def _zigzag_encode(values):
    """Map signed int16 values to unsigned 16-bit ZigZag integers."""
    x = np.asarray(values, dtype=np.int32)
    return ((x << 1) ^ (x >> 15)).astype(np.uint32)


def _zigzag_decode(values):
    z = np.asarray(values, dtype=np.int32)
    return ((z >> 1) ^ -(z & 1)).astype(np.int16)


def _normalized_frequencies(tokens):
    counts = np.bincount(tokens, minlength=RANS_ESCAPE + 1).astype(np.int64)
    active = np.flatnonzero(counts)
    if len(active) > RANS_M:
        raise ValueError("Alphabet exceeds the 12-bit rANS probability scale")

    # Give every observed symbol at least one count, then apportion the
    # remaining probability mass proportionally using largest remainders.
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
    """Encode signed int16 symbols with a self-contained 12-bit rANS stream.

    The returned byte string contains its frequency table and all escaped
    ZigZag literals, so its length is the complete encoded size.
    """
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

    rans_stream = state.to_bytes(4, "big") + bytes(reversed(emitted))
    # Header: magic, symbol count, number of table entries, rANS stream bytes.
    header = struct.pack(">4sIHI", b"R12A", len(source), len(active), len(rans_stream))
    table = b"".join(bytes([int(symbol)]) + int(frequencies[symbol]).to_bytes(2, "big")
                     for symbol in active)
    escape_data = escapes.astype(">u2", copy=False).tobytes()
    return header + table + rans_stream + escape_data


def rans_decode(encoded):
    """Decode a stream created by :func:`rans_encode` to signed int16."""
    view = memoryview(encoded)
    header_size = struct.calcsize(">4sIHI")
    if len(view) < header_size:
        raise ValueError("Truncated rANS header")
    magic, symbol_count, table_count, stream_size = struct.unpack(">4sIHI", view[:header_size])
    if magic != b"R12A" or table_count > RANS_ESCAPE + 1:
        raise ValueError("Invalid rANS stream header")

    offset = header_size
    table_size = table_count * 3
    if len(view) < offset + table_size + stream_size:
        raise ValueError("Truncated rANS frequency table or payload")
    frequencies = np.zeros(RANS_ESCAPE + 1, dtype=np.int64)
    for _ in range(table_count):
        symbol = int(view[offset])
        frequency = int.from_bytes(view[offset + 1:offset + 3], "big")
        if frequency == 0 or frequencies[symbol] != 0:
            raise ValueError("Invalid rANS frequency table entry")
        frequencies[symbol] = frequency
        offset += 3
    if int(frequencies.sum()) != RANS_M:
        raise ValueError("rANS frequencies do not sum to the 12-bit scale")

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
    tokens = np.empty(symbol_count, dtype=np.uint8)
    for i in range(symbol_count):
        slot = state & (RANS_M - 1)
        symbol = int(slots[slot])
        frequency = int(frequencies[symbol])
        state = frequency * (state >> RANS_SCALE_BITS) + slot - int(cumulative[symbol])
        while state < RANS_BYTE_L:
            if stream_offset >= len(stream):
                raise ValueError("Truncated rANS renormalization data")
            state = (state << 8) | int(stream[stream_offset])
            stream_offset += 1
        tokens[i] = symbol

    escape_count = int(np.count_nonzero(tokens == RANS_ESCAPE))
    escape_bytes = escape_count * 2
    if len(view) != stream_end + escape_bytes:
        raise ValueError("Invalid rANS escape payload size")
    escapes = np.frombuffer(view[stream_end:], dtype=">u2").astype(np.uint32)
    zigzag = tokens.astype(np.uint32)
    escape_mask = tokens == RANS_ESCAPE
    if escape_count:
        zigzag[escape_mask] = escapes
    return _zigzag_decode(zigzag)


def mackey_glass(length=4000, tau=17, beta=0.2, gamma=0.1, n=10,
                 transient=1000, seed=42, sensor_noise=0.002):
    """Generate and normalize a discrete Mackey-Glass sequence."""
    total = length + transient
    x = np.full(total + 1, 1.2, dtype=np.float64)
    for t in range(total):
        delayed = x[t - tau] if t >= tau else x[0]
        x[t + 1] = x[t] + beta * delayed / (1.0 + delayed**n) - gamma * x[t]
    clean = x[transient + 1:transient + length + 1]
    low, high = clean.min(), clean.max()
    clean = 2.0 * (clean - low) / (high - low) - 1.0
    rng = np.random.default_rng(seed)
    noisy = np.clip(clean + rng.normal(0.0, sensor_noise, length), -1.0, 1.0)
    return noisy.astype(np.float32)


def _with_anchor_bytes(encoded, anchor):
    """Include the int16 initial sample needed to rebuild a delta-coded series."""
    return len(encoded) + np.asarray([anchor], dtype=np.int16).nbytes


def main():
    N_STEPS = 4000
    LEAK = 0.1
    IN_SCALE = 0.05
    Q_STEP = 0.005
    signal = mackey_glass(length=N_STEPS, tau=17, beta=0.2, gamma=0.1,
                          n=10, sensor_noise=0.002)
    split = len(signal) // 2
    train_sig, test_sig = signal[:split], signal[split:]

    raw_symbols = quantize(test_sig, Q_STEP)
    delta_symbols = np.diff(raw_symbols.astype(np.int32))
    if np.any(delta_symbols < -32768) or np.any(delta_symbols > 32767):
        raise ValueError("First-order deltas exceed signed int16")
    delta_symbols = delta_symbols.astype(np.int16)

    raw_encoded = rans_encode(raw_symbols)
    decoded_raw = rans_decode(raw_encoded)
    assert np.array_equal(raw_symbols, decoded_raw)

    delta_encoded = rans_encode(delta_symbols)
    decoded_delta = rans_decode(delta_encoded)
    reconstructed_delta = np.concatenate([
        raw_symbols[:1],
        raw_symbols[:1].astype(np.int32) + np.cumsum(decoded_delta.astype(np.int32))
    ])
    assert np.array_equal(raw_symbols, reconstructed_delta.astype(np.int16))

    raw_rans_bytes = len(raw_encoded)
    delta_rans_bytes = _with_anchor_bytes(delta_encoded, raw_symbols[0])

    print("=== Mackey-Glass Photonic Reservoir + 12-bit rANS ===")
    print(f"Steps: {N_STEPS} | tau=17, beta=0.2, gamma=0.1, n=10 | "
          f"sensor sigma=0.002 | leak={LEAK} | in_scale={IN_SCALE} | q_step={Q_STEP}")
    print(f"{'N':>3} | {'Raw_rANS_bytes':>14} | {'Delta_rANS_bytes':>16} | "
          f"{'AI_rANS_bytes':>13} | {'MSE':>11} | {'Compression_Ratio':>17} | "
          f"{'Lossless_Verified':>17}")
    print("-" * 111)

    for N in [16, 32, 64]:
        res = PhotonicReservoirCMT(N=N, leak=LEAK, seed=42)
        S_tr = run_reservoir_ts(res, train_sig, spb=50, input_scale=IN_SCALE)
        S_te = run_reservoir_ts(res, test_sig, spb=50, input_scale=IN_SCALE)

        train_delta = np.diff(train_sig)
        w, mean, std = fit_ridge(S_tr[:-1], train_delta, lam=1e-5)
        pred_delta = predict(S_te[:-1], w, mean, std)
        true_delta = np.diff(test_sig)
        mse = float(np.mean((true_delta - pred_delta) ** 2))

        # Work in the quantized integer domain for exact residual reconstruction.
        predicted_delta_symbols = np.rint(pred_delta / Q_STEP).astype(np.int64)
        true_delta_symbols = np.diff(raw_symbols.astype(np.int32)).astype(np.int64)
        residual_symbols = true_delta_symbols - predicted_delta_symbols
        if np.any(residual_symbols < -32768) or np.any(residual_symbols > 32767):
            raise ValueError("AI residuals exceed signed int16")
        residual_symbols = residual_symbols.astype(np.int16)
        ai_encoded = rans_encode(residual_symbols)
        decoded_residual = rans_decode(ai_encoded)
        reconstructed_ai = np.concatenate([
            raw_symbols[:1],
            raw_symbols[:1].astype(np.int32) + np.cumsum(
                predicted_delta_symbols + decoded_residual.astype(np.int32))
        ])
        lossless_verified = bool(np.array_equal(raw_symbols, reconstructed_ai.astype(np.int16)))
        assert np.array_equal(raw_symbols, reconstructed_ai.astype(np.int16))

        ai_rans_bytes = _with_anchor_bytes(ai_encoded, raw_symbols[0])
        ratio = raw_rans_bytes / ai_rans_bytes
        print(f"{N:>3} | {raw_rans_bytes:>14} | {delta_rans_bytes:>16} | "
              f"{ai_rans_bytes:>13} | {mse:>11.7f} | {ratio:>17.3f} | "
              f"{str(lossless_verified):>17}")


if __name__ == "__main__":
    main()
