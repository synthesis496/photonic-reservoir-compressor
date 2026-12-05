"""Photonic reservoir benchmark: hardware impairments, layered coding, and RF channel."""
import struct
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C, LAMBDA, Q = 2.998e8, 1550e-9, 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)
RANS_SCALE_BITS, RANS_M, RANS_BYTE_L = 12, 1 << 12, 1 << 23
RANS_ESCAPE, RANS_DIRECT_MAX = 255, 254
RIDGE_LAM_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


class PhotonicReservoirCMT:
    """Parallel-bus CMT reservoir with optional linewidth-scaled thermal drift."""
    def __init__(self, N, seed=42, leak=0.1, hardware_realistic=False, tau=TAU,
                 dt=2e-12, kappa_Hz=5e9, gamma=0.05, fsr_Hz=300e9,
                 loss_db_per_node=0.1, max_pump_compensation_db=6.0):
        if N < 1:
            raise ValueError("N must be positive")
        rng = np.random.default_rng(seed)
        self.N, self.tau, self.dt, self.leak, self.gamma = N, tau, dt, leak, gamma
        offsets = np.linspace(-fsr_Hz/2, fsr_Hz/2, N)
        offsets += rng.normal(0, fsr_Hz/max(100*N, 1), N)
        self.detuning = 2*np.pi*offsets
        if hardware_realistic:
            self.detuning += rng.normal(0, 0.02/tau, N)
        self.kappa_i = 2*np.pi*kappa_Hz*rng.uniform(0.8, 1.2, N)
        phase = 2*np.pi*1.9/LAMBDA * np.arange(N)*50e-6
        compensation = min(loss_db_per_node*(N-1), max_pump_compensation_db)
        gain = 10**(compensation/20)
        attenuation = 10**(-loss_db_per_node*np.arange(N)/20)
        self.drive = np.sqrt(self.kappa_i)*attenuation*gain*np.exp(1j*phase)
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        self.a.fill(0)

    def _da(self, a, u):
        return (-a/self.tau + 1j*self.detuning*a + 1j*self.gamma*np.abs(a)**2*a + self.drive*u)

    def step(self, u):
        a = self.a
        k1 = self._da(a, u); k2 = self._da(a + self.dt*k1/2, u)
        k3 = self._da(a + self.dt*k2/2, u); k4 = self._da(a + self.dt*k3, u)
        nxt = a + self.dt*(k1 + 2*k2 + 2*k3 + k4)/6
        self.a = (1-self.leak)*a + self.leak*nxt
        return np.r_[self.a.real, self.a.imag, np.abs(self.a)**2]


def run_reservoir_ts(res, signal, spb=50, input_scale=0.05, noise_snr_db=None, seed=0):
    res.reset()
    S = np.empty((len(signal), 3*res.N), dtype=np.float32)
    for i, value in enumerate(signal):
        for _ in range(spb):
            feature = res.step(float(value)*input_scale)
        S[i] = feature
    if noise_snr_db is not None:
        rng = np.random.default_rng(seed)
        rms = np.sqrt(np.mean(S.astype(float)**2, axis=0, keepdims=True))
        S += rng.normal(0, rms/10**(noise_snr_db/20), S.shape).astype(np.float32)
    if not np.isfinite(S).all():
        raise ValueError("Non-finite reservoir features")
    return S


def adc_quantize_features(train, test, bits=8):
    levels = 1 << bits
    low, high = train.min(axis=0), train.max(axis=0)
    span = high-low
    span[span < 1e-12] = 1
    def convert(x):
        code = np.rint(np.clip((x-low)/span, 0, 1)*(levels-1))
        return (low + code*span/(levels-1)).astype(np.float32)
    return convert(train), convert(test)


def fit_ridge(S, y, lam_grid=RIDGE_LAM_GRID):
    S, y = np.asarray(S, float), np.asarray(y, float)
    end = min(max(2, int(len(y)*0.8)), len(y)-1)
    mean, std = S[:end].mean(0), S[:end].std(0)
    std[std < 1e-12] = 1
    X = (S[:end]-mean)/std
    U, sv, Vh = np.linalg.svd(X, full_matrices=False)
    ym = y[:end].mean(); proj = U.T @ (y[:end]-ym)
    Xv = (S[end:]-mean)/std
    best = min(lam_grid, key=lambda lam: np.mean((y[end:]-(Xv @ (Vh.T @ ((sv/(sv**2+lam))*proj)) + ym))**2))
    ym = y.mean(); X = (S-mean)/std
    U, sv, Vh = np.linalg.svd(X, full_matrices=False)
    w = Vh.T @ ((sv/(sv**2+best))*(U.T @ (y-ym)))
    return np.r_[w, ym], mean, std


def predict(S, model):
    w, mean, std = model
    X = (np.asarray(S, float)-mean)/std
    return np.c_[X, np.ones(len(X))] @ w


def quantize(x, q_step):
    q = np.rint(np.asarray(x, float)/q_step)
    if not np.isfinite(q).all() or np.any(q < -32768) or np.any(q > 32767):
        raise ValueError("Quantized values outside int16 range")
    return q.astype(np.int16)


def _zigzag_encode(x):
    x = np.asarray(x, dtype=np.int32)
    return ((x << 1) ^ (x >> 15)).astype(np.uint32)


def _zigzag_decode(x):
    x = np.asarray(x, dtype=np.int32)
    return ((x >> 1) ^ -(x & 1)).astype(np.int16)


def _normalized_frequencies(tokens):
    counts = np.bincount(tokens, minlength=256).astype(np.int64)
    active = np.flatnonzero(counts)
    if len(active) > RANS_M:
        raise ValueError("rANS alphabet exceeds probability scale")
    freq = np.zeros(256, dtype=np.int64); freq[active] = 1
    remaining = RANS_M-len(active)
    if remaining:
        scaled = remaining*counts[active]/counts[active].sum()
        whole = np.floor(scaled).astype(np.int64); freq[active] += whole
        left = remaining-int(whole.sum())
        if left:
            order = np.argsort(-(scaled-whole), kind="stable")
            freq[active[order[:left]]] += 1
    return active, freq


def rans_encode(values):
    source = np.asarray(values)
    if source.ndim != 1 or not np.issubdtype(source.dtype, np.integer) or np.any(source < -32768) or np.any(source > 32767):
        raise ValueError("rANS input must be a 1-D signed-int16-range integer array")
    source = source.astype(np.int16, copy=False)
    zz = _zigzag_encode(source)
    tokens = np.where(zz <= RANS_DIRECT_MAX, zz, RANS_ESCAPE).astype(np.uint8)
    escapes = zz[tokens == RANS_ESCAPE].astype(np.uint16)
    active, freq = _normalized_frequencies(tokens)
    cumulative = np.zeros(256, dtype=np.int64); run = 0
    for s in active:
        cumulative[s] = run; run += int(freq[s])
    state, emitted = RANS_BYTE_L, bytearray()
    for symbol in tokens[::-1]:
        s = int(symbol); f = int(freq[s]); threshold = ((RANS_BYTE_L >> 12) << 8)*f
        while state >= threshold:
            emitted.append(state & 255); state >>= 8
        state = ((state//f) << 12) + (state%f) + int(cumulative[s])
    stream = state.to_bytes(4, "big") + bytes(reversed(emitted))
    header = struct.pack(">4sIHI", b"R12A", len(source), len(active), len(stream))
    table = b"".join(bytes([int(s)])+int(freq[s]).to_bytes(2, "big") for s in active)
    return header+table+stream+escapes.astype(">u2", copy=False).tobytes()


def rans_decode(encoded):
    v = memoryview(encoded); hs = struct.calcsize(">4sIHI")
    if len(v) < hs: raise ValueError("Truncated rANS header")
    magic, count, ntable, nstream = struct.unpack(">4sIHI", v[:hs])
    if magic != b"R12A" or ntable > 256: raise ValueError("Invalid rANS stream")
    off = hs; freq = np.zeros(256, dtype=np.int64)
    for _ in range(ntable):
        s = int(v[off]); f = int.from_bytes(v[off+1:off+3], "big"); off += 3
        if not f or freq[s]: raise ValueError("Invalid rANS frequency table")
        freq[s] = f
    if freq.sum() != RANS_M: raise ValueError("Invalid rANS frequency sum")
    cum = np.zeros(256, dtype=np.int64); slots = np.empty(RANS_M, dtype=np.uint8); run = 0
    for s in np.flatnonzero(freq):
        cum[s] = run; slots[run:run+freq[s]] = s; run += int(freq[s])
    end = off+nstream; stream = v[off:end]
    if len(stream) < 4: raise ValueError("Truncated rANS state")
    state, pos = int.from_bytes(stream[:4], "big"), 4
    tok = np.empty(count, dtype=np.uint8)
    for i in range(count):
        slot = state & (RANS_M-1); s = int(slots[slot])
        state = int(freq[s])*(state >> 12)+slot-int(cum[s])
        while state < RANS_BYTE_L:
            if pos >= len(stream): raise ValueError("Truncated rANS payload")
            state = (state << 8)|int(stream[pos]); pos += 1
        tok[i] = s
    mask = tok == RANS_ESCAPE; nesc = int(mask.sum())
    if len(v) != end+2*nesc: raise ValueError("Invalid rANS escape payload")
    zz = tok.astype(np.uint32)
    if nesc: zz[mask] = np.frombuffer(v[end:], dtype=">u2").astype(np.uint32)
    return _zigzag_decode(zz)


def mackey_glass(length=4000, seed=42, sensor_noise=0.002):
    total = length+1000; x = np.full(total+1, 1.2)
    for t in range(total):
        d = x[t-17] if t >= 17 else x[0]
        x[t+1] = x[t]+0.2*d/(1+d**10)-0.1*x[t]
    clean = x[1001:1001+length]; clean = 2*(clean-clean.min())/(clean.max()-clean.min())-1
    return np.clip(clean+np.random.default_rng(seed).normal(0, sensor_noise, length), -1, 1).astype(np.float32)


def nonlinear_ofdm_channel(length=3000, seed=1234, n_subcarriers=64):
    """QPSK OFDM through Saleh/Rapp-like PA AM/AM+AM/PM and multipath memory."""
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(length/n_subcarriers))
    qam = ((2*rng.integers(0, 2, (blocks, n_subcarriers))-1)
           + 1j*(2*rng.integers(0, 2, (blocks, n_subcarriers))-1))/np.sqrt(2)
    ofdm = np.fft.ifft(qam, axis=1, norm="ortho").reshape(-1)[:length]
    # Smooth block boundary transitions slightly, then apply memory polynomial PA.
    mag = np.abs(ofdm); phase = np.angle(ofdm)
    sat = 1.8; p = 2.0
    rapp = mag/(1+(mag/sat)**(2*p))**(1/(2*p))
    ampm = 0.28*mag**2/(1+mag**2)
    pa = rapp*np.exp(1j*(phase+ampm)) + 0.08*ofdm*np.abs(ofdm)**2
    taps = np.array([0.82+0j, 0.31*np.exp(0.7j), -0.16*np.exp(-0.4j), 0.09j])
    channel = np.convolve(pa, taps, mode="full")[:length]
    # Real-valued RF/baseband component; normalize for consistent quantization.
    y = channel.real
    y /= max(np.max(np.abs(y)), 1e-12)
    return y.astype(np.float32)


def fit_ar8_delta(train_symbols):
    x = np.asarray(train_symbols, float)
    X = np.array([np.r_[x[i-1:i-9:-1], 1.] for i in range(8, len(x))])
    y = np.diff(x)[7:]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ar8_delta_predict(test_symbols, w):
    x = np.asarray(test_symbols, float)
    return np.array([np.r_[x[i-1:i-9:-1], 1.] @ w for i in range(8, len(x))])


def encode_layered(pred_delta_symbols, true_delta_symbols, anchor, q_step, raw_bytes):
    """Encode coarse preview and exact fine-minus-coarse enhancement rANS layers."""
    fine = np.asarray(true_delta_symbols, dtype=np.int64)-np.rint(pred_delta_symbols).astype(np.int64)
    coarse_step = 4
    coarse = coarse_step*np.rint(fine/coarse_step).astype(np.int64)
    enhancement = fine-coarse
    for layer in (coarse, enhancement):
        if np.any(layer < -32768) or np.any(layer > 32767):
            raise ValueError("Layer residual exceeds signed int16")
    base_payload, enh_payload = rans_encode(coarse.astype(np.int16)), rans_encode(enhancement.astype(np.int16))
    # Explicit framing makes this a progressive [header][base][enhancement] stream.
    header = struct.pack(">4sIHH", b"L2R1", len(fine), len(base_payload), len(enh_payload))
    anchor_bytes = np.asarray([anchor], dtype=np.int16).tobytes()
    preview_deltas = np.rint(pred_delta_symbols).astype(np.int64)+rans_decode(base_payload).astype(np.int64)
    preview = np.r_[anchor, anchor+np.cumsum(preview_deltas)]
    exact_deltas = preview_deltas+rans_decode(enh_payload).astype(np.int64)
    exact = np.r_[anchor, anchor+np.cumsum(exact_deltas)]
    target = np.r_[anchor, anchor+np.cumsum(np.asarray(true_delta_symbols, dtype=np.int64))]
    verified = bool(np.array_equal(exact, target))
    base_bytes = len(header)+len(anchor_bytes)+len(base_payload)
    full_bytes = base_bytes+len(enh_payload)
    preview_mse = float(np.mean(((target-preview)*q_step)**2))
    peak = float(np.ptp(target*q_step))
    psnr = float(10*np.log10(max(peak**2, 1e-30)/max(preview_mse, 1e-30)))
    return {"base_bytes": base_bytes, "full_bytes": full_bytes,
            "preview_ratio": raw_bytes/base_bytes, "full_ratio": raw_bytes/full_bytes,
            "preview_mse": preview_mse, "psnr": psnr, "verified": verified,
            "preview": preview*q_step, "exact": exact*q_step,
            "coarse": coarse, "enhancement": enhancement}


def evaluate_predictor(train, test, q_step=0.005, hardware=True, seed=64):
    train, test = np.asarray(train, np.float32), np.asarray(test, np.float32)
    model = PhotonicReservoirCMT(64, seed=42, hardware_realistic=hardware)
    noise = 35.0 if hardware else None
    Str = run_reservoir_ts(model, train, spb=25, noise_snr_db=noise, seed=seed)
    Ste = run_reservoir_ts(model, test, spb=25, noise_snr_db=noise, seed=seed+1)
    if hardware: Str, Ste = adc_quantize_features(Str, Ste, 8)
    ridge = fit_ridge(Str[:-1], np.diff(train))
    pred = predict(Ste[:-1], ridge)
    return pred


def main():
    q_step = 0.005
    # Mackey-Glass: quantized source and hardware-realistic N=64 prediction.
    mg = mackey_glass()
    split = len(mg)//2; train, test = mg[:split], mg[split:]
    raw_symbols = quantize(test, q_step).astype(np.int64)
    raw_encoded = rans_encode(raw_symbols.astype(np.int16)); raw_bytes = len(raw_encoded)
    true_delta = np.diff(raw_symbols)
    mg_pred = evaluate_predictor(train, test, q_step, hardware=True, seed=640)
    pred_symbols = np.rint(mg_pred/q_step).astype(np.int64)
    layered = encode_layered(pred_symbols, true_delta, raw_symbols[0], q_step, raw_bytes)
    print("=== Progressive layered Mackey-Glass bitstream (12-bit rANS) ===")
    print("Format: [L2R1 header + anchor][coarse base rANS][fine-minus-coarse enhancement rANS]")
    print(f"Base_Preview_Ratio={layered['preview_ratio']:.3f}  Base_PSNR_dB={layered['psnr']:.2f}  "
          f"Preview_MSE={layered['preview_mse']:.8g}  Full_Lossless_Ratio={layered['full_ratio']:.3f}  "
          f"Lossless_Verified={layered['verified']}")
    print(f"Base bytes={layered['base_bytes']} | enhancement bytes={layered['full_bytes']-layered['base_bytes']} | "
          f"coarse residual step=4 symbols ({4*q_step:g} signal units)")

    # Realistic nonlinear multi-carrier channel, same quantization and 12-bit rANS.
    channel = nonlinear_ofdm_channel()
    csplit = len(channel)//2; ctr, cte = channel[:csplit], channel[csplit:]
    ctrain = quantize(ctr, q_step).astype(np.int64)
    ctest = quantize(cte, q_step).astype(np.int64)
    craw = len(rans_encode(ctest.astype(np.int16)))
    cdelta = np.diff(ctest)
    arw = fit_ar8_delta(ctr*1/q_step)
    arpred = ar8_delta_predict(ctest, arw)
    ar_true = cdelta[7:]
    ar_resid = ar_true-np.rint(arpred).astype(np.int64)
    ar_bytes = len(rans_encode(ar_resid.astype(np.int16)))+2
    ar_mse = np.mean(((ar_true-arpred)*q_step)**2)
    ch_pred = evaluate_predictor(ctr, cte, q_step, hardware=True, seed=6400)
    ch_pred_symbols = np.rint(ch_pred/q_step).astype(np.int64)
    ch_resid = cdelta-ch_pred_symbols
    ch_bytes = len(rans_encode(ch_resid.astype(np.int16)))+2
    ch_mse = np.mean(((cdelta-ch_pred_symbols)*q_step)**2)
    print("\n=== Nonlinear OFDM/QAM-like Saleh/Rapp + multipath channel ===")
    print(f"{'Predictor':38s} {'MSE':>13s} {'Compression_Ratio':>20s} {'Residual_bytes':>15s}")
    print(f"{'Linear AR(8) + 12-bit rANS':38s} {ar_mse:13.7g} {craw/ar_bytes:20.3f} {ar_bytes:15d}")
    print(f"{'Hardware-Realistic Photonic N=64 + rANS':38s} {ch_mse:13.7g} {craw/ch_bytes:20.3f} {ch_bytes:15d}")
    print("Note: predictor side-information is excluded; residual streams are exactly decodable with the same predictor at encoder/decoder.")

    # Include previous ideal/hardware size sweep in panel A.
    sizes = [16, 32, 64, 128, 256]
    sweep = {"Ideal Photonic": [], "Hardware-Realistic Photonic (8-bit ADC + Noise)": []}
    for N in sizes:
        for hw, label in ((False, "Ideal Photonic"), (True, "Hardware-Realistic Photonic (8-bit ADC + Noise)")):
            res = PhotonicReservoirCMT(N, hardware_realistic=hw)
            nse = 35 if hw else None
            strn = run_reservoir_ts(res, train, 25, 0.05, nse, 700+N)
            sten = run_reservoir_ts(res, test, 25, 0.05, nse, 900+N)
            if hw: strn, sten = adc_quantize_features(strn, sten, 8)
            m = fit_ridge(strn[:-1], np.diff(train)); pred = predict(sten[:-1], m)/q_step
            residual = true_delta-np.rint(pred).astype(np.int64)
            size = len(rans_encode(residual.astype(np.int16)))+2
            sweep[label].append(raw_bytes/size)
            print(f"Sweep {label}, N={N}: MSE={np.mean((np.diff(test)-predict(sten[:-1],m))**2):.7g}, "
                  f"Compression_Ratio={raw_bytes/size:.3f}")

    # 3-panel, print-ready plot: benchmark, channel gain, and progressive preview.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.plot(sizes, sweep["Ideal Photonic"], "o-", lw=2, label="Ideal photonic")
    ax.plot(sizes, sweep["Hardware-Realistic Photonic (8-bit ADC + Noise)"], "o-", lw=2,
            label="Hardware realistic")
    ax.axhline(craw/ar_bytes, ls="--", label="Channel AR(8)")
    ax.axhline(craw/ch_bytes, ls="--", label="Channel photonic N=64")
    ax.set_xscale("log", base=2); ax.set_xticks(sizes, labels=[str(n) for n in sizes])
    ax.set_xlabel("Reservoir size, N"); ax.set_ylabel("Compression ratio")
    ax.set_title("A. Compression benchmarks"); ax.grid(alpha=.25); ax.legend(fontsize=7)

    ax = axes[1]
    names = ["Linear AR(8)", "Photonic N=64\n(hardware-realistic)"]
    ratios = [craw/ar_bytes, craw/ch_bytes]
    bars = ax.bar(names, ratios, color=["#8da0cb", "#d1495b"])
    for b, value in zip(bars, ratios): ax.text(b.get_x()+b.get_width()/2, value, f"{value:.2f}x", ha="center", va="bottom")
    ax.set_ylabel("Compression ratio"); ax.set_title("B. Nonlinear channel coding gain")
    ax.grid(axis="y", alpha=.25)

    ax = axes[2]
    count = min(200, len(test), len(layered["preview"])-1)
    idx = np.arange(count)
    # Signal sample zero is stored as anchor; align displayed preview with test.
    truth = test[:count]
    preview = layered["preview"][:count]
    exact = layered["exact"][:count]
    ax.plot(idx, truth, color="#222222", lw=1.6, label="Ground truth")
    ax.plot(idx, preview, color="#e07a24", lw=1.2, label="Lossy base preview")
    ax.plot(idx, exact, color="#1768ac", lw=1.0, ls="--", label="Base + enhancement (lossless)")
    ax.set_xlabel("Test sample"); ax.set_ylabel("Signal amplitude")
    ax.set_title("C. Progressive layered reconstruction"); ax.grid(alpha=.25); ax.legend(fontsize=7)
    ax.text(.03, .03, f"Preview: {layered['preview_ratio']:.2f}x, PSNR {layered['psnr']:.1f} dB\n"
            f"Full: {layered['full_ratio']:.2f}x, exact={layered['verified']}",
            transform=ax.transAxes, fontsize=8, va="bottom", bbox=dict(boxstyle="round", fc="white", alpha=.85))
    fig.suptitle("Photonic Reservoir Compression: Progressive and Nonlinear Channel Benchmark", fontsize=14, weight="bold")
    fig.savefig("benchmark_plots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved benchmark_plots.png at 300 DPI")


if __name__ == "__main__":
    main()
