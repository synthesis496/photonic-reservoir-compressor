"""Photonic reservoir benchmark: hardware impairments, layered coding, and RF channel."""
import struct
import numpy as np
import zstandard as zstd
import lz4.frame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C, LAMBDA, Q = 2.998e8, 1550e-9, 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)
RANS_M, RANS_BYTE_L = 1 << 12, 1 << 23
RANS_ESCAPE, RIDGE_LAM_GRID = 255, (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


class PhotonicReservoirCMT:
    """Parallel-bus CMT reservoir with optional linewidth-scaled thermal drift."""
    def __init__(self, N, seed=42, leak=.1, hardware_realistic=False, tau=TAU,
                 dt=2e-12, kappa_Hz=5e9, gamma=.05, fsr_Hz=300e9,
                 loss_db_per_node=.1, max_pump_compensation_db=6.):
        if N < 1:
            raise ValueError("N must be positive")
        rng = np.random.default_rng(seed)
        self.N, self.tau, self.dt, self.leak, self.gamma = N, tau, dt, leak, gamma
        offsets = np.linspace(-fsr_Hz/2, fsr_Hz/2, N)
        offsets += rng.normal(0, fsr_Hz/max(100*N, 1), N)
        self.detuning = 2*np.pi*offsets
        if hardware_realistic:
            self.detuning += rng.normal(0, .02/tau, N)
        kappa = 2*np.pi*kappa_Hz*rng.uniform(.8, 1.2, N)
        phase = 2*np.pi*1.9/LAMBDA*np.arange(N)*50e-6
        compensation = min(loss_db_per_node*(N-1), max_pump_compensation_db)
        self.drive = (np.sqrt(kappa)*10**(-loss_db_per_node*np.arange(N)/20)
                      * 10**(compensation/20)*np.exp(1j*phase))
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        self.a.fill(0)

    def _da(self, a, u):
        return -a/self.tau + 1j*self.detuning*a + 1j*self.gamma*np.abs(a)**2*a + self.drive*u

    def step(self, u):
        a = self.a
        k1 = self._da(a, u); k2 = self._da(a+self.dt*k1/2, u)
        k3 = self._da(a+self.dt*k2/2, u); k4 = self._da(a+self.dt*k3, u)
        self.a = (1-self.leak)*a + self.leak*(a+self.dt*(k1+2*k2+2*k3+k4)/6)
        return np.r_[self.a.real, self.a.imag, np.abs(self.a)**2]


def run_reservoir_ts(res, signal, spb=25, input_scale=.05, noise_snr_db=None, seed=0):
    res.reset()
    S = np.empty((len(signal), 3*res.N), dtype=np.float32)
    for i, value in enumerate(signal):
        for _ in range(spb):
            feature = res.step(float(value)*input_scale)
        S[i] = feature
    if noise_snr_db is not None:
        rms = np.sqrt(np.mean(S.astype(float)**2, axis=0, keepdims=True))
        S += np.random.default_rng(seed).normal(0, rms/10**(noise_snr_db/20), S.shape).astype(np.float32)
    if not np.isfinite(S).all():
        raise ValueError("Non-finite reservoir features")
    return S


def adc_quantize_features(train, test, bits=8):
    levels = 1 << bits
    low, high = train.min(0), train.max(0)
    span = high-low; span[span < 1e-12] = 1
    def convert(x):
        code = np.rint(np.clip((x-low)/span, 0, 1)*(levels-1))
        return (low+code*span/(levels-1)).astype(np.float32)
    return convert(train), convert(test)


def fit_ridge(S, y, lam_grid=RIDGE_LAM_GRID):
    S, y = np.asarray(S, float), np.asarray(y, float)
    end = min(max(2, int(len(y)*.8)), len(y)-1)
    mean, std = S[:end].mean(0), S[:end].std(0); std[std < 1e-12] = 1
    X = (S[:end]-mean)/std
    U, sv, Vh = np.linalg.svd(X, full_matrices=False)
    ym = y[:end].mean(); projected = U.T@(y[:end]-ym)
    Xv = (S[end:]-mean)/std
    lam = min(lam_grid, key=lambda v: np.mean((y[end:]-(Xv@(Vh.T@((sv/(sv**2+v))*projected)+0)+ym))**2))
    ym = y.mean(); U, sv, Vh = np.linalg.svd((S-mean)/std, full_matrices=False)
    return (np.r_[Vh.T@((sv/(sv**2+lam))*(U.T@(y-ym))), ym], mean, std)


def predict(S, model):
    w, mean, std = model
    X = (np.asarray(S, float)-mean)/std
    return np.c_[X, np.ones(len(X))]@w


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
    active = np.flatnonzero(counts); freq = np.zeros(256, dtype=np.int64); freq[active] = 1
    remaining = RANS_M-len(active)
    if remaining:
        scaled = remaining*counts[active]/counts[active].sum()
        whole = np.floor(scaled).astype(np.int64); freq[active] += whole
        left = remaining-int(whole.sum())
        if left:
            freq[active[np.argsort(-(scaled-whole), kind="stable")[:left]]] += 1
    return active, freq


def rans_encode(values):
    source = np.asarray(values)
    if source.ndim != 1 or not np.issubdtype(source.dtype, np.integer) or np.any(source < -32768) or np.any(source > 32767):
        raise ValueError("rANS input must be a 1-D signed-int16-range integer array")
    source = source.astype(np.int16, copy=False); zz = _zigzag_encode(source)
    tokens = np.where(zz <= 254, zz, RANS_ESCAPE).astype(np.uint8)
    escapes = zz[tokens == RANS_ESCAPE].astype(np.uint16)
    active, freq = _normalized_frequencies(tokens); cumulative = np.zeros(256, dtype=np.int64); run = 0
    for s in active:
        cumulative[s] = run; run += int(freq[s])
    state, emitted = RANS_BYTE_L, bytearray()
    for symbol in tokens[::-1]:
        s = int(symbol); f = int(freq[s]); threshold = ((RANS_BYTE_L >> 12) << 8)*f
        while state >= threshold:
            emitted.append(state & 255); state >>= 8
        state = ((state//f) << 12)+(state%f)+int(cumulative[s])
    stream = state.to_bytes(4, "big")+bytes(reversed(emitted))
    header = struct.pack(">4sIHI", b"R12A", len(source), len(active), len(stream))
    table = b"".join(bytes([int(s)])+int(freq[s]).to_bytes(2, "big") for s in active)
    return header+table+stream+escapes.astype("<u2", copy=False).tobytes()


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
    state, pos = int.from_bytes(stream[:4], "big"), 4; tok = np.empty(count, dtype=np.uint8)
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
    if nesc: zz[mask] = np.frombuffer(v[end:], dtype="<u2").astype(np.uint32)
    return _zigzag_decode(zz)


def mackey_glass(length=4000, seed=42, sensor_noise=.002):
    total = length+1000; x = np.full(total+1, 1.2)
    for t in range(total):
        d = x[t-17] if t >= 17 else x[0]
        x[t+1] = x[t]+.2*d/(1+d**10)-.1*x[t]
    clean = x[1001:1001+length]; clean = 2*(clean-clean.min())/(clean.max()-clean.min())-1
    return np.clip(clean+np.random.default_rng(seed).normal(0, sensor_noise, length), -1, 1).astype(np.float32)


def _root_raised_cosine(rolloff=.25, span_symbols=8, samples_per_symbol=4):
    """Return a unit-energy root-raised-cosine pulse-shaping FIR filter."""
    half_span = span_symbols*samples_per_symbol//2
    t = np.arange(-half_span, half_span+1, dtype=float)/samples_per_symbol
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1 + rolloff*(4/np.pi-1)
        elif rolloff and np.isclose(abs(ti), 1/(4*rolloff)):
            h[i] = (rolloff/np.sqrt(2))*(
                (1+2/np.pi)*np.sin(np.pi/(4*rolloff))
                +(1-2/np.pi)*np.cos(np.pi/(4*rolloff)))
        else:
            numerator = (np.sin(np.pi*ti*(1-rolloff))
                         +4*rolloff*ti*np.cos(np.pi*ti*(1+rolloff)))
            denominator = np.pi*ti*(1-(4*rolloff*ti)**2)
            h[i] = numerator/denominator
    h /= np.sqrt(np.sum(h**2))
    return h


def nonlinear_ofdm_channel(length=3000, seed=1234, n_subcarriers=64):
    """Generate oversampled 64-QAM with RRC pulse shaping, PA distortion, and multipath."""
    rng = np.random.default_rng(seed)
    samples_per_symbol, rolloff, span_symbols = 4, .25, 8
    symbol_count = int(np.ceil(length/samples_per_symbol))+1
    qam_levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)
    qam = (rng.choice(qam_levels, symbol_count)
           +1j*rng.choice(qam_levels, symbol_count))/np.sqrt(42)
    upsampled = np.zeros(symbol_count*samples_per_symbol, dtype=np.complex128)
    upsampled[::samples_per_symbol] = qam
    pulse = _root_raised_cosine(rolloff, span_symbols, samples_per_symbol)
    filter_delay = (len(pulse)-1)//2
    shaped_full = np.convolve(upsampled, pulse, mode="full")
    waveform = shaped_full[filter_delay:filter_delay+length]

    # Saleh/Rapp-like nonlinear PA with AM/AM compression and AM/PM distortion.
    mag, phase = np.abs(waveform), np.angle(waveform)
    sat, p = 1.8, 2.
    rapp = mag/(1+(mag/sat)**(2*p))**(1/(2*p))
    ampm = .28*mag**2/(1+mag**2)
    pa = rapp*np.exp(1j*(phase+ampm))+.08*waveform*np.abs(waveform)**2

    # Multipath channel; retain the requested sample length.
    taps = np.array([.82+0j, .31*np.exp(.7j), -.16*np.exp(-.4j), .09j])
    y = np.convolve(pa, taps, mode="full")[:length].real
    return (y/max(np.max(np.abs(y)), 1e-12)).astype(np.float32)


def fit_ar8_delta(train_symbols):
    x = np.asarray(train_symbols, float)
    X = np.array([np.r_[x[i-8:i][::-1], 1.] for i in range(8, len(x))])
    return np.linalg.lstsq(X, np.diff(x)[7:], rcond=None)[0]


def ar8_delta_predict(test_symbols, w):
    x = np.asarray(test_symbols, float)
    return np.array([np.r_[x[i-8:i][::-1], 1.]@w for i in range(8, len(x))])


def encode_layered(pred_delta_symbols, true_delta_symbols, anchor, q_step, raw_bytes):
    fine = np.asarray(true_delta_symbols, np.int64)-np.rint(pred_delta_symbols).astype(np.int64)
    coarse = 4*np.rint(fine/4).astype(np.int64); enhancement = fine-coarse
    for layer in (coarse, enhancement):
        if np.any(layer < -32768) or np.any(layer > 32767): raise ValueError("Layer residual exceeds int16")
    base, enh = rans_encode(coarse.astype(np.int16)), rans_encode(enhancement.astype(np.int16))
    header = struct.pack(">4sIHH", b"L2R1", len(fine), len(base), len(enh))
    preview_deltas = np.rint(pred_delta_symbols).astype(np.int64)+rans_decode(base).astype(np.int64)
    preview = np.r_[anchor, anchor+np.cumsum(preview_deltas)]
    exact = np.r_[anchor, anchor+np.cumsum(preview_deltas+rans_decode(enh).astype(np.int64))]
    target = np.r_[anchor, anchor+np.cumsum(np.asarray(true_delta_symbols, np.int64))]
    base_bytes = len(header)+2+len(base); full_bytes = base_bytes+len(enh)
    mse = float(np.mean(((target-preview)*q_step)**2)); peak = float(np.ptp(target*q_step))
    return {"base_bytes":base_bytes, "full_bytes":full_bytes, "preview_ratio":raw_bytes/base_bytes,
            "full_ratio":raw_bytes/full_bytes, "preview_mse":mse,
            "psnr":10*np.log10(max(peak**2,1e-30)/max(mse,1e-30)),
            "verified":bool(np.array_equal(exact,target)), "preview":preview*q_step, "exact":exact*q_step}


def evaluate_predictor(train, test, hardware=True, seed=64):
    model = PhotonicReservoirCMT(64, hardware_realistic=hardware)
    snr = 35. if hardware else None
    Str = run_reservoir_ts(model, train, noise_snr_db=snr, seed=seed)
    Ste = run_reservoir_ts(model, test, noise_snr_db=snr, seed=seed+1)
    if hardware: Str, Ste = adc_quantize_features(Str, Ste, 8)
    return predict(Ste[:-1], fit_ridge(Str[:-1], np.diff(train)))


def digital_esn_features(signal, n_nodes=64, seed=640):
    """Deterministic tanh ESN features for the Mackey-Glass reference baseline."""
    rng = np.random.default_rng(seed)
    recurrent = rng.normal(size=(n_nodes, n_nodes))
    radius = np.max(np.abs(np.linalg.eigvals(recurrent)))
    recurrent *= .9/max(float(radius), 1e-12)
    input_weights = rng.uniform(-.5, .5, n_nodes)
    state = np.zeros(n_nodes); features = np.empty((len(signal), n_nodes), dtype=np.float32)
    for i, value in enumerate(signal):
        state = np.tanh(recurrent@state + input_weights*float(value))
        features[i] = state
    return features


def print_system_power_budget():
    """Print illustrative end-to-end energy estimates at 10 GBaud."""
    baud_rate = 10e9
    bits_per_symbol = 6  # Uncoded 64-QAM gross rate; excludes framing and FEC overhead.
    bit_rate = baud_rate*bits_per_symbol

    def pJ_per_bit(power_w):
        return power_w/bit_rate*1e12

    photonic_core = .00046
    # Illustrative component powers, not measured values: 10 mW optical laser
    # output at 20% wall-plug efficiency, then electrical subsystem estimates.
    component_power_w = {
        "Laser wall-plug (10 mW optical / 20% efficiency)": .050,
        "Modulator drive": .100,
        "Ge photodetector/TIA": .010,
        "8-bit ADC (10 GSa/s)": 1.000,
        "12-bit rANS digital backend": .100,
    }
    component_energy = {name: pJ_per_bit(power) for name, power in component_power_w.items()}
    full_pipeline = photonic_core+sum(component_energy.values())
    digital_esn_rans = .01760  # Existing benchmark estimate; not re-measured here.
    cpu_zstd_power_w = 5.0  # Illustrative CPU allocation, assuming it sustains this rate.
    cpu_zstd = pJ_per_bit(cpu_zstd_power_w)

    print("\n=== Illustrative System Energy Budget ===")
    print(f"Operating point: {baud_rate/1e9:.1f} GBaud, uncoded 64-QAM ({bits_per_symbol} bits/symbol), "
          f"{bit_rate/1e9:.1f} Gbit/s gross; pJ per input bit")
    print("Component figures below are assumptions for a budget estimate, not measured hardware results.")
    print(f"Photonic Reservoir core: {photonic_core:.6f} pJ/bit (benchmark estimate)")
    for name, energy in component_energy.items():
        print(f"  {name}: {energy:.6f} pJ/bit")
    print(f"Full Optical-Electronic Pipeline total: {full_pipeline:.6f} pJ/bit")
    print(f"Digital ESN + 12-bit rANS: {digital_esn_rans:.6f} pJ/bit (existing benchmark estimate)")
    print(f"CPU Zstandard baseline: {cpu_zstd:.6f} pJ/bit "
          f"(assumed {cpu_zstd_power_w:.1f} W CPU allocation at {bit_rate/1e9:.1f} Gbit/s)")


def main():
    q_step = .005
    signal = mackey_glass(); split = len(signal)//2; train, test = signal[:split], signal[split:]
    symbols = quantize(test, q_step).astype(np.int64); raw_bytes = len(rans_encode(symbols.astype(np.int16)))
    delta = np.diff(symbols)
    rows = []

    # Raw and unpredicted-delta references.
    symbol_bytes = symbols.astype("<i2", copy=False).tobytes()

    zstd_compressed = zstd.ZstdCompressor().compress(symbol_bytes)
    zstd_recovered = np.frombuffer(zstd.ZstdDecompressor().decompress(zstd_compressed), dtype="<i2")
    zstd_verified = np.array_equal(zstd_recovered.astype(np.int64), symbols)
    if not zstd_verified:
        raise RuntimeError("Zstandard lossless reconstruction failed")
    rows.append(("Zstandard + 12-bit symbols", "—", None, len(symbol_bytes)/len(zstd_compressed), len(zstd_compressed)))

    lz4_compressed = lz4.frame.compress(symbol_bytes)
    lz4_recovered = np.frombuffer(lz4.frame.decompress(lz4_compressed), dtype="<i2")
    lz4_verified = np.array_equal(lz4_recovered.astype(np.int64), symbols)
    if not lz4_verified:
        raise RuntimeError("LZ4 lossless reconstruction failed")
    rows.append(("LZ4 + 12-bit symbols", "—", None, len(symbol_bytes)/len(lz4_compressed), len(lz4_compressed)))

    rows.append(("Raw + 12-bit rANS", "—", None, 1.0, raw_bytes))
    delta_bytes = len(rans_encode(delta.astype(np.int16))) + 2
    rows.append(("Delta + 12-bit rANS", "—", float(np.mean(np.diff(test)**2)), raw_bytes/delta_bytes, delta_bytes))

    # Linear AR(8), trained on quantized training symbols and evaluated on test symbols.
    train_symbols = quantize(train, q_step).astype(np.int64)
    ar_pred = ar8_delta_predict(symbols, fit_ar8_delta(train_symbols))
    ar_resid = delta[7:] - np.rint(ar_pred).astype(np.int64)
    ar_bytes = len(rans_encode(ar_resid.astype(np.int16))) + 2
    ar_mse = float(np.mean(((delta[7:] - ar_pred)*q_step)**2))
    rows.append(("Linear AR(8) + 12-bit rANS", "8", ar_mse, raw_bytes/ar_bytes, ar_bytes))

    # Digital ESN baseline, with the same ridge readout and entropy coder.
    esn_train = digital_esn_features(train); esn_test = digital_esn_features(test)
    esn_pred = predict(esn_test[:-1], fit_ridge(esn_train[:-1], np.diff(train)))
    esn_resid = delta - np.rint(esn_pred/q_step).astype(np.int64)
    esn_bytes = len(rans_encode(esn_resid.astype(np.int16))) + 2
    esn_mse = float(np.mean((np.diff(test)-esn_pred)**2))
    rows.append(("Digital ESN (tanh) + 12-bit rANS", "64", esn_mse, raw_bytes/esn_bytes, esn_bytes))

    sizes = [16,32,64,128,256]
    hw_trace = None
    photonic_rows = []
    for N in sizes:
        for hardware, label in ((False,"Ideal Photonic Reservoir"),(True,"Hardware-Realistic Photonic")):
            res = PhotonicReservoirCMT(N, hardware_realistic=hardware); noise = 35 if hardware else None
            Str = run_reservoir_ts(res,train,noise_snr_db=noise,seed=700+N)
            Ste = run_reservoir_ts(res,test,noise_snr_db=noise,seed=900+N)
            if hardware: Str,Ste = adc_quantize_features(Str,Ste,8)
            model = fit_ridge(Str[:-1],np.diff(train)); pred = predict(Ste[:-1],model)
            residual = delta-np.rint(pred/q_step).astype(np.int64)
            compressed = len(rans_encode(residual.astype(np.int16)))+2
            mse = float(np.mean((np.diff(test)-pred)**2))
            photonic_rows.append((label, str(N), mse, raw_bytes/compressed, compressed))
            if hardware and N == 64:
                hw_trace = (pred[:200], test[:200], np.diff(test)[:200]-pred[:200])
    rows.extend(photonic_rows)

    print("=== Mackey-Glass benchmark (direct compression and 12-bit rANS; test split) ===")
    print(f"{'Model / Architecture':42s} {'N':>4s} {'Test MSE':>13s} {'Compression Ratio':>20s} {'Residual bytes':>15s}")
    for name, n, mse, ratio, nbytes in rows:
        mse_text = "—" if mse is None else f"{mse:.7g}"
        print(f"{name:42s} {n:>4s} {mse_text:>13s} {ratio:20.3f} {nbytes:15d}")

    mg_pred = evaluate_predictor(train, test, seed=640)
    layered = encode_layered(mg_pred/q_step, delta, symbols[0], q_step, raw_bytes)
    print("\n=== Progressive layered Mackey-Glass bitstream (12-bit rANS) ===")
    print("Format: [L2R1 header + anchor][coarse base rANS][fine-minus-coarse enhancement rANS]")
    print(f"Base_Preview_Ratio={layered['preview_ratio']:.3f}  Base_PSNR_dB={layered['psnr']:.2f}  Preview_MSE={layered['preview_mse']:.8g}  Full_Lossless_Ratio={layered['full_ratio']:.3f}  Lossless_Verified={layered['verified']}")
    print(f"Base bytes={layered['base_bytes']} | enhancement bytes={layered['full_bytes']-layered['base_bytes']} | coarse residual step=4 symbols")

    channel = nonlinear_ofdm_channel(); cut = len(channel)//2; ctr, cte = channel[:cut], channel[cut:]
    quantized_test = quantize(cte,q_step).astype(np.int64)
    craw = len(rans_encode(quantized_test.astype(np.int16))); cdelta = np.diff(quantized_test)
    arw = fit_ar8_delta(quantize(ctr,q_step).astype(np.int64)); arpred = ar8_delta_predict(quantized_test, arw)
    ar_resid = cdelta[7:]-np.rint(arpred).astype(np.int64)
    ar_bytes = len(rans_encode(ar_resid.astype(np.int16)))+2
    ar_mse = np.mean(((cdelta[7:]-arpred)*q_step)**2)
    ch_pred = evaluate_predictor(ctr, cte, seed=6400); ch_resid = cdelta-np.rint(ch_pred/q_step).astype(np.int64)
    ch_bytes = len(rans_encode(ch_resid.astype(np.int16)))+2
    ch_mse = np.mean(((cdelta-np.rint(ch_pred/q_step))*q_step)**2)
    ar_ratio, ch_ratio = craw/ar_bytes, craw/ch_bytes
    print("\n=== Nonlinear Telecom / RF channel (oversampled 64-QAM/RRC + Saleh/Rapp + multipath) ===")
    print(f"{'Predictor':42s} {'MSE':>13s} {'Compression Ratio':>20s} {'Residual bytes':>15s}")
    print(f"{'Linear AR(8) + 12-bit rANS':42s} {ar_mse:13.7g} {ar_ratio:20.3f} {ar_bytes:15d}")
    print(f"{'Hardware-Realistic Photonic N=64 + rANS':42s} {ch_mse:13.7g} {ch_ratio:20.3f} {ch_bytes:15d}")

    fig, axes = plt.subplots(1,3,figsize=(18,5.5),constrained_layout=True)
    ax = axes[0]
    for label, style in (("Ideal Photonic Reservoir","o-"),("Hardware-Realistic Photonic","o-")):
        subset = [row for row in photonic_rows if row[0] == label]
        ax.plot(sizes,[row[3] for row in subset],style,lw=2,
                label="Ideal photonic" if label.startswith("Ideal") else "Hardware realistic")
    ax.set_xscale("log",base=2); ax.set_xticks(sizes,labels=[str(n) for n in sizes])
    ax.set_xlabel("Reservoir size, N"); ax.set_ylabel("Compression ratio")
    ax.set_title("A. Compression performance"); ax.grid(alpha=.25); ax.legend(fontsize=8)

    ax = axes[1]
    pred, truth, residual = hw_trace; idx = np.arange(len(truth))
    ax.plot(idx,truth,color="#222222",lw=1.5,label="Ground truth")
    ax.plot(idx,pred,color="#d1495b",lw=1.3,label="Photonic prediction (N=64)")
    ax.set_xlabel("Test step"); ax.set_ylabel("Signal amplitude")
    ax.set_title("B. Hardware-realistic prediction & residual"); ax.grid(alpha=.25)
    err_ax = ax.twinx(); err_ax.plot(idx,residual,color="#1768ac",lw=1,alpha=.8,label="Residual error")
    err_ax.set_ylabel("Prediction error")
    lines = ax.get_lines()+err_ax.get_lines(); ax.legend(lines,[x.get_label() for x in lines],fontsize=7,loc="best")

    ax = axes[2]; count = min(200,len(test),len(layered["preview"])-1); idx=np.arange(count)
    ax.plot(idx,test[:count],color="#222222",lw=1.5,label="Ground truth")
    ax.plot(idx,layered["preview"][:count],color="#e07a24",lw=1.2,label=f"Coarse base preview ({layered['preview_ratio']:.2f}x)")
    ax.plot(idx,layered["exact"][:count],color="#1768ac",lw=1,ls="--",label=f"Full lossless ({layered['full_ratio']:.2f}x)")
    ax.set_xlabel("Test sample"); ax.set_ylabel("Signal amplitude")
    ax.set_title("C. Progressive reconstruction"); ax.grid(alpha=.25); ax.legend(fontsize=7)
    ax.text(.03,.03,f"Nonlinear channel ratios\nLinear AR(8): {ar_ratio:.2f}x\nHardware photonic N=64: {ch_ratio:.2f}x",
            transform=ax.transAxes,fontsize=8,va="bottom",bbox=dict(boxstyle="round",fc="white",alpha=.85))
    fig.suptitle("Photonic Reservoir Compression Benchmark",fontsize=14,weight="bold")
    fig.savefig("benchmark_plots.png",dpi=300,bbox_inches="tight"); plt.close(fig)
    print("Saved benchmark_plots.png at 300 DPI")
    print_system_power_budget()


if __name__ == "__main__":
    main()
