"""
Photonic Reservoir — N sweep (8, 16, 32) with HONEST measurement.
Measures: CE, actual bytes, wall time, overfitting check.
"""
import numpy as np
import sys, os, time, lzma

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False

C = 2.998e8; LAMBDA = 1550e-9; Q = 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)


class PhotonicReservoirCMT:
    def __init__(self, N, J_Hz=10e9, kappa_Hz=5e9, gamma=0.05,
                 tau=TAU, dt=2e-12, seed=42, coup_p=0.7, leak=1.0):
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
        self.a = a + (self.dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        return np.abs(self.a)**2


def run_reservoir(res, bits, spb):
    res.reset()
    u_seq = np.repeat(bits.astype(np.float32), spb)
    S = np.zeros((len(bits), res.N), dtype=np.float32)
    for i in range(len(bits)):
        for s in range(spb):
            I = res.step(u_seq[i*spb + s])
        S[i] = I
    return S


def fit_ridge(S, y, lam):
    X = np.hstack([S, np.ones((len(S), 1), dtype=np.float32)])
    A = X.T @ X + lam*np.eye(X.shape[1], dtype=np.float32)
    return np.linalg.solve(A, X.T @ y.astype(np.float32))


def predict(S, w):
    X = np.hstack([S, np.ones((len(S), 1), dtype=np.float32)])
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))


HALF, Q1, Q3, FULL = 0x80000000, 0x40000000, 0xC0000000, 0xFFFFFFFF


class ArithEnc:
    def __init__(self):
        self.low, self.high, self.uf = 0, FULL, 0
        self.out = []

    def encode_bit(self, b, p1):
        p1 = max(1e-4, min(1 - 1e-4, float(p1)))
        r = self.high - self.low + 1
        n0 = max(1, int(r * (1 - p1)))
        if b == 0: self.high = self.low + n0 - 1
        else:      self.low = self.low + n0
        while True:
            if self.high < HALF:
                self._emit(0); self.low = (self.low << 1) & FULL
                self.high = ((self.high << 1) | 1) & FULL
            elif self.low >= HALF:
                self._emit(1); self.low = ((self.low - HALF) << 1) & FULL
                self.high = (((self.high - HALF) << 1) | 1) & FULL
            elif self.low >= Q1 and self.high < Q3:
                self.uf += 1
                self.low = ((self.low - Q1) << 1) & FULL
                self.high = (((self.high - Q1) << 1) | 1) & FULL
            else:
                break

    def _emit(self, b):
        self.out.append(b)
        for _ in range(self.uf): self.out.append(1 - b)
        self.uf = 0

    def finish(self):
        self.uf += 1
        self._emit(0 if self.low < Q1 else 1)
        n = len(self.out); self.out.extend([0] * ((-n) % 8))
        buf = bytearray()
        for i in range(0, len(self.out), 8):
            v = 0
            for j in range(8): v = (v << 1) | self.out[i + j]
            buf.append(v)
        return bytes(buf)


def test_N(N, train_bits, test_bits, spb=50):
    t0 = time.time()
    res = PhotonicReservoirCMT(N=N, seed=42)
    S_tr = run_reservoir(res, train_bits, spb)
    w = fit_ridge(S_tr, train_bits, lam=1e-2)
    S_te = run_reservoir(res, test_bits, spb)
    p = predict(S_te, w)

    # Training CE (for overfitting check)
    p_tr = predict(S_tr, w)
    ce_tr = -(train_bits*np.log2(np.clip(p_tr, 1e-6, 1-1e-6))
            + (1-train_bits)*np.log2(np.clip(1-p_tr, 1e-6, 1-1e-6))).mean()

    p_c = np.clip(p, 1e-6, 1-1e-6)
    ce_te = -(test_bits*np.log2(p_c)
            + (1-test_bits)*np.log2(1-p_c)).mean()

    enc = ArithEnc()
    for b, pr in zip(test_bits, p):
        enc.encode_bit(int(b), float(pr))
    comp = enc.finish()

    return {
        'N': N, 'ce_train': ce_tr, 'ce_test': ce_te,
        'bytes': len(comp), 'time': time.time() - t0,
        'params': N + 1,
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None or not os.path.exists(path):
        for c in ['input.bin', '/usr/share/dict/words', '/etc/passwd']:
            if os.path.exists(c): path = c; break
    with open(path, 'rb') as f:
        data = f.read()[:512]

    print(f"Input: {path} ({len(data)} B) | tau={TAU*1e12:.0f}ps | spb=50")
    xz_size = len(lzma.compress(data, preset=9))
    print(f"Baseline xz-9 full: {xz_size} B")

    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    n_tr = len(bits) // 2
    tr, te = bits[:n_tr], bits[n_tr:]
    test_bytes = (len(te) + 7) // 8

    test_data = data[n_tr//8:]
    xz_te = len(lzma.compress(test_data, preset=9))

    print(f"\nTest set: {len(te)} bits ({test_bytes} B) | xz-9 on test: {xz_te} B\n")

    print(f"{'N':>3} | {'CE_tr':>6} | {'CE_te':>6} | {'gap':>5} | "
          f"{'bytes':>6} | {'ratio':>5} | {'time':>5}")
    print("-" * 55)

    for N in [8, 16, 32]:
        r = test_N(N, tr, te, spb=50)
        gap = r['ce_test'] - r['ce_train']
        ratio = test_bytes / r['bytes']
        flag = ""
        if r['bytes'] < xz_te * 0.95: flag = " ✅"
        elif r['bytes'] > xz_te * 1.05: flag = " ❌"
        print(f"{r['N']:>3} | {r['ce_train']:>6.3f} | {r['ce_test']:>6.3f} | "
              f"{gap:>+5.3f} | {r['bytes']:>6} | {ratio:>4.2f}x | "
              f"{r['time']:>4.1f}s{flag}")


if __name__ == "__main__":
    main()
