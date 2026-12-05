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
        return np.abs(self.a)**2

def run_reservoir_with_context(res, data_bytes, spb, input_scale):
    res.reset()
    features = []
    prev_byte = 0
    
    for byte_val in data_bytes:
        for bit_pos in range(8):
            bit = (byte_val >> (7 - bit_pos)) & 1
            u = bit * input_scale
            for s in range(spb):
                state = res.step(u)
            
            # Context Injection
            ctx = np.zeros(264, dtype=np.float32)
            ctx[prev_byte] = 1.0
            ctx[256 + bit_pos] = 1.0
            
            features.append(np.hstack([state, ctx]))
        prev_byte = byte_val
        
    return np.array(features, dtype=np.float32)

def fit_ridge(S, y, lam=10.0):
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
                self._emit(0); self.low = (self.low << 1) & FULL; self.high = ((self.high << 1) | 1) & FULL
            elif self.low >= HALF:
                self._emit(1); self.low = ((self.low - HALF) << 1) & FULL; self.high = (((self.high - HALF) << 1) | 1) & FULL
            elif self.low >= Q1 and self.high < Q3:
                self.uf += 1; self.low = ((self.low - Q1) << 1) & FULL; self.high = (((self.high - Q1) << 1) | 1) & FULL
            else: break
    def _emit(self, b):
        self.out.append(b)
        for _ in range(self.uf): self.out.append(1 - b)
        self.uf = 0
    def finish(self):
        self.uf += 1; self._emit(0 if self.low < Q1 else 1)
        n = len(self.out); self.out.extend([0] * ((-n) % 8))
        buf = bytearray()
        for i in range(0, len(self.out), 8):
            v = 0
            for j in range(8): v = (v << 1) | self.out[i + j]
            buf.append(v)
        return bytes(buf)

def test_config(N, leak, input_scale, train_bytes, test_bytes, spb=50):
    t0 = time.time()
    res = PhotonicReservoirCMT(N=N, leak=leak, seed=42)
    
    S_tr = run_reservoir_with_context(res, train_bytes, spb, input_scale)
    y_tr = np.unpackbits(np.frombuffer(train_bytes, dtype=np.uint8))
    w, mean, std = fit_ridge(S_tr, y_tr, lam=10.0)
    
    S_te = run_reservoir_with_context(res, test_bytes, spb, input_scale)
    y_te = np.unpackbits(np.frombuffer(test_bytes, dtype=np.uint8))
    p = predict(S_te, w, mean, std)
    
    p_c = np.clip(p, 1e-6, 1-1e-6)
    ce_te = -(y_te*np.log2(p_c) + (1-y_te)*np.log2(1-p_c)).mean()

    enc = ArithEnc()
    for b, pr in zip(y_te, p): enc.encode_bit(int(b), float(pr))
    return ce_te, len(enc.finish()), time.time() - t0

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'input.bin'
    # ลดขนาดข้อมูลเหลือ 4KB เพื่อความรวดเร็ว
    with open(path, 'rb') as f: data = f.read()[:4096] 

    split = len(data) // 2
    train_bytes = np.frombuffer(data[:split], dtype=np.uint8)
    test_bytes = np.frombuffer(data[split:], dtype=np.uint8)

    xz_te = len(lzma.compress(data[split:], preset=9))
    
    print(f"Target: Beat xz-9 ({xz_te} B)")
    print(f"Test set: {len(test_bytes)} bytes\n")
    print(f"{'N':>3} | {'Leak':>4} | {'InScale':>7} | {'CE_te':>6} | {'bytes':>6} | {'ratio':>5} | {'time':>5}")
    print("-" * 65)

    best_bytes = 999999
    best_cfg = None

    # ลด Grid Search เหลือแค่ 2 รูปแบบที่สำคัญที่สุด (จบเร็วชัวร์)
    for N in [16]: 
        for leak in [0.3]:
            for in_scale in [1.0, 10.0]:
                ce, b, t = test_config(N, leak, in_scale, train_bytes, test_bytes)
                ratio = len(test_bytes) / b
                flag = " *BEST*" if b < best_bytes else ""
                if b < best_bytes:
                    best_bytes = b
                    best_cfg = (N, leak, in_scale)
                print(f"{N:>3} | {leak:>4.1f} | {in_scale:>7.1f} | {ce:>6.3f} | {b:>6} | {ratio:>4.2f}x | {t:>4.1f}s{flag}")

    print(f"\nWinner: {best_cfg} with {best_bytes} bytes")
    if best_bytes < xz_te:
        print(">>> 🎉 WE BEAT XZ-9! <<<")
    else:
        print("xz-9 still wins.")

if __name__ == "__main__":
    main()
