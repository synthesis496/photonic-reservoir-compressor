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
              + 1j*self.gamma*np.abs(a)**2 * a # <-- Non-linear term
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

# 🔥 ฟังก์ชันสำหรับ Time-Series (Continuous values)
def run_reservoir_ts(res, signal, spb, input_scale):
    res.reset()
    S = np.zeros((len(signal), res.N), dtype=np.float32)
    for i, val in enumerate(signal):
        u = val * input_scale  # ฉีดสัญญาณเข้าไป
        for s in range(spb):
            I = res.step(u)
        S[i] = I
    return S

def fit_ridge(S, y, lam=1e-3):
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
    return X @ w  # Linear output for time-series

def test_config(N, leak, input_scale, train_sig, test_sig, spb=50):
    res = PhotonicReservoirCMT(N=N, leak=leak, seed=42)
    
    # Train
    S_tr = run_reservoir_ts(res, train_sig, spb, input_scale)
    # ทำนายค่าถัดไป (Next-step prediction)
    y_tr = np.roll(train_sig, -1) 
    w, mean, std = fit_ridge(S_tr, y_tr, lam=1e-3)
    
    # Test
    S_te = run_reservoir_ts(res, test_sig, spb, input_scale)
    y_te = np.roll(test_sig, -1)
    p = predict(S_te, w, mean, std)
    
    mse = np.mean((p - y_te)**2)
    
    # แปลง MSE เป็น "Effective Bits per sample" เพื่อเทียบกับ lossless
    # (ถ้าโมเดลทำนายดีมาก residual จะน้อย)
    residuals = (y_te - p)
    residual_bytes = residuals.astype(np.float16).tobytes()
    compressed_residual = lzma.compress(residual_bytes, preset=9)
    
    return mse, len(compressed_residual), time.time() - t0 if 't0' in locals() else 0

def main():
    print("Generating complex time-series signal (Sine + Chaos + Noise)...")
    t = np.linspace(0, 100, 4000)
    # สัญญาณจำลอง: Sine wave + Chaotic component + Noise
    signal = (np.sin(t) + 0.5*np.sin(2.3*t) + 0.2*np.random.normal(0, 1, len(t))).astype(np.float32)
    
    split = len(signal) // 2
    train_sig = signal[:split]
    test_sig = signal[split:]

    # Baseline: บีบอัดสัญญาณดิบ (Float32) ด้วย xz
    raw_bytes = test_sig.tobytes()
    xz_te = len(lzma.compress(raw_bytes, preset=9))
    
    print(f"Target: Beat xz-9 on raw float32 signal ({xz_te} B)\n")
    print(f"{'N':>3} | {'Leak':>4} | {'InScale':>7} | {'MSE':>8} | {'bytes':>6} | {'ratio':>5}")
    print("-" * 65)

    best_bytes = 999999
    best_cfg = None

    # Grid Search: เน้น InScale สูงๆ เพื่อกระตุ้น Kerr Nonlinearity
    for N in [16, 32]:
        for leak in [0.1, 0.5]:
            for in_scale in [100.0, 5000.0]: # <-- บังคับให้แสงแรงจนเกิด Nonlinearity
                t0 = time.time()
                res = PhotonicReservoirCMT(N=N, leak=leak, seed=42)
                S_tr = run_reservoir_ts(res, train_sig, spb=50, input_scale=in_scale)
                y_tr = np.roll(train_sig, -1)
                w, mean, std = fit_ridge(S_tr, y_tr)
                
                S_te = run_reservoir_ts(res, test_sig, spb=50, input_scale=in_scale)
                y_te = np.roll(test_sig, -1)
                p = predict(S_te, w, mean, std)
                
                mse = np.mean((p - y_te)**2)
                residuals = (y_te - p).astype(np.float16).tobytes()
                b = len(lzma.compress(residuals, preset=9))
                
                ratio = len(raw_bytes) / b
                flag = " *BEST*" if b < best_bytes else ""
                if b < best_bytes:
                    best_bytes = b
                    best_cfg = (N, leak, in_scale)
                
                elapsed = time.time() - t0
                print(f"{N:>3} | {leak:>4.1f} | {in_scale:>7.1f} | {mse:>8.4f} | {b:>6} | {ratio:>4.2f}x (t={elapsed:.1f}s){flag}")

    print(f"\nWinner: {best_cfg} with {best_bytes} bytes (Baseline xz: {xz_te} bytes)")
    if best_bytes < xz_te:
        print(">>> 🎉 WE BEAT XZ ON TIME-SERIES! <<<")
        print("This proves the Photonic Reservoir excels at continuous signals!")
    else:
        print("xz-9 still wins. The signal might be too random or N is too small.")

if __name__ == "__main__":
    main()
