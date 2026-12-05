import numpy as np
import lzma
import time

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

def run_reservoir_ts(res, signal, spb, input_scale):
    res.reset()
    S = np.zeros((len(signal), res.N), dtype=np.float32)
    for i, val in enumerate(signal):
        u = val * input_scale
        for s in range(spb):
            I = res.step(u)
        S[i] = I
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

def main():
    t = np.linspace(0, 100, 4000)
    signal = (np.sin(t) + 0.5*np.sin(2.3*t) + 0.05*np.random.normal(0, 1, len(t))).astype(np.float32)
    
    split = len(signal) // 2
    train_sig = signal[:split]
    test_sig = signal[split:]

    print("=== RAW DATA ===")
    print(f"Test set size (float32): {len(test_sig)} points")
    
    # 1. Raw Data + xz
    raw_bytes = test_sig.tobytes()
    raw_xz = len(lzma.compress(raw_bytes, preset=9))
    print(f"Raw_xz_bytes: {raw_xz}")
    
    # 2. Delta Data + xz (No AI)
    test_delta = np.diff(test_sig)
    delta_xz = len(lzma.compress(test_delta.tobytes(), preset=9))
    print(f"Delta_xz_bytes: {delta_xz}")
    
    print("\n=== AI PREDICTION (Raw numbers only) ===")
    print(f"{'N':>3} | {'Leak':>4} | {'InScale':>7} | {'MSE':>10} | {'AI_xz_bytes':>11}")
    print("-" * 55)
    
    for N in [16, 32]:
        for leak in [0.1, 0.3]:
            for in_scale in [10.0, 100.0]:
                t0 = time.time()
                res = PhotonicReservoirCMT(N=N, leak=leak, seed=42)
                S_tr = run_reservoir_ts(res, train_sig, spb=50, input_scale=in_scale)
                S_te = run_reservoir_ts(res, test_sig, spb=50, input_scale=in_scale)
                
                y_tr_delta = np.diff(train_sig)
                w, mean, std = fit_ridge(S_tr[:-1], y_tr_delta, lam=1e-5)
                
                pred_delta = predict(S_te[:-1], w, mean, std)
                true_delta = np.diff(test_sig)
                
                residual = (true_delta - pred_delta).astype(np.float32)
                ai_bytes = len(lzma.compress(residual.tobytes(), preset=9))
                mse = np.mean(residual**2)
                
                print(f"{N:>3} | {leak:>4.1f} | {in_scale:>7.1f} | {mse:>10.5f} | {ai_bytes:>11}")

if __name__ == "__main__":
    main()
