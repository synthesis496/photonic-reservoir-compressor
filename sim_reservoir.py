"""Fast CMT reservoir prototype for causal next-bit prediction.

This software model uses a simplified one-dimensional chain of coupled
microring resonators, with the input injected at node 0. It is a fast
software proof-of-concept for the 256-node parallel-bus architecture described
in README.md; it does not model that parallel-bus layout or its full device
physics in detail.
"""

import lzma
import os
import sys
import time

import numpy as np

try:
    import zstandard as zstd  # noqa: F401  (optional dependency / future baseline)

    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False

C = 2.998e8
LAMBDA = 1550e-9
Q = 1e5
TAU = Q * LAMBDA / (2 * np.pi * C)


class PhotonicReservoirCMT:
    """Simplified 1D nearest-neighbor coupled-ring CMT reservoir.

    The simulated topology is an open chain (not a periodic loop). A single
    modulated input is injected at node 0. This intentionally compact model is
    a software proof-of-concept, not a physical implementation of the README's
    256-node parallel waveguide bus architecture.
    """

    def __init__(
        self,
        N,
        J_Hz=10e9,
        kappa_Hz=5e9,
        gamma=0.05,
        tau=TAU,
        dt=2e-12,
        seed=42,
        coup_p=0.7,
        leak=1.0,
    ):
        if N < 1:
            raise ValueError("N must be at least 1")
        if not 0.0 <= coup_p <= 1.0:
            raise ValueError("coup_p must be between 0 and 1")

        rng = np.random.default_rng(seed)
        self.N, self.dt, self.tau = N, dt, tau
        self.kappa = kappa_Hz * 2 * np.pi
        self.gamma = gamma
        self.leak = leak

        # Open 1D chain of rings: each sampled nearest-neighbor coupler is
        # reciprocal, so J[i, i+1] == J[i+1, i]. The parallel-bus geometry in
        # README.md is intentionally abstracted away in this small prototype.
        self.J = np.zeros((N, N), dtype=np.complex128)
        for i in range(N - 1):
            if rng.random() < coup_p:
                coupling = J_Hz * 2 * np.pi
                self.J[i, i + 1] = coupling
                self.J[i + 1, i] = coupling

        self.detuning = rng.normal(0, 0.1e9 * 2 * np.pi, N)
        self.a = np.zeros(N, dtype=np.complex128)

    def reset(self):
        """Clear the optical state before an independent stream is processed."""
        self.a = np.zeros(self.N, dtype=np.complex128)

    def _da(self, a, u):
        # The input drive is localized at node 0, as in the simplified
        # prototype topology described above.
        input_mask = np.arange(self.N) == 0
        return (
            (-1 / self.tau + 1j * self.detuning) * a
            + 1j * self.gamma * np.abs(a) ** 2 * a
            + 1j * (self.J @ a)
            + np.sqrt(self.kappa) * u * input_mask
        )

    def step(self, u):
        """Advance the coupled-mode equations one integration step."""
        a = self.a
        k1 = self._da(a, u)
        k2 = self._da(a + 0.5 * self.dt * k1, u)
        k3 = self._da(a + 0.5 * self.dt * k2, u)
        k4 = self._da(a + self.dt * k3, u)
        self.a = a + (self.dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return np.abs(self.a) ** 2


def run_reservoir(res, bits, spb, reset=True):
    """Return one intensity-state vector per input bit.

    If ``reset`` is false, continue from the current resonator state. This is
    used at the train/test boundary so the first test prediction can condition
    on the final training bit and subsequent test predictions on prior test
    bits, without resetting or looking ahead.
    """
    bits = np.asarray(bits, dtype=np.float32)
    if bits.ndim != 1:
        raise ValueError("bits must be a one-dimensional sequence")
    if spb < 1:
        raise ValueError("spb must be at least 1")
    if reset:
        res.reset()

    states = np.zeros((len(bits), res.N), dtype=np.float32)
    for i, bit in enumerate(bits):
        for _ in range(spb):
            intensity = res.step(bit)
        states[i] = intensity
    return states


def fit_ridge(S, targets, lam):
    """Fit a linear ridge readout to binary next-bit targets.

    The output is a linear probability estimate, so prediction clips it to
    [1e-4, 1 - 1e-4] directly; applying a sigmoid here would distort the ridge
    output and prevent probabilities below 0.5.
    """
    S = np.asarray(S, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if S.ndim != 2 or targets.ndim != 1 or len(S) != len(targets):
        raise ValueError("S must be 2D and targets a matching 1D array")
    if len(S) == 0:
        raise ValueError("cannot fit the readout without training samples")

    X = np.column_stack((S, np.ones(len(S))))
    penalty = np.eye(X.shape[1], dtype=np.float64) * lam
    penalty[-1, -1] = 0.0  # Do not regularize the intercept.
    return np.linalg.solve(X.T @ X + penalty, X.T @ targets)


def predict(S, w):
    """Return clipped linear ridge probabilities (without a sigmoid)."""
    S = np.asarray(S, dtype=np.float64)
    X = np.column_stack((S, np.ones(len(S))))
    return np.clip(X @ w, 1e-4, 1.0 - 1e-4)


HALF, Q1, Q3, FULL = 0x80000000, 0x40000000, 0xC0000000, 0xFFFFFFFF


class ArithEnc:
    """Small binary arithmetic encoder using supplied P(bit=1) values."""

    def __init__(self):
        self.low, self.high, self.uf = 0, FULL, 0
        self.out = []

    def encode_bit(self, b, p1):
        p1 = max(1e-4, min(1 - 1e-4, float(p1)))
        r = self.high - self.low + 1
        n0 = max(1, int(r * (1 - p1)))
        if b == 0:
            self.high = self.low + n0 - 1
        else:
            self.low = self.low + n0
        while True:
            if self.high < HALF:
                self._emit(0)
                self.low = (self.low << 1) & FULL
                self.high = ((self.high << 1) | 1) & FULL
            elif self.low >= HALF:
                self._emit(1)
                self.low = ((self.low - HALF) << 1) & FULL
                self.high = (((self.high - HALF) << 1) | 1) & FULL
            elif self.low >= Q1 and self.high < Q3:
                self.uf += 1
                self.low = ((self.low - Q1) << 1) & FULL
                self.high = (((self.high - Q1) << 1) | 1) & FULL
            else:
                break

    def _emit(self, b):
        self.out.append(b)
        for _ in range(self.uf):
            self.out.append(1 - b)
        self.uf = 0

    def finish(self):
        self.uf += 1
        self._emit(0 if self.low < Q1 else 1)
        n = len(self.out)
        self.out.extend([0] * ((-n) % 8))
        buf = bytearray()
        for i in range(0, len(self.out), 8):
            value = 0
            for j in range(8):
                value = (value << 1) | self.out[i + j]
            buf.append(value)
        return bytes(buf)


def binary_cross_entropy_bits(targets, probabilities):
    """Mean binary cross entropy in bits per symbol."""
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    return -(
        targets * np.log2(probabilities)
        + (1 - targets) * np.log2(1 - probabilities)
    ).mean()


def test_N(N, train_bits, test_bits, spb=50):
    """Train on past-bit states and evaluate causal next-bit predictions."""
    t0 = time.time()
    if len(train_bits) < 2 or len(test_bits) < 1:
        raise ValueError("need at least two training bits and one test bit")

    res = PhotonicReservoirCMT(N=N, seed=42)

    # S[t] is the state after processing bits through train_bits[t]; it predicts
    # train_bits[t+1], never the bit that drove that state.
    S_train_context = run_reservoir(res, train_bits, spb)
    S_tr = S_train_context[:-1]
    y_tr = train_bits[1:]
    w = fit_ridge(S_tr, y_tr, lam=1e-2)

    # Continue the same physical state across the split. The state after the
    # final training bit predicts test_bits[0]; each later test state is driven
    # only by test bits that have already occurred.
    S_te = np.concatenate(
        (S_train_context[-1:], run_reservoir(res, test_bits[:-1], spb, reset=False)),
        axis=0,
    )
    p = predict(S_te, w)
    p_tr = predict(S_tr, w)
    ce_tr = binary_cross_entropy_bits(y_tr, p_tr)
    ce_te = binary_cross_entropy_bits(test_bits, p)

    enc = ArithEnc()
    for bit, probability in zip(test_bits, p):
        enc.encode_bit(int(bit), float(probability))
    comp = enc.finish()

    return {
        "N": N,
        "ce_train": ce_tr,
        "ce_test": ce_te,
        "bytes": len(comp),
        "time": time.time() - t0,
        "params": N + 1,
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None or not os.path.exists(path):
        path = next(
            (candidate for candidate in ["input.bin", "/usr/share/dict/words", "/etc/passwd"]
             if os.path.exists(candidate)),
            None,
        )
    if path is None:
        raise FileNotFoundError(
            "No input file found. Pass a file path or place input.bin in this directory."
        )

    with open(path, "rb") as f:
        data = f.read()[:512]
    if len(data) < 2:
        raise ValueError("input must contain at least two bytes")

    print(f"Input: {path} ({len(data)} B) | tau={TAU * 1e12:.0f}ps | spb=50")
    xz_size = len(lzma.compress(data, preset=9))
    print(f"Baseline xz-9 full: {xz_size} B")

    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    n_tr = len(bits) // 2
    train_bits, test_bits = bits[:n_tr], bits[n_tr:]
    test_bytes = (len(test_bits) + 7) // 8
    test_data = data[n_tr // 8 :]
    xz_test = len(lzma.compress(test_data, preset=9))

    print(
        f"\nTest set: {len(test_bits)} bits ({test_bytes} B) | "
        f"xz-9 on test: {xz_test} B\n"
    )
    print(
        f"{'N':>3} | {'CE_tr':>6} | {'CE_te':>6} | {'gap':>5} | "
        f"{'bytes':>6} | {'ratio':>5} | {'time':>5}"
    )
    print("-" * 55)

    for N in [8, 16, 32]:
        result = test_N(N, train_bits, test_bits, spb=50)
        gap = result["ce_test"] - result["ce_train"]
        ratio = test_bytes / result["bytes"]
        flag = ""
        if result["bytes"] < xz_test * 0.95:
            flag = " ✅"
        elif result["bytes"] > xz_test * 1.05:
            flag = " ❌"
        print(
            f"{result['N']:>3} | {result['ce_train']:>6.3f} | "
            f"{result['ce_test']:>6.3f} | {gap:>+5.3f} | "
            f"{result['bytes']:>6} | {ratio:>4.2f}x | "
            f"{result['time']:>4.1f}s{flag}"
        )


if __name__ == "__main__":
    main()
