"""Small zero-dependency regression suite for the L2R1 predictors."""
import unittest
import numpy as np
from l2r1_codec import L2R1Codec


class PredictorRoundTripTests(unittest.TestCase):
    predictors = ("none", "delta", "ar8", "volterra", "auto")

    def assert_round_trip(self, signal, **kwargs):
        packet = L2R1Codec.encode(signal, **kwargs)
        recovered = L2R1Codec.decode_full(packet)
        if np.asarray(signal).dtype.kind == "f":
            q = kwargs.get("q_step", 0.005)
            expected = np.rint(np.asarray(signal, dtype=np.float64) / q) * q
        else:
            expected = np.asarray(signal, dtype=np.int64)
        np.testing.assert_array_equal(recovered, expected)

    def test_constant_and_short_signals(self):
        for predictor in self.predictors:
            for signal in (np.full(12, 7, dtype=np.int64), np.array([3, -1, 8], dtype=np.int64)):
                with self.subTest(predictor=predictor, n=len(signal)):
                    self.assert_round_trip(signal, predictor=predictor)

    def test_short_lengths(self):
        for predictor in self.predictors:
            for size in range(1, 8):
                with self.subTest(predictor=predictor, size=size):
                    self.assert_round_trip(np.arange(size, dtype=np.int64), predictor=predictor)

    def test_large_impulse(self):
        signal = np.zeros(40, dtype=np.int64)
        signal[17] = 1_000_000_000
        for predictor in self.predictors:
            with self.subTest(predictor=predictor):
                self.assert_round_trip(signal, predictor=predictor)

    def test_float_arrays(self):
        signal = np.array([0.0, .125, -.25, .75, .5, 1.125, -1.0, .25, 0.0])
        for predictor in self.predictors:
            with self.subTest(predictor=predictor):
                self.assert_round_trip(signal, predictor=predictor, q_step=.005)


if __name__ == "__main__":
    unittest.main()
