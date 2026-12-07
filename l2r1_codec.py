"""Standalone 12-bit rANS + L2R1 progressive sensor-array codec.

This module depends only on NumPy and the Python standard library. Floating
arrays are quantized to multiples of ``q_step``; full decoding is lossless with
respect to those quantized symbols.
"""
from __future__ import annotations

import math
import struct
from typing import Iterable

import numpy as np

__all__ = ["L2R1Codec"]
_MAGIC = b"L2R1"
_VERSION = 1
_HEADER = struct.Struct(">4sBBBBIdIqII")
_RANS_HEADER = struct.Struct(">4sIHI")
_RANS_MAGIC = b"R12S"
_RANS_SCALE_BITS = 12
_RANS_SCALE = 1 << _RANS_SCALE_BITS
_RANS_BYTE_L = 1 << 23
_WEIGHT_SCALE = 1 << 20
_PREDICTORS = {"none": 0, "delta": 1, "ar8": 2, "volterra": 3}
_PREDICTOR_NAMES = {value: key for key, value in _PREDICTORS.items()}
_MAX_I64 = (1 << 63) - 1
_MIN_I64 = -(1 << 63)


def _zigzag_encode(value: int) -> int:
    return 2 * value if value >= 0 else -2 * value - 1


def _zigzag_decode(value: int) -> int:
    return value // 2 if value % 2 == 0 else -(value // 2) - 1


def _put_uvarint(value: int) -> bytes:
    if value < 0 or value > (1 << 64) - 1:
        raise ValueError("rANS escape is outside the supported signed-int64 range")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7f) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _get_uvarint(data: memoryview, offset: int) -> tuple[int, int]:
    value = shift = 0
    for _ in range(10):
        if offset >= len(data):
            raise ValueError("Truncated rANS escape value")
        byte = int(data[offset]); offset += 1
        value |= (byte & 0x7f) << shift
        if not byte & 0x80:
            if value > (1 << 64) - 1:
                raise ValueError("Invalid rANS escape value")
            return value, offset
        shift += 7
    raise ValueError("Invalid rANS escape value")


def _normalized_frequencies(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(tokens, minlength=256).astype(np.int64)
    active = np.flatnonzero(counts)
    frequencies = np.zeros(256, dtype=np.int64)
    frequencies[active] = 1
    remaining = _RANS_SCALE - len(active)
    if remaining:
        scaled = remaining * counts[active] / counts[active].sum()
        whole = np.floor(scaled).astype(np.int64)
        frequencies[active] += whole
        left = remaining - int(whole.sum())
        if left:
            order = np.argsort(-(scaled - whole), kind="stable")
            frequencies[active[order[:left]]] += 1
    return active, frequencies


def _rans_encode(values: Iterable[int]) -> bytes:
    source = [int(value) for value in values]
    if not source:
        return _RANS_HEADER.pack(_RANS_MAGIC, 0, 0, 0)
    if any(value < _MIN_I64 or value > _MAX_I64 for value in source):
        raise ValueError("rANS values must fit signed int64")
    zigzag = [_zigzag_encode(value) for value in source]
    tokens = np.fromiter((value if value <= 254 else 255 for value in zigzag), dtype=np.uint8, count=len(zigzag))
    escapes = b"".join(_put_uvarint(value) for value in zigzag if value > 254)
    active, frequencies = _normalized_frequencies(tokens)
    cumulative = np.zeros(256, dtype=np.int64)
    run = 0
    for symbol in active:
        cumulative[symbol] = run
        run += int(frequencies[symbol])
    state = _RANS_BYTE_L
    emitted = bytearray()
    for symbol_value in tokens[::-1]:
        symbol = int(symbol_value); frequency = int(frequencies[symbol])
        threshold = ((_RANS_BYTE_L >> _RANS_SCALE_BITS) << 8) * frequency
        while state >= threshold:
            emitted.append(state & 0xff); state >>= 8
        state = ((state // frequency) << _RANS_SCALE_BITS) + (state % frequency) + int(cumulative[symbol])
    stream = state.to_bytes(4, "big") + bytes(reversed(emitted))
    header = _RANS_HEADER.pack(_RANS_MAGIC, len(source), len(active), len(stream))
    table = b"".join(bytes((int(symbol),)) + int(frequencies[symbol]).to_bytes(2, "big") for symbol in active)
    return header + table + stream + escapes


def _rans_decode(encoded: bytes) -> list[int]:
    data = memoryview(encoded)
    if len(data) < _RANS_HEADER.size:
        raise ValueError("Truncated rANS header")
    magic, count, table_size, stream_size = _RANS_HEADER.unpack(data[:_RANS_HEADER.size])
    if magic != _RANS_MAGIC or table_size > 256:
        raise ValueError("Invalid rANS stream header")
    if count == 0:
        if table_size or stream_size or len(data) != _RANS_HEADER.size:
            raise ValueError("Invalid empty rANS stream")
        return []
    if table_size == 0:
        raise ValueError("Missing rANS frequency table")
    offset = _RANS_HEADER.size
    table_end = offset + 3 * table_size; stream_end = table_end + stream_size
    if stream_end > len(data) or stream_size < 4:
        raise ValueError("Truncated rANS stream")
    frequencies = np.zeros(256, dtype=np.int64)
    for _ in range(table_size):
        symbol = int(data[offset]); frequency = int.from_bytes(data[offset + 1:offset + 3], "big"); offset += 3
        if frequency == 0 or frequencies[symbol] != 0:
            raise ValueError("Invalid rANS frequency table")
        frequencies[symbol] = frequency
    if int(frequencies.sum()) != _RANS_SCALE:
        raise ValueError("Invalid rANS frequency sum")
    cumulative = np.zeros(256, dtype=np.int64); slots = np.empty(_RANS_SCALE, dtype=np.uint8); run = 0
    for symbol in np.flatnonzero(frequencies):
        cumulative[symbol] = run; frequency = int(frequencies[symbol])
        slots[run:run + frequency] = symbol; run += frequency
    stream = data[table_end:stream_end]; state = int.from_bytes(stream[:4], "big"); position = 4
    tokens = np.empty(count, dtype=np.uint8)
    for index in range(count):
        slot = state & (_RANS_SCALE - 1); symbol = int(slots[slot])
        state = int(frequencies[symbol]) * (state >> _RANS_SCALE_BITS) + slot - int(cumulative[symbol])
        while state < _RANS_BYTE_L:
            if position >= len(stream):
                raise ValueError("Truncated rANS renormalization data")
            state = (state << 8) | int(stream[position]); position += 1
        tokens[index] = symbol
    escapes = []; escape_offset = stream_end
    for token in tokens:
        if int(token) == 255:
            value, escape_offset = _get_uvarint(data, escape_offset); escapes.append(value)
    if escape_offset != len(data):
        raise ValueError("Unexpected trailing bytes in rANS stream")
    escape_index = 0; result = []
    for token in tokens:
        symbol = int(token)
        if symbol == 255:
            value = escapes[escape_index]; escape_index += 1
        else:
            value = symbol
        decoded = _zigzag_decode(value)
        if decoded < _MIN_I64 or decoded > _MAX_I64:
            raise ValueError("Decoded value exceeds signed int64")
        result.append(decoded)
    return result


def _fit_ar8(deltas: list[int]) -> tuple[int, ...]:
    if len(deltas) <= 8:
        return (0,) * 9
    rows = np.asarray([deltas[index - 8:index] for index in range(8, len(deltas))], dtype=np.float64)
    targets = np.asarray(deltas[8:], dtype=np.float64)
    coefficients = np.linalg.lstsq(np.column_stack((rows, np.ones(len(rows)))), targets, rcond=None)[0]
    if not np.isfinite(coefficients).all():
        return (0,) * 9
    fixed = np.clip(np.rint(coefficients * _WEIGHT_SCALE), _MIN_I64, _MAX_I64).astype(np.int64)
    return tuple(int(value) for value in fixed)


def _volterra_features(history: list[int]) -> list[int]:
    d1, d2, d3, d4 = ([0] * max(0, 4 - len(history)) + history[-4:])
    return [d1, d2, d3, d4, d1*d1, d1*d2, d1*d3, d1*d4, d2*d2,
            d2*d3, d2*d4, d3*d3, d3*d4, d4*d4, 1]


def _fit_volterra(deltas: list[int]) -> tuple[int, ...]:
    """Fit a ridge model with fixed-order Python arithmetic for repeatability."""
    zeros = (0,) * 15
    if len(deltas) <= 4:
        return zeros
    rows = [_volterra_features(deltas[i-4:i]) for i in range(4, len(deltas))]
    if any(abs(v) > 2**500 for row in rows for v in row) or any(abs(v) > 2**500 for v in deltas[4:]):
        return zeros
    n = 15
    augmented = [[0.0] * (n + 1) for _ in range(n)]
    try:
        for row, target in zip(rows, deltas[4:]):
            x = [float(v) for v in row]; y = float(target)
            if not math.isfinite(y) or not all(math.isfinite(v) for v in x):
                return zeros
            for i in range(n):
                for j in range(n):
                    augmented[i][j] += x[i] * x[j]
                augmented[i][i] += 1e-4
                augmented[i][n] += x[i] * y
        # Deterministic Gauss-Jordan elimination; fixed pivot choice/order.
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: (abs(augmented[r][col]), -r))
            if augmented[pivot][col] == 0 or not math.isfinite(augmented[pivot][col]):
                return zeros
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
            divisor = augmented[col][col]
            augmented[col] = [v / divisor for v in augmented[col]]
            for row in range(n):
                if row == col:
                    continue
                factor = augmented[row][col]
                if factor:
                    augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[col])]
        coeffs = [augmented[i][n] for i in range(n)]
        if not all(math.isfinite(v) for v in coeffs):
            return zeros
        result = []
        for value in coeffs:
            scaled = value * _WEIGHT_SCALE
            if not math.isfinite(scaled):
                return zeros
            result.append(max(_MIN_I64, min(_MAX_I64, int(round(scaled)))))
        return tuple(result)
    except (OverflowError, ZeroDivisionError):
        return zeros


def _predict_delta(predictor: str, history: list[int], weights: tuple[int, ...]) -> int:
    if predictor == "none" or not history:
        return 0
    if predictor == "delta":
        return int(history[-1])
    if predictor == "volterra":
        features = _volterra_features(history)
        # Python integers provide exact, non-wrapping intermediate arithmetic.
        total = sum(int(w) * int(x) for w, x in zip(weights, features))
        scale = _WEIGHT_SCALE
    else:
        values = ([0] * max(0, 8 - len(history))) + history[-8:]
        total = sum(weight * value for weight, value in zip(weights[:8], values)) + weights[8] * _WEIGHT_SCALE
        scale = _WEIGHT_SCALE
    sign = -1 if total < 0 else 1
    quotient, remainder = divmod(abs(total), scale)
    if remainder * 2 > scale or (remainder * 2 == scale and quotient % 2):
        quotient += 1
    prediction = sign * quotient
    if prediction < _MIN_I64 or prediction > _MAX_I64:
        raise ValueError("Predictor output exceeds signed int64")
    return prediction


def _symbols_from_array(signal: np.ndarray, q_step: float) -> tuple[list[int], int]:
    array = np.asarray(signal)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("signal must be a non-empty one-dimensional NumPy array")
    if np.iscomplexobj(array):
        raise TypeError("complex-valued arrays are not supported")
    if array.dtype.kind == "f":
        if not np.isfinite(array).all():
            raise ValueError("signal values must all be finite")
        scaled = np.rint(array.astype(np.float64) / q_step)
        if not np.isfinite(scaled).all() or np.any(scaled < _MIN_I64) or np.any(scaled > _MAX_I64):
            raise ValueError("quantized signal values exceed signed int64")
        return [int(v) for v in scaled], 1
    if array.dtype.kind in "iu":
        if array.dtype.kind == "u" and np.any(array > _MAX_I64):
            raise ValueError("integer signal values exceed signed int64")
        return [int(v) for v in array], 0
    raise TypeError("signal must have an integer or floating-point dtype")


def _restore_symbols(symbols: list[int], kind: int, q_step: float) -> np.ndarray:
    return np.asarray(symbols, dtype=np.int64) if kind == 0 else np.asarray(symbols, dtype=np.float64) * q_step


def _parse_packet(bitstream: bytes) -> tuple[str, int, float, int, int, tuple[int, ...], bytes, bytes]:
    if not isinstance(bitstream, (bytes, bytearray, memoryview)):
        raise TypeError("bitstream must be bytes-like")
    packet = memoryview(bitstream)
    if len(packet) < _HEADER.size:
        raise ValueError("Truncated L2R1 packet header")
    magic, version, predictor_code, kind, weight_count, count, q_step, coarse_step, anchor, base_size, enhancement_size = _HEADER.unpack(packet[:_HEADER.size])
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("Unsupported L2R1 packet")
    if predictor_code not in _PREDICTOR_NAMES or kind not in (0, 1):
        raise ValueError("Invalid L2R1 predictor or signal type")
    predictor = _PREDICTOR_NAMES[predictor_code]
    expected_weights = 9 if predictor == "ar8" else 15 if predictor == "volterra" else 0
    if weight_count != expected_weights:
        raise ValueError("Invalid L2R1 predictor-weight count")
    if count < 1 or coarse_step < 1 or not math.isfinite(q_step) or q_step <= 0:
        raise ValueError("Invalid L2R1 packet parameters")
    offset = _HEADER.size; weights_end = offset + 8 * weight_count
    payload_end = weights_end + base_size + enhancement_size
    if payload_end != len(packet):
        raise ValueError("L2R1 packet length does not match its header")
    weights = tuple(struct.unpack_from(">" + "q" * weight_count, packet, offset)) if weight_count else ()
    offset = weights_end
    return predictor, kind, q_step, coarse_step, anchor, weights, bytes(packet[offset:offset+base_size]), bytes(packet[offset+base_size:payload_end])


class L2R1Codec:
    """Encoder and layered decoder for the standalone L2R1 sensor codec."""
    @staticmethod
    def encode(signal: np.ndarray, predictor: str = "ar8", q_step: float = 0.005, coarse_step: int = 4) -> bytes:
        if predictor == "auto":
            packets = [L2R1Codec.encode(signal, predictor=name, q_step=q_step, coarse_step=coarse_step)
                       for name in ("none", "delta", "ar8", "volterra")]
            return min(packets, key=len)
        if predictor not in _PREDICTORS:
            raise ValueError("predictor must be 'none', 'delta', 'ar8', 'volterra', or 'auto'")
        try:
            q_step = float(q_step)
        except (TypeError, ValueError) as error:
            raise ValueError("q_step must be a positive finite number") from error
        if not math.isfinite(q_step) or q_step <= 0:
            raise ValueError("q_step must be a positive finite number")
        if isinstance(coarse_step, (bool, np.bool_)) or int(coarse_step) != coarse_step or coarse_step < 1:
            raise ValueError("coarse_step must be a positive integer")
        coarse_step = int(coarse_step)
        symbols, kind = _symbols_from_array(signal, q_step)
        if len(symbols) > 0xffffffff:
            raise ValueError("signal is too long for the L2R1 packet format")
        deltas = [symbols[i] - symbols[i-1] for i in range(1, len(symbols))]
        if any(v < _MIN_I64 or v > _MAX_I64 for v in deltas):
            raise ValueError("signal delta exceeds signed int64")
        weights = _fit_ar8(deltas) if predictor == "ar8" else _fit_volterra(deltas) if predictor == "volterra" else ()
        history: list[int] = []; coarse_residuals = []; enhancements = []
        for true_delta in deltas:
            prediction = _predict_delta(predictor, history, weights)
            residual = true_delta - prediction
            coarse_residual = coarse_step * int(np.rint(residual / coarse_step))
            base_delta = prediction + coarse_residual
            enhancement = true_delta - base_delta
            if any(v < _MIN_I64 or v > _MAX_I64 for v in (coarse_residual, base_delta, enhancement)):
                raise ValueError("encoded residual exceeds signed int64")
            coarse_residuals.append(coarse_residual); enhancements.append(enhancement)
            history.append(base_delta)
            if len(history) > 8:
                history.pop(0)
        base_stream = _rans_encode(coarse_residuals); enhancement_stream = _rans_encode(enhancements)
        header = _HEADER.pack(_MAGIC, _VERSION, _PREDICTORS[predictor], kind, len(weights), len(symbols), q_step,
                              coarse_step, symbols[0], len(base_stream), len(enhancement_stream))
        weight_bytes = struct.pack(">" + "q" * len(weights), *weights) if weights else b""
        return header + weight_bytes + base_stream + enhancement_stream

    @staticmethod
    def decode_preview(bitstream: bytes) -> np.ndarray:
        predictor, kind, q_step, _, anchor, weights, base_stream, _ = _parse_packet(bitstream)
        history: list[int] = []; symbols = [anchor]
        for residual in _rans_decode(base_stream):
            base_delta = _predict_delta(predictor, history, weights) + residual
            if base_delta < _MIN_I64 or base_delta > _MAX_I64:
                raise ValueError("Decoded preview exceeds signed int64")
            next_symbol = symbols[-1] + base_delta
            if next_symbol < _MIN_I64 or next_symbol > _MAX_I64:
                raise ValueError("Decoded preview symbol exceeds signed int64")
            symbols.append(next_symbol); history.append(base_delta)
            if len(history) > 8: history.pop(0)
        return _restore_symbols(symbols, kind, q_step)

    @staticmethod
    def decode_full(bitstream: bytes) -> np.ndarray:
        predictor, kind, q_step, _, anchor, weights, base_stream, enhancement_stream = _parse_packet(bitstream)
        residuals = _rans_decode(base_stream); enhancements = _rans_decode(enhancement_stream)
        if len(residuals) != len(enhancements):
            raise ValueError("L2R1 base and enhancement layer lengths differ")
        history: list[int] = []; symbols = [anchor]
        for residual, enhancement in zip(residuals, enhancements):
            base_delta = _predict_delta(predictor, history, weights) + residual
            full_delta = base_delta + enhancement
            if not (_MIN_I64 <= base_delta <= _MAX_I64 and _MIN_I64 <= full_delta <= _MAX_I64):
                raise ValueError("Decoded L2R1 delta exceeds signed int64")
            next_symbol = symbols[-1] + full_delta
            if next_symbol < _MIN_I64 or next_symbol > _MAX_I64:
                raise ValueError("Decoded L2R1 symbol exceeds signed int64")
            symbols.append(next_symbol); history.append(base_delta)
            if len(history) > 8: history.pop(0)
        return _restore_symbols(symbols, kind, q_step)


def _demo() -> None:
    sample_count = 1200; time = np.arange(sample_count, dtype=np.float64)
    signal = 0.65*np.sin(2*np.pi*time/93.) + 0.18*np.sin(2*np.pi*time/17.) + 0.0015*time
    signal[410:432] += np.linspace(0., .7, 22); signal[432:454] += np.linspace(.7, 0., 22)
    q_step = .005; quantized = np.rint(signal / q_step) * q_step; raw_bytes = len(quantized) * 8
    print("L2R1 standalone codec demo (float64 quantized source; 12-bit rANS)")
    print(f"{'Predictor':>10s} {'Preview PSNR (dB)':>19s} {'Preview ratio':>15s} {'Full lossless ratio':>20s} {'Packet bytes':>14s} {'Verified':>10s}")
    for predictor in ("none", "delta", "ar8", "volterra", "auto"):
        packet = L2R1Codec.encode(signal, predictor=predictor, q_step=q_step, coarse_step=4)
        preview = L2R1Codec.decode_preview(packet); recovered = L2R1Codec.decode_full(packet)
        mse = float(np.mean((quantized-preview)**2)); peak = float(np.ptp(quantized))
        psnr = math.inf if mse == 0 else 10*math.log10(max(peak*peak, 1e-30)/mse)
        _, _, _, _, _, _, base_stream, _ = _parse_packet(packet)
        preview_ratio = raw_bytes / max(len(base_stream), 1)
        verified = bool(np.array_equal(recovered, quantized))
        assert verified, f"lossless reconstruction failed for predictor={predictor}"
        print(f"{predictor:>10s} {psnr:19.3f} {preview_ratio:14.3f}x {raw_bytes/max(len(packet),1):19.3f}x {len(packet):14d} {str(verified):>10s}")


if __name__ == "__main__":
    _demo()
