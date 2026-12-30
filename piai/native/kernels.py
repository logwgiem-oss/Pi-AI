"""PiAI's first independent CPU tensor kernels.

These kernels decode common GGUF quantisation blocks into Python floats and
provide a small reference matrix-vector operation. They are deliberately a
correctness-first foundation, not yet a complete transformer inference engine.
No third-party inference runtime is imported here.
"""
from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence


class KernelError(ValueError):
    """Invalid tensor type, shape, or payload."""


def _half(data: bytes, offset: int = 0) -> float:
    return struct.unpack_from("<e", data, offset)[0]


def decode_q4_0(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q4_0 blocks (32 values, fp16 scale, 16 packed bytes)."""
    if elements < 0 or elements % 32:
        raise KernelError("Q4_0 element count must be a non-negative multiple of 32.")
    expected = (elements // 32) * 18
    if len(data) != expected:
        raise KernelError(f"Q4_0 payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 18):
        scale = _half(data, base)
        packed = data[base + 2:base + 18]
        # GGML stores the low nibbles for the first 16 values and high nibbles
        # for the second 16; each unsigned nibble is centred at 8.
        output.extend(scale * ((byte & 0x0F) - 8) for byte in packed)
        output.extend(scale * ((byte >> 4) - 8) for byte in packed)
    return output


def decode_q4_1(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q4_1 blocks (32 values, fp16 scale/min, 16 packed bytes)."""
    if elements < 0 or elements % 32:
        raise KernelError("Q4_1 element count must be a non-negative multiple of 32.")
    expected = (elements // 32) * 20
    if len(data) != expected:
        raise KernelError(f"Q4_1 payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 20):
        scale, minimum = _half(data, base), _half(data, base + 2)
        packed = data[base + 4:base + 20]
        output.extend(scale * (byte & 0x0F) + minimum for byte in packed)
        output.extend(scale * (byte >> 4) + minimum for byte in packed)
    return output


def decode_q5_0(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q5_0 blocks (32 values, fp16 scale, high bits, packed nibbles)."""
    if elements < 0 or elements % 32:
        raise KernelError("Q5_0 element count must be a non-negative multiple of 32.")
    expected = (elements // 32) * 22
    if len(data) != expected:
        raise KernelError(f"Q5_0 payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 22):
        scale = _half(data, base)
        high = int.from_bytes(data[base + 2:base + 6], "little")
        packed = data[base + 6:base + 22]
        for i, byte in enumerate(packed):
            lo = (byte & 15) | (((high >> i) & 1) << 4)
            hi = (byte >> 4) | (((high >> (i + 16)) & 1) << 4)
            output.append(scale * (lo - 16))
        for i, byte in enumerate(packed):
            hi = (byte >> 4) | (((high >> (i + 16)) & 1) << 4)
            output.append(scale * (hi - 16))
    return output


def decode_q5_1(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q5_1 blocks (32 values, fp16 scale/min, high bits, nibbles)."""
    if elements < 0 or elements % 32:
        raise KernelError("Q5_1 element count must be a non-negative multiple of 32.")
    expected = (elements // 32) * 24
    if len(data) != expected:
        raise KernelError(f"Q5_1 payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 24):
        scale, minimum = _half(data, base), _half(data, base + 2)
        high = int.from_bytes(data[base + 4:base + 8], "little")
        packed = data[base + 8:base + 24]
        for i, byte in enumerate(packed):
            lo = (byte & 15) | (((high >> i) & 1) << 4)
            output.append(scale * lo + minimum)
        for i, byte in enumerate(packed):
            hi = (byte >> 4) | (((high >> (i + 16)) & 1) << 4)
            output.append(scale * hi + minimum)
    return output


def decode_q8_0(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q8_0 blocks (32 signed bytes and one fp16 scale)."""
    if elements < 0 or elements % 32:
        raise KernelError("Q8_0 element count must be a non-negative multiple of 32.")
    expected = (elements // 32) * 34
    if len(data) != expected:
        raise KernelError(f"Q8_0 payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 34):
        scale = _half(data, base)
        values = struct.unpack_from("<32b", data, base + 2)
        output.extend(scale * value for value in values)
    return output


def matvec(weights: Sequence[float], vector: Sequence[float],
           rows: int, columns: int) -> list[float]:
    """Multiply a row-major dense matrix by a vector (reference CPU kernel)."""
    if rows < 0 or columns < 0:
        raise KernelError("Matrix dimensions cannot be negative.")
    if len(weights) != rows * columns or len(vector) != columns:
        raise KernelError("Matrix or vector size does not match the supplied shape.")
    result: list[float] = []
    for row in range(rows):
        start = row * columns
        result.append(math.fsum(weights[start + col] * vector[col]
                                for col in range(columns)))
    return result


def decode_q4_k(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q4_K blocks (256 values, 144 bytes per block).

    Each block stores fp16 super-scales d/dmin, twelve packed 6-bit
    scale/min values, then 128 bytes containing paired 4-bit values.
    """
    if elements < 0 or elements % 256:
        raise KernelError("Q4_K element count must be a non-negative multiple of 256.")
    expected = (elements // 256) * 144
    if len(data) != expected:
        raise KernelError(f"Q4_K payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 144):
        d, dmin = _half(data, base), _half(data, base + 2)
        packed_scales = data[base + 4:base + 16]
        qs = data[base + 16:base + 144]
        scales, mins = [], []
        for j in range(8):
            if j < 4:
                scales.append(packed_scales[j] & 0x3F)
                mins.append(packed_scales[j + 4] & 0x3F)
            else:
                scales.append((packed_scales[j + 4] & 0x0F) |
                              ((packed_scales[j - 4] >> 6) << 4))
                mins.append((packed_scales[j + 4] >> 4) |
                            ((packed_scales[j] >> 6) << 4))
        # Four 64-value groups. Each 32-byte chunk contains 32
        # low-nibble values followed by 32 high-nibble values.
        for group in range(4):
            chunk = qs[group * 32:(group + 1) * 32]
            for half in range(2):
                scale, minimum = d * scales[group * 2 + half], dmin * mins[group * 2 + half]
                if half == 0:
                    output.extend(scale * (byte & 15) - minimum for byte in chunk)
                else:
                    output.extend(scale * (byte >> 4) - minimum for byte in chunk)
    return output


def decode_q2_k(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q2_K blocks (256 values, 84 bytes per block)."""
    if elements < 0 or elements % 256:
        raise KernelError("Q2_K element count must be a non-negative multiple of 256.")
    expected = (elements // 256) * 84
    if len(data) != expected:
        raise KernelError(f"Q2_K payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 84):
        scales = data[base:base + 16]
        qs = data[base + 16:base + 80]
        d, dmin = _half(data, base + 80), _half(data, base + 82)
        # Each byte lane carries four 2-bit planes. GGML's logical
        # order is lane-major across four 32-value planes, not plane-major.
        values = [0.0] * 256
        for half in range(2):
            chunk = qs[half * 32:(half + 1) * 32]
            for lane, packed in enumerate(chunk):
                for plane in range(4):
                    group = half * 8 + plane * 2 + (lane // 16)
                    scale = scales[group] & 0x0F
                    minimum = scales[group] >> 4
                    quant = (packed >> (2 * plane)) & 0x03
                    index = half * 128 + plane * 32 + lane
                    values[index] = d * scale * quant - dmin * minimum
        output.extend(values)
    return output


def _unpack_k_scales(data: bytes) -> tuple[list[int], list[int]]:
    """Unpack the eight 6-bit scale and minimum pairs used by K-quants."""
    if len(data) != 12:
        raise KernelError("K-quant scale metadata must contain 12 bytes.")
    scales, mins = [], []
    for j in range(4):
        scales.append(data[j] & 0x3F)
        mins.append(data[j + 4] & 0x3F)
    for j in range(4, 8):
        scales.append((data[j + 4] & 0x0F) | ((data[j - 4] >> 6) << 4))
        mins.append((data[j + 4] >> 4) | ((data[j] >> 6) << 4))
    return scales, mins


def decode_q5_k(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q5_K blocks (256 values, 176 bytes per block)."""
    if elements < 0 or elements % 256:
        raise KernelError("Q5_K element count must be a non-negative multiple of 256.")
    expected = (elements // 256) * 176
    if len(data) != expected:
        raise KernelError(f"Q5_K payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 176):
        d, dmin = _half(data, base), _half(data, base + 2)
        scales, mins = _unpack_k_scales(data[base + 4:base + 16])
        qh = data[base + 16:base + 48]
        qs = data[base + 48:base + 176]
        for group in range(4):
            first, second = [], []
            for i in range(32):
                packed = qs[group * 32 + i]
                high = qh[i]
                q0 = (packed & 15) | (((high >> (2 * group)) & 1) << 4)
                q1 = (packed >> 4) | (((high >> (2 * group + 1)) & 1) << 4)
                first.append(d * scales[group * 2] * q0 - dmin * mins[group * 2])
                second.append(d * scales[group * 2 + 1] * q1 - dmin * mins[group * 2 + 1])
            output.extend(first)
            output.extend(second)
    return output


def decode_q6_k(data: bytes, elements: int) -> list[float]:
    """Decode GGML Q6_K blocks (256 values, 210 bytes per block)."""
    if elements < 0 or elements % 256:
        raise KernelError("Q6_K element count must be a non-negative multiple of 256.")
    expected = (elements // 256) * 210
    if len(data) != expected:
        raise KernelError(f"Q6_K payload has {len(data)} bytes; expected {expected}.")
    output: list[float] = []
    for base in range(0, len(data), 210):
        ql = data[base:base + 128]
        qh = data[base + 128:base + 192]
        scales = struct.unpack_from("<16b", data, base + 192)
        d = _half(data, base + 208)
        values = [0.0] * 256
        for half in range(2):
            low = ql[half * 64:half * 64 + 64]
            high = qh[half * 32:half * 32 + 32]
            for i in range(32):
                a, b = low[i], low[i + 32]
                h = high[i]
                quantized = (
                    (a & 15) | ((h & 3) << 4),
                    (b & 15) | (((h >> 2) & 3) << 4),
                    (a >> 4) | (((h >> 4) & 3) << 4),
                    (b >> 4) | (((h >> 6) & 3) << 4),
                )
                indexes = (i, i + 32, i + 64, i + 96)
                scale_indexes = (i // 16, i // 16 + 2, i // 16 + 4, i // 16 + 6)
                for index, q, scale_index in zip(indexes, quantized, scale_indexes):
                    values[half * 128 + index] = d * scales[half * 8 + scale_index] * (q - 32)
        output.extend(values)
    return output
