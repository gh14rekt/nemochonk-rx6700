"""Small, pinned native encodings needed by Qwen4 MTP/head preparation.

Q8_0 follows ggml quantize_row_q8_0_ref at llama.cpp
3cf03257f219afbe7334045ff7c6a06ac68c627d, including roundf ties away from
zero. The Q5_K decoder and BF16 conversion retain the operation order from
webzone/strata-gfx906 57471502fcea7db6c958c67e86915ee92ab50b7d.
Only the selected Qwen4 weight formats are admitted; unsupported input fails.
"""
from __future__ import annotations

import numpy as np

GGML_PIN = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
MTP_DONOR_PIN = "57471502fcea7db6c958c67e86915ee92ab50b7d"


def q8_0(values: np.ndarray) -> bytes:
    a = np.ascontiguousarray(values, dtype=np.float32)
    if a.ndim < 1 or a.shape[-1] % 32 or not np.isfinite(a).all():
        raise ValueError("Q8_0 needs finite rows divisible by 32")
    x = a.reshape(-1, 32)
    d = np.abs(x).max(axis=1, keepdims=True) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    v = x * inv
    av = np.abs(v)
    lo = np.floor(av)
    q = np.sign(v) * (lo + np.floor(np.float32(2) * (av - lo)))
    d16 = d.astype("<f2")
    if not np.isfinite(d16).all():
        raise ValueError("Q8_0 scale exceeds finite FP16 range")
    out = np.empty((len(x), 34), np.uint8)
    out[:, :2] = d16.view(np.uint8)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out.tobytes()


def bf16(values: np.ndarray) -> bytes:
    a = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(a).all():
        raise ValueError("BF16 preparation refuses nonfinite values")
    u = a.view("<u4")
    rounded = (u.astype(np.uint64) + 0x7fff + ((u >> 16) & 1)) >> 16
    raw = rounded.astype("<u2")
    if not np.isfinite((raw.astype("<u4") << 16).view("<f4")).all():
        raise ValueError("BF16 conversion overflow")
    return raw.tobytes()


def dequantize(raw: bytes | np.ndarray, kind: str) -> np.ndarray:
    a = np.frombuffer(raw, np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, np.uint8)
    a = np.ascontiguousarray(a).reshape(-1)
    if kind == "F32":
        out = a.view("<f4")
    elif kind == "BF16":
        out = (a.view("<u2").astype("<u4") << 16).view("<f4")
    elif kind == "Q8_0":
        b = a.reshape(-1, 34)
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)
        out = b[:, 2:].view(np.int8).astype(np.float32) * d
    elif kind == "Q5_K":
        b = a.reshape(-1, 176)
        n = len(b)
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)
        dm = np.ascontiguousarray(b[:, 2:4]).view("<f2").astype(np.float32)
        s = b[:, 4:16]
        scales = np.concatenate([s[:, :4] & 63,
                                 (s[:, 8:] & 15) | ((s[:, :4] >> 2) & 48)], axis=1)
        mins = np.concatenate([s[:, 4:8] & 63,
                               (s[:, 8:] >> 4) | ((s[:, 4:8] >> 2) & 48)], axis=1)
        dd = (d * scales.astype(np.float32)).reshape(n, 8, 1)
        mm = (dm * mins.astype(np.float32)).reshape(n, 8, 1)
        ql = ((b[:, 48:].reshape(n, 4, 1, 32) >>
               np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)) & 15).reshape(n, 8, 32)
        qh = ((b[:, 16:48].reshape(n, 1, 1, 32) >>
               np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)) & 1).reshape(n, 8, 32)
        out = dd * (ql | (qh << 4)).astype(np.float32) - mm
    else:
        raise ValueError(f"unsupported Qwen4 preparation format: {kind}")
    if not np.isfinite(out).all():
        raise ValueError(f"nonfinite decoded {kind} weights")
    return out.reshape(-1)
