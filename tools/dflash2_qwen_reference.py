#!/usr/bin/env python3
"""Qwen4 DFlash2 FP32 CPU oracle; no GPU or external GGUF package.

Adapted from the retained Qwen3.8 NumPy oracle and checked against the pinned
webzone donor Torch equations. Floating reductions need tolerance, not bit parity.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import sys

# Pin both before importing NumPy (OpenBLAS otherwise inherits the host default).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = os.environ.get("DF2_REF_THREADS", "2")
import numpy as np

from gguf_reader import GGUFFile, BLOCK_GEOMETRY

PRECISIONS = ("BF16", "Q8_0", "Q4_0")
WINDOW_MODES = ("trtllm", "per-query")
W, FF, LAYERS, NQ, NKV, HD = 2048, 6144, 5, 16, 2, 128
VOCAB, MASK, WINDOW, GROUP, RANK, TOPK = 248320, 248077, 2048, 16, 256, 16
TAPS = (19, 23, 27, 31, 35)
EPS = np.float32(1e-6)
INV_FREQ = np.float32(1) / (np.float32(10000000) ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
ATTN_SCALE = np.float32(1 / np.sqrt(HD))
CODEBOOKS = ("selector_predecessor.weight", "selector_successor.weight")
# Canonical (GGUF name -> [safetensors name, NumPy shape]). No Q/K permutation
# for this NeoX-style checkpoint; GGUF reader already exposes row-major bytes.
SPEC = {
    "fc.weight": ("fc.weight", (W, len(TAPS) * W)),
    "enc.output_norm.weight": ("hidden_norm.weight", (W,)),
    "output_norm.weight": ("norm.weight", (W,)),
    "selector_hidden.weight": ("candidate_selector.hidden_projection.weight", (RANK, W)),
    CODEBOOKS[0]: ("candidate_selector.predecessor_codebook", (VOCAB, RANK)),
    CODEBOOKS[1]: ("candidate_selector.successor_codebook", (VOCAB, RANK)),
}
LAYER_SPEC = {
    "attn_norm.weight": ("input_layernorm.weight", (W,)),
    "ffn_norm.weight": ("post_attention_layernorm.weight", (W,)),
    "attn_q.weight": ("self_attn.q_proj.weight", (NQ * HD, W)),
    "attn_k.weight": ("self_attn.k_proj.weight", (NKV * HD, W)),
    "attn_v.weight": ("self_attn.v_proj.weight", (NKV * HD, W)),
    "attn_output.weight": ("self_attn.o_proj.weight", (W, NQ * HD)),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", (HD,)),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", (HD,)),
    "ffn_gate.weight": ("mlp.gate_proj.weight", (FF, W)),
    "ffn_up.weight": ("mlp.up_proj.weight", (FF, W)),
    "ffn_down.weight": ("mlp.down_proj.weight", (W, FF)),
}
for _prefix, _hf in (("attn", "attention_conv"), ("ffn", "mlp_conv")):
    LAYER_SPEC[f"{_prefix}_conv_proj.weight"] = (f"{_hf}.kernel_projection.weight", (4 * W // GROUP, W))
    LAYER_SPEC[f"{_prefix}_conv_base"] = (f"{_hf}.base_kernel", (2, 2, W))
for _i in range(LAYERS):
    SPEC.update({f"blk.{_i}.{k}": (f"layers.{_i}.{hf}", shape) for k, (hf, shape) in LAYER_SPEC.items()})


def ready(path):
    path = Path(path)
    if Path(str(path) + ".aria2").exists():
        raise FileNotFoundError(f"download still in progress: {path}.aria2")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def dequantize(raw, kind):
    """Independent array implementation of the actual draft/target row formats."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if kind == "F32":
        return raw.view("<f4").reshape(-1).copy()
    if kind == "F16":
        return raw.view("<f2").reshape(-1).astype(np.float32)
    if kind == "BF16":
        return (raw.view("<u2").reshape(-1).astype(np.uint32) << 16).view(np.float32)
    if kind in ("Q4_0", "Q8_0"):
        size = 18 if kind == "Q4_0" else 34
        b = raw.reshape(-1, size)
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)
        q = (np.concatenate((b[:, 2:] & 15, b[:, 2:] >> 4), axis=1).astype(np.int16) - 8
             if kind == "Q4_0" else b[:, 2:].view(np.int8))
        return (d * q).reshape(-1)
    if kind in ("Q4_K", "Q5_K"):
        b = raw.reshape(-1, 176 if kind == "Q5_K" else 144)
        d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)
        dm = np.ascontiguousarray(b[:, 2:4]).view("<f2").astype(np.float32)
        sc = b[:, 4:16]
        scales = np.concatenate((sc[:, :4] & 63,
                                 (sc[:, 8:12] & 15) | ((sc[:, :4] >> 6) << 4)), axis=1)
        mins = np.concatenate((sc[:, 4:8] & 63,
                               (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)), axis=1)
        qs = b[:, 48 if kind == "Q5_K" else 16:].reshape(-1, 4, 32)
        q = np.stack((qs & 15, qs >> 4), axis=2).reshape(-1, 8, 32)
        if kind == "Q5_K":
            q = q | (((b[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1) << 4)
        return ((d * scales)[:, :, None] * q - (dm * mins)[:, :, None]).reshape(-1)
    raise ValueError(f"reference does not support row format {kind}")


class GGUF:
    def __init__(self, path):
        self.path = ready(path)
        self.reader = GGUFFile(self.path)
        self.tensors = {t.name: t for t in self.reader.tensors}

    def shape(self, name):
        return tuple(self.tensors[name].shape[::-1])

    def f32(self, name, rows=None):
        t = self.tensors[name]
        shape = self.shape(name)
        block, size = BLOCK_GEOMETRY[t.type_name]
        columns = int(np.prod(shape[1:]))
        if columns % block:
            raise ValueError(f"{name}: row does not contain whole quantization blocks")
        data = np.memmap(self.path, mode="r", dtype=np.uint8,
                         offset=self.reader.data_start + t.offset,
                         shape=(shape[0], columns // block * size))
        if rows is not None:
            data = data[rows]
            shape = (len(data), *shape[1:])
        return dequantize(data, t.type_name).reshape(shape)

    def meta(self, name, default=None):
        return self.reader.metadata.get(name, default)

class SafeTensors:
    """Read-only BF16 safetensors reader, without importing torch."""
    def __init__(self, path):
        self.path = ready(path)
        with self.path.open("rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError("truncated safetensors header length")
            size, = struct.unpack("<Q", raw)
            if not 2 <= size <= min(100_000_000, self.path.stat().st_size - 8):
                raise ValueError("invalid safetensors header length")
            self.header = json.loads(f.read(size))
        self.header.pop("__metadata__", None)
        self.names = {k: k.removeprefix("model.") for k in self.header}
        inverse = {v: k for k, v in self.names.items()}
        if len(inverse) != len(self.header) or set(inverse) != {hf for hf, _ in SPEC.values()}:
            raise ValueError(f"unexpected safetensors inventory: {sorted(set(inverse) ^ {hf for hf, _ in SPEC.values()})}")
        self.tensors = {name: self.header[inverse[hf]] for name, (hf, _) in SPEC.items()}
        self.data = np.memmap(self.path, mode="r", dtype=np.uint8, offset=8 + size)

    def shape(self, name):
        return tuple(self.tensors[name]["shape"])

    def f32(self, name, rows=None):
        t = self.tensors[name]
        lo, hi = t["data_offsets"]
        if t["dtype"] != "BF16" or not 0 <= lo <= hi <= self.data.size or hi - lo != 2 * np.prod(t["shape"]):
            raise ValueError(f"{name}: expected a complete BF16 tensor")
        a = self.data[lo:hi].view("<u2").reshape(t["shape"])
        if rows is not None:
            a = a[rows]
        return (a.astype(np.uint32) << 16).view(np.float32)


def open_draft(path):
    path = Path(path)
    src = SafeTensors(path) if path.suffix == ".safetensors" else GGUF(path)
    if set(src.tensors) != SPEC.keys():
        raise ValueError(f"{path}: unexpected tensor inventory: {sorted(set(src.tensors) ^ SPEC.keys())}")
    for name, (_, expected) in SPEC.items():
        if src.shape(name) != expected:
            raise ValueError(f"{name}: expected {expected}, found {src.shape(name)}")
    if isinstance(src, GGUF):
        for key, expected in {
            "general.architecture": "dflash", "dflash.target_layers": [i + 1 for i in TAPS],
            "dflash.tap_style": "block-input", "dflash.rope.freq_base": 10000000,
            "dflash.block_size": 8, "dflash.conv_kernel_size": 2, "dflash.conv_group_size": GROUP,
            "dflash.selector_rank": RANK, "dflash.selector_top_k": TOPK,
            "dflash.attention.sliding_window": WINDOW, "tokenizer.ggml.mask_token_id": MASK,
        }.items():
            got = src.meta(key)
            if isinstance(got, np.ndarray):
                got = got.tolist()
            if got != expected:
                raise ValueError(f"{path}: {key}={got!r}, expected {expected!r}")
    return src


def assert_bf16_parity(gguf_src, st_src, chunk=2048):
    """Check every coefficient in the 81 tensors after exact BF16->F32 promotion."""
    elements = 0
    for name, (_, shape) in SPEC.items():
        for lo in range(0, shape[0], chunk):
            sl = slice(lo, lo + chunk)
            a, b = gguf_src.f32(name, sl), st_src.f32(name, sl)
            if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
                raise AssertionError(f"BF16 parity failed: {name} rows {lo}:{lo+len(a)}; "
                                     f"max abs delta {float(np.max(np.abs(a-b))):.9g}")
            elements += a.size
    return {"tensors": len(SPEC), "coefficients": elements, "bitwise_f32": True}


def token_id(value):
    if not isinstance(value, (int, np.integer)) or not 0 <= value < VOCAB:
        raise ValueError(f"token ID outside [0,{VOCAB}): {value}")
    return int(value)


class Target:
    """Decode only requested embeddings and one 4096-row head chunk at a time."""
    def __init__(self, path, head_chunk=4096):
        self.src = GGUF(path)
        for name in ("token_embd.weight", "output.weight"):
            if self.src.shape(name) != (VOCAB, W):
                raise ValueError(f"{name}: target geometry differs from the Qwen4 drafter")
        self.head_chunk = head_chunk
        self.mask = self.src.f32("token_embd.weight", [MASK])[0]

    def embed_block(self, anchors, B):
        x = np.empty((len(anchors), B, W), dtype=np.float32)
        x[:, 0] = self.src.f32("token_embd.weight", anchors)
        x[:, 1:] = self.mask
        return x

    def logits(self, hidden):
        x = hidden.reshape(-1, W)
        out = np.empty((len(x), VOCAB), dtype=np.float32)
        for lo in range(0, VOCAB, self.head_chunk):
            hi = min(VOCAB, lo + self.head_chunk)
            head = self.src.f32("output.weight", slice(lo, hi))
            out[:, lo:hi] = x @ head.T
        return out.reshape(*hidden.shape[:-1], VOCAB)

def linear(x, w):
    """One GEMM across requests and block rows, not one weight scan per request."""
    return (x.reshape(-1, w.shape[1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])


def rms(x, scale):
    return (x * (np.float32(1) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS))) * scale


def rope(x, pos):
    """x [..., heads, 128], pos [...] -> full-width NeoX rotate_half."""
    phase = np.asarray(pos, dtype=np.float32)[..., None, None] * INV_FREQ
    c, s = np.cos(phase), np.sin(phase)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)


def conv(x, base, coef):
    """x [batch, rows, W]; coef [batch, rows, tap=2, groups]; no cross-block state."""
    y = x.reshape(*x.shape[:-1], W // GROUP, GROUP)
    a = base.reshape(2, W // GROUP, GROUP)
    prev = np.zeros_like(y)
    prev[:, 1:] = y[:, :-1]
    # Keep the donor Torch equation's separate base and dynamic products; the
    # GPU fuses (base + coefficient) before multiplication. Compare numerically.
    out = a[0] * y
    out = out + coef[:, :, 0, :, None] * y
    out = out + a[1] * prev
    out = out + coef[:, :, 1, :, None] * prev
    return out.reshape(x.shape)


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def silu(x):
    # Stable sigmoid in float32. Values outside the float32 range of exp
    # saturate via exp(-abs(x)) without producing overflow warnings.
    e = np.exp(-np.abs(x))
    return x * np.where(x >= 0, np.float32(1), e) / (np.float32(1) + e)


def topk(logits, k=TOPK):
    """F32 unary descending, token ID ascending on ties, including at cutoff."""
    rows = logits.reshape(-1, logits.shape[-1])
    iv = np.empty((len(rows), k), dtype=np.int32)
    uv = np.empty((len(rows), k), dtype=np.float32)
    for i, row in enumerate(rows):
        if not np.isfinite(row).all():
            raise ValueError("nonfinite LM-head logits (check taps and inputs)")
        cutoff = np.partition(row, len(row) - k)[-k]
        above = np.flatnonzero(row > cutoff)
        tied = np.flatnonzero(row == cutoff)[:k - len(above)]
        ids = np.concatenate((above, tied))
        ids = ids[np.lexsort((ids, -row[ids]))]
        iv[i], uv[i] = ids, row[ids]
    shape = (*logits.shape[:-1], k)
    return iv.reshape(shape), uv.reshape(shape)


@dataclass(frozen=True)
class PrefixKV:
    positions: np.ndarray  # [N], sorted absolute positions
    keys: np.ndarray       # [5, N, 2, 128] after K norm and RoPE
    values: np.ndarray     # [5, N, 2, 128] unnormalized

    def slice(self, lo=None, hi=None):
        sl = slice(lo, hi)
        return PrefixKV(self.positions[sl], self.keys[:, sl], self.values[:, sl])

    def append(self, other):
        if not len(self.positions):
            return other
        if not len(other.positions):
            return self
        if self.positions[-1] >= other.positions[0]:
            raise ValueError("overlapping or out-of-order prefix K/V")
        return PrefixKV(np.concatenate((self.positions, other.positions)),
                        np.concatenate((self.keys, other.keys), axis=1),
                        np.concatenate((self.values, other.values), axis=1))


def attention(q, k, v, qpos, kpos, window_mode="per-query"):
    """Grouped heads, noncausal inside the block; see the window-mode contract."""
    nqrows, nkrows = len(q), len(k)
    # [8, 4*B, 128] @ [8, 128, keys] (do not replicate the prefix four times).
    q = np.ascontiguousarray(q.reshape(nqrows, NKV, NQ // NKV, HD).transpose(1, 0, 2, 3)
                             ).reshape(NKV, -1, HD)
    kh = np.ascontiguousarray(k.transpose(1, 0, 2))
    vh = np.ascontiguousarray(v.transpose(1, 0, 2))
    scores = (q @ kh.transpose(0, 2, 1)).reshape(NKV, nqrows, NQ // NKV, nkrows)
    scores *= ATTN_SCALE
    if window_mode == "trtllm":
        # SGLang expands each block row to a separate single-query decode with
        # the same K/V length, so the SWA origin is the last block position.
        visible = (kpos[None, :] >= qpos[-1] - WINDOW + 1)
    else:
        visible = np.abs(qpos[:, None] - kpos[None, :]) < WINDOW
    scores = np.where(visible[None, :, None, :], scores, -np.inf)
    h = softmax(scores).reshape(NKV, -1, nkrows) @ vh
    return h.reshape(NKV, nqrows, NQ // NKV, HD).transpose(1, 0, 2, 3).reshape(nqrows, NQ * HD)


class DFlash2:
    def __init__(self, draft, target, *, window_mode="per-query"):
        if window_mode not in WINDOW_MODES:
            raise ValueError(f"unknown window mode: {window_mode}")
        self.window_mode = window_mode
        self.src = open_draft(draft) if isinstance(draft, (str, Path)) else draft
        self.target = target
        # Keep the large codebooks in mmap-backed native precision; only read
        # selected rows. Everything else is decoded once and shared across calls.
        self.w = {name: self.src.f32(name) for name in SPEC if name not in CODEBOOKS}
        self.layers = [{s: self.w[f"blk.{i}.{s}"] for s in LAYER_SPEC} for i in range(LAYERS)]

    def prefix_kv(self, taps, positions):
        """Encode [N, 5, 2048] completed block-input taps to per-layer committed K/V."""
        positions = np.asarray(positions)
        taps = np.asarray(taps, dtype=np.float32)
        if positions.ndim != 1 or taps.shape != (len(positions), len(TAPS), W):
            raise ValueError("expected taps [N,5,2048] and positions [N]")
        if len(positions) and (positions.dtype.kind not in "iu" or np.any(positions < 0)
                               or np.any(positions[1:] <= positions[:-1])):
            raise ValueError("prefix positions must be nonnegative, strictly increasing integers")
        positions = positions.astype(np.int64, copy=True)
        n = len(positions)
        k = np.empty((LAYERS, n, NKV, HD), dtype=np.float32)
        v = np.empty_like(k)
        if n:
            ctx = rms(taps.reshape(n, len(TAPS) * W) @ self.w["fc.weight"].T,
                      self.w["enc.output_norm.weight"])
            for il, layer in enumerate(self.layers):
                kn = (ctx @ layer["attn_k.weight"].T).reshape(n, NKV, HD)
                k[il] = rope(rms(kn, layer["attn_k_norm.weight"]), positions)
                v[il] = (ctx @ layer["attn_v.weight"].T).reshape(n, NKV, HD)
        return PrefixKV(positions, k, v)

    def selector(self, anchors, ids, unary, hidden, *, temperature=0.0, uniforms=None):
        """Compute the lattice and walk it. Returns tokens, realized q, scores.

        Arrays are batched; hidden is only the proposal rows. scores [batch, B-1,
        16, 16] repeats the anchor predecessor at slot zero, as upstream does.
        """
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        batch, steps, k = ids.shape
        if temperature > 0:
            uniforms = np.random.default_rng().random((batch, steps)) if uniforms is None else np.asarray(uniforms)
            if uniforms.shape != (batch, steps) or not np.all((uniforms >= 0) & (uniforms < 1)):
                raise ValueError("uniforms must have shape [batch,B-1] and values in [0,1)")
        projected = hidden @ self.w["selector_hidden.weight"].T
        a0 = self.src.f32(CODEBOOKS[0], anchors)
        a = (self.src.f32(CODEBOOKS[0], ids[:, :-1].reshape(-1)).reshape(batch, steps - 1, k, RANK)
             if steps > 1 else None)
        b = self.src.f32(CODEBOOKS[1], ids.reshape(-1)).reshape(batch, steps, k, RANK)
        scores = np.empty((batch, steps, k, k), dtype=np.float32)
        scores[:, 0] = ((a0 * projected[:, 0])[:, None] @ b[:, 0].transpose(0, 2, 1)) + unary[:, 0, None]
        scores[:, 1:] = ((a * projected[:, 1:, None]) @ b[:, 1:].swapaxes(-1, -2)) + unary[:, 1:, None]
        tokens = np.empty((batch, steps), dtype=np.int32)
        q = np.zeros_like(unary)
        requests = np.arange(batch)
        prev = np.zeros(batch, dtype=np.intp)
        for i in range(steps):
            row = scores[requests, i, prev]
            if temperature == 0:
                prev = row.argmax(axis=-1)
                q[requests, i, prev] = 1
            else:
                # Use F64 only for stable probability arithmetic with small T;
                # return q in F32. Distribution, not device-RNG identity.
                shifted = row.astype(np.float64) - row.max(axis=-1, keepdims=True)
                with np.errstate(over="ignore", under="ignore"):
                    probs = softmax(shifted / temperature)
                prev = np.minimum((uniforms[:, i, None] >= probs.cumsum(-1)).sum(-1), k - 1)
                q[:, i] = probs
            tokens[:, i] = ids[requests, i, prev]
        return tokens, q, scores

    def draft_blocks(self, anchors, positions, kv_cache, B, *, temperature=0.0, uniforms=None, trace=None):
        """Batched blocks sharing a union PrefixKV. Returns tokens, IDs, unary, hidden, q.

        Each request uses only committed rows < its anchor, so the union may also
        contain later positions for the other requests. Hidden includes the anchor.
        """
        if not isinstance(B, (int, np.integer)) or not 2 <= B <= 8:
            raise ValueError("B must be an integer in [2,8]")
        anchors = np.asarray([token_id(t) for t in anchors], dtype=np.intp)
        pos = np.asarray(positions)
        if not len(anchors) or pos.shape != anchors.shape or pos.dtype.kind not in "iu" or np.any(pos < 0):
            raise ValueError("expected nonempty matching anchor IDs and nonnegative positions")
        pos = pos.astype(np.int64, copy=False)
        bpos = pos[:, None] + np.arange(B, dtype=np.int64)
        lo = np.searchsorted(kv_cache.positions, pos - WINDOW + 1)
        hi = np.searchsorted(kv_cache.positions, pos)
        x = self.target.embed_block(anchors, B)
        if trace is not None:
            trace["block_embd"] = x
            trace["block_positions"] = bpos
        for il, layer in enumerate(self.layers):
            h = rms(x, layer["attn_norm.weight"])
            c = (linear(h, layer["attn_conv_proj.weight"])).reshape(len(x), B, 2, 2, W // GROUP)
            h = conv(h, layer["attn_conv_base"][0], c[:, :, 0])
            q = rope(rms((linear(h, layer["attn_q.weight"])).reshape(len(x), B, NQ, HD),
                         layer["attn_q_norm.weight"]), bpos)
            kb = rope(rms((linear(h, layer["attn_k.weight"])).reshape(len(x), B, NKV, HD),
                          layer["attn_k_norm.weight"]), bpos)
            vb = (linear(h, layer["attn_v.weight"])).reshape(len(x), B, NKV, HD)
            att = []
            for j, (a, z) in enumerate(zip(lo, hi)):
                k = np.concatenate((kv_cache.keys[il, a:z], kb[j]))
                v = np.concatenate((kv_cache.values[il, a:z], vb[j]))
                kpos = np.concatenate((kv_cache.positions[a:z], bpos[j]))
                att.append(attention(q[j], k, v, bpos[j], kpos, self.window_mode))
            a = linear(np.stack(att), layer["attn_output.weight"])
            x = x + conv(a, layer["attn_conv_base"][1], c[:, :, 1])
            h = rms(x, layer["ffn_norm.weight"])
            c = (linear(h, layer["ffn_conv_proj.weight"])).reshape(len(x), B, 2, 2, W // GROUP)
            h = conv(h, layer["ffn_conv_base"][0], c[:, :, 0])
            m = linear(silu(linear(h, layer["ffn_gate.weight"])) * linear(h, layer["ffn_up.weight"]),
                       layer["ffn_down.weight"])
            x = x + conv(m, layer["ffn_conv_base"][1], c[:, :, 1])
            if trace is not None:
                for name, arr in (("q", q), ("k", kb), ("v", vb), ("attn_proj", a), ("mlp_proj", m), ("residual", x)):
                    trace[f"layer{il}_{name}"] = arr
        hidden = rms(x, self.w["output_norm.weight"])
        pred = np.ascontiguousarray(hidden[:, 1:])
        logits = self.target.logits(pred)
        ids, unary = topk(logits)
        tokens, q, scores = self.selector(anchors, ids, unary, pred, temperature=temperature, uniforms=uniforms)
        if trace is not None:
            trace.update(hidden=hidden, top_ids=ids, unary=unary, scores=scores, tokens=tokens, q=q)
        return tokens, ids, unary, hidden, q

    def draft_block(self, anchor_id, pos, kv_cache, B):
        """One greedy block: (B-1 tokens, [B-1,16] IDs, unary, [B,2048] hidden)."""
        return tuple(a[0] for a in self.draft_blocks([anchor_id], [pos], kv_cache, B)[:4])

    def draft_sampled(self, anchor_id, pos, kv_cache, B, *, temperature, uniforms=None):
        """As draft_block plus realized sparse q [B-1,16] aligned with the IDs."""
        u = None if uniforms is None else np.asarray(uniforms)[None]
        return tuple(a[0] for a in self.draft_blocks([anchor_id], [pos], kv_cache, B,
                                                    temperature=temperature, uniforms=u))


def export_oracle(model, stem, output, anchors, widths):
    """Write the retained dflash2_qwen_bench format with absolute positions."""
    ids = np.fromfile(str(stem) + ".ids.bin", dtype="<i4")
    path = Path(str(stem) + ".taps.f32")
    if path.stat().st_size != len(ids) * 5 * W * 4:
        raise ValueError(f"{stem}: token and tap lengths differ")
    taps = np.memmap(path, mode="r", dtype="<f4", shape=(len(ids), 5, W))
    start = int(Path(str(stem) + ".start").read_text())
    last = len(ids) - max(widths)
    if not 0 <= start <= last:
        raise ValueError(f"{stem}: no valid anchor")
    positions = np.unique(np.linspace(start, last, min(anchors, last - start + 1), dtype=np.int64))
    first = max(0, int(positions[0]) - WINDOW)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        # Historical magic identifies the generic standalone benchmark protocol.
        f.write(struct.pack("<8sII", b"Q38DF2\0\0", len(positions) * len(widths), first))
        for pos in positions:
            lo = max(first, int(pos) - WINDOW + 1)
            feats = taps[lo:pos]
            if not np.isfinite(feats).all():
                raise ValueError(f"{stem}: nonfinite features before anchor {pos}")
            cache = model.prefix_kv(feats, np.arange(lo, pos, dtype=np.int64))
            for width in widths:
                rows = model.draft_block(ids[pos], pos, cache, width)
                f.write(struct.pack("<III", int(pos), width, int(ids[pos])))
                for values, dtype in zip(rows, ("<i4", "<i4", "<f4", "<f4")):
                    f.write(values.astype(dtype, copy=False).tobytes())
            print(f"{stem.name}: oracle anchor {pos}, widths {widths}", flush=True)
    return {"fixture": str(stem), "oracle": str(output), "positions": positions.tolist(),
            "prefix_first": first, "widths": widths, "window": "per-query", "precision": "FP32",
            "bytes": output.stat().st_size}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draft", type=Path)
    p.add_argument("--parity-with", type=Path, help="compare every decoded BF16 coefficient with this Safetensors file")
    p.add_argument("--target", type=Path)
    p.add_argument("--fixture", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path)
    p.add_argument("--anchors", type=int, default=4)
    p.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8])
    a = p.parse_args()
    if a.anchors < 1 or any(not 2 <= b <= 8 for b in a.widths) or len(set(a.widths)) != len(a.widths):
        p.error("need positive anchors and distinct widths in 2..8")
    src = open_draft(a.draft)
    if a.parity_with:
        print(json.dumps(assert_bf16_parity(src, open_draft(a.parity_with))))
    if a.fixture:
        if a.target is None or a.out is None:
            p.error("oracle export needs --target and --out")
        model = DFlash2(src, Target(a.target))
        receipts = [export_oracle(model, stem, a.out / (stem.name + ".oracle"), a.anchors, a.widths)
                    for stem in a.fixture]
        (a.out / "oracle.json").write_text(json.dumps(receipts, indent=2) + "\n")
    elif not a.parity_with:
        print(json.dumps({"draft": str(a.draft), "tensors": len(src.tensors),
                          "parameters": sum(int(np.prod(shape)) for _, shape in SPEC.values()),
                          "width": W, "q_heads": NQ, "kv_heads": NKV, "window": WINDOW}))


if __name__ == "__main__":
    main()

