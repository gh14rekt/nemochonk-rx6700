#!/usr/bin/env python3
"""Convert a supported Qwen DFlash2 Safetensors checkpoint to native GGUF.

No target weights are changed. Norms and conv bases are widened to exact F32;
matrix and selector precision are explicit. Only NumPy is required. The name
mapping follows the native Qwen drafter and the pinned webzone/strata-gfx906
57471502 DFlash2 donor; the file format is the engine's existing GGUF v3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from gguf_writer import GGUFWriter
from gguf_reader import GGUFFile

TYPES = {"F32": 0, "BF16": 30, "Q4_0": 2, "Q8_0": 8}
BLOCKS = {"F32": (1, 4), "BF16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34)}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def quantize(a, kind):
    """GGML row block encodings; input is exact widened BF16/F16/F32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    if kind == "F32":
        return a.astype("<f4", copy=False).tobytes()
    if kind == "BF16":
        # Source BF16 is widened exactly; reject lossy conversion of other data.
        u = a.view(np.uint32)
        if np.any(u & 0xFFFF):
            raise ValueError("BF16 output requires exact BF16 source values")
        return (u >> 16).astype("<u2").tobytes()
    if a.shape[-1] % 32:
        raise ValueError("quantized rows require a multiple of 32 columns")
    b = a.reshape(-1, 32)
    if kind == "Q8_0":
        d = np.max(np.abs(b), axis=-1) / np.float32(127)
        inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
        q = np.rint(b * inv[:, None]).astype(np.int8)
        out = np.empty((len(b), 34), dtype=np.uint8)
        out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q.view(np.uint8)
    elif kind == "Q4_0":
        largest = np.take_along_axis(b, np.argmax(np.abs(b), axis=-1)[:, None], axis=-1)[:, 0]
        d = largest / np.float32(-8)
        inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
        q = np.minimum(15, (b * inv[:, None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
        out = np.empty((len(b), 18), dtype=np.uint8)
        out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    else:
        raise ValueError(f"unsupported precision {kind}")
    return out.tobytes()


def inventory(cfg):
    dc = cfg["dflash_config"]
    width = cfg["hidden_size"]
    q, kv, inter = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"]
    taps = dc["target_layer_ids"]
    geometry = (width, q, kv, inter, taps)
    if geometry not in [(2048, 16, 2, 6144, [19, 23, 27, 31, 35]),
                        (2560, 32, 8, 7680, [5, 15, 25, 35, 45])]:
        raise ValueError(f"unsupported geometry {geometry}")
    expected = {"num_hidden_layers": 5, "head_dim": 128, "sliding_window": 2048,
                "vocab_size": 248320, "rms_norm_eps": 1e-6}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("unsupported layer, attention, vocab or normalization geometry")
    for k, v in {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                 "selector_rank": 256, "selector_top_k": 16, "mask_token_id": 248077}.items():
        if dc.get(k) != v:
            raise ValueError(f"unsupported {k}")
    theta = cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta"))
    if theta != (10000000 if width == 2048 else 10000):
        raise ValueError("unsupported RoPE theta")
    if cfg.get("use_gemma_norm", False) or dc.get("output_multiplier", 1) != 1:
        raise ValueError("unsupported norm or output multiplier")
    if dc.get("final_logit_softcapping") not in (None, 0) or dc.get("attention_sink_bias", False):
        raise ValueError("unsupported softcap or attention sink")
    out = [
        ("fc.weight", "fc.weight", (width, 5 * width), "matrix"),
        ("hidden_norm.weight", "enc.output_norm.weight", (width,), "F32"),
        ("norm.weight", "output_norm.weight", (width,), "F32"),
        ("candidate_selector.hidden_projection.weight", "selector_hidden.weight", (256, width), "matrix"),
        ("candidate_selector.predecessor_codebook", "selector_predecessor.weight", (248320, 256), "selector"),
        ("candidate_selector.successor_codebook", "selector_successor.weight", (248320, 256), "selector"),
    ]
    mats = [("self_attn.q_proj", "attn_q", q * 128, width),
            ("self_attn.k_proj", "attn_k", kv * 128, width),
            ("self_attn.v_proj", "attn_v", kv * 128, width),
            ("self_attn.o_proj", "attn_output", width, q * 128),
            ("mlp.gate_proj", "ffn_gate", inter, width),
            ("mlp.up_proj", "ffn_up", inter, width),
            ("mlp.down_proj", "ffn_down", width, inter),
            ("attention_conv.kernel_projection", "attn_conv_proj", width // 4, width),
            ("mlp_conv.kernel_projection", "ffn_conv_proj", width // 4, width)]
    for i in range(5):
        for name, dst, rows, cols in mats:
            out.append((f"layers.{i}.{name}.weight", f"blk.{i}.{dst}.weight", (rows, cols), "matrix"))
        for name, dst, size in [("input_layernorm", "attn_norm", width),
                                ("post_attention_layernorm", "ffn_norm", width),
                                ("self_attn.q_norm", "attn_q_norm", 128),
                                ("self_attn.k_norm", "attn_k_norm", 128)]:
            out.append((f"layers.{i}.{name}.weight", f"blk.{i}.{dst}.weight", (size,), "F32"))
        for name, dst in [("attention_conv", "attn_conv_base"), ("mlp_conv", "ffn_conv_base")]:
            out.append((f"layers.{i}.{name}.base_kernel", f"blk.{i}.{dst}", (2, 2, width), "F32"))
    return out


def pack(source, config, output, matrix="Q4_0", selector="BF16"):
    source, config, output = map(Path, (source, config, output))
    cfg = json.loads(config.read_text())
    items = inventory(cfg)
    with source.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("short Safetensors header")
        size = struct.unpack("<Q", raw)[0]
        if size > 64 << 20:
            raise ValueError("oversized Safetensors header")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    if set(header) != {x[0] for x in items}:
        raise ValueError("unexpected Safetensors inventory")
    base = 8 + size
    meta = GGUFWriter()
    def add(k, v, t=None): meta.add(k, v, t)
    add("general.architecture", "dflash")
    add("general.name", f"Qwen DFlash2 {cfg['hidden_size']} {matrix} selector-{selector}")
    add("general.source.safetensors_sha256", sha256(source))
    add("general.source.config_sha256", sha256(config))
    dc = cfg["dflash_config"]
    values = {"block_count": 5, "embedding_length": cfg["hidden_size"],
              "feed_forward_length": cfg["intermediate_size"], "attention.head_count": cfg["num_attention_heads"],
              "attention.head_count_kv": cfg["num_key_value_heads"], "attention.key_length": 128,
              "attention.value_length": 128, "attention.causal": False,
              "attention.layer_norm_rms_epsilon": 1e-6,
              "rope.freq_base": cfg["rope_parameters"]["rope_theta"], "block_size": 8,
              "attention.sliding_window": 2048, "conv_kernel_size": 2, "conv_group_size": 16,
              "selector_rank": 256, "selector_top_k": 16,
              "target_layers": [i + 1 for i in dc["target_layer_ids"]],
              "attention.sliding_window_pattern": [1] * 5, "rope.dimension_sections": [64, 0, 0, 0]}
    for k, v in values.items():
        add("dflash." + k, v, "f32" if k.endswith("epsilon") else None)
    add("dflash.tap_style", "block-input" if cfg["hidden_size"] == 2048 else "output")
    add("tokenizer.ggml.mask_token_id", 248077)
    # Stage tensors on disk, then stream the final file. Peak RAM is bounded by
    # 4096 rows, independent of the two 248320-row selector codebooks.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="df2-pack-", dir=output.parent) as temp:
        tensors = []
        for idx, (name, dst, shape, role) in enumerate(items):
            h = header[name]
            if tuple(h["shape"]) != shape or h["dtype"] != "BF16":
                raise ValueError(f"{name}: expected BF16 {shape}, got {h}")
            lo, hi = h["data_offsets"]
            if hi - lo != int(np.prod(shape)) * 2 or not 0 <= lo < hi <= source.stat().st_size - base:
                raise ValueError(f"{name}: invalid payload extent")
            data = np.memmap(source, dtype="<u2", mode="r", offset=base + lo, shape=shape)
            kind = matrix if role == "matrix" else selector if role == "selector" else role
            path = Path(temp) / str(idx)
            rows = data.reshape(-1, shape[-1])
            with path.open("wb") as f:
                for start in range(0, len(rows), 4096):
                    a = (rows[start:start + 4096].astype(np.uint32) << 16).view(np.float32)
                    f.write(quantize(a, kind))
            elems, nbytes = BLOCKS[kind]
            expected_size = int(np.prod(shape)) // elems * nbytes
            if path.stat().st_size != expected_size:
                raise ValueError(f"{name}: encoded size mismatch")
            tensors.append((dst, list(reversed(shape)), kind, path, expected_size))
        raw = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta.metadata)))
        for key, (kind, v) in meta.metadata.items(): raw += meta._kv_bytes(key, kind, v)
        offset = 0
        for name, shape, kind, path, size in tensors:
            b = name.encode()
            raw += struct.pack("<Q", len(b)) + b + struct.pack("<I", len(shape))
            raw += struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", TYPES[kind], offset)
            offset += (size + 31) // 32 * 32
        raw += b"\0" * (-len(raw) % 32)
        tmp = Path(temp) / "complete.gguf"
        with tmp.open("wb") as f:
            f.write(raw)
            for _, _, _, path, size in tensors:
                with path.open("rb") as inp:
                    for block in iter(lambda: inp.read(1 << 20), b""): f.write(block)
                f.write(b"\0" * (-size % 32))
        # The engine's companion reader must admit the complete directory.
        result = GGUFFile(tmp)
        if len(result.tensors) != 81:
            raise ValueError("GGUF readback inventory mismatch")
        del result
        tmp.replace(output)
    receipt = {"source_sha256": sha256(source), "config_sha256": sha256(config),
               "output_sha256": sha256(output), "bytes": output.stat().st_size,
               "matrix": matrix, "selector": selector, "tensors": len(items),
               "tap_layers": [i + 1 for i in dc["target_layer_ids"]],
               "tap_style": "block-input" if cfg["hidden_size"] == 2048 else "output"}
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--matrix", choices=("Q4_0", "Q8_0", "BF16"), default="Q4_0")
    p.add_argument("--selector", choices=("BF16", "Q4_0", "Q8_0"), default="BF16")
    a = p.parse_args()
    print(json.dumps(pack(a.source, a.config, a.output, a.matrix, a.selector), indent=2))


if __name__ == "__main__":
    main()
