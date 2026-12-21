#!/usr/bin/env python3
"""Build the native Qwen4 blk.40 MTP runtime with reproducible tensor mapping.

Adapted from webzone/strata-gfx906 57471502fcea7db6c958c67e86915ee92ab50b7d
terminal/tools/qwen4_mtp_rt.py. Unlike the older Qwen3.8 mtp_rt.py, this accepts
native GGUF norms (already offset), HC down/inject rows and Q5_K experts.
Only NumPy and this repository's GGUF reader are required. No runtime selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from gguf_reader import GGUFFile, BLOCK_GEOMETRY
from qwen4_native_pack import MTP_DONOR_PIN, bf16, dequantize, q8_0
from qwen4_weight_refresh import identity, need, sha, write_json

MTP_FIRST, MTP_LAST = 22180463712, 22774349919


class Source:
    def __init__(self, header, payload=None):
        self.gguf = GGUFFile(Path(header))
        self.path = Path(payload or header)
        self.origin = MTP_FIRST if payload else 0
        self.tensors = {t.name: t for t in self.gguf.tensors}
        need(len(self.tensors) == len(self.gguf.tensors), "duplicate tensor names")
        if payload:
            need(self.path.stat().st_size == MTP_LAST - MTP_FIRST + 1, "wrong pinned MTP payload extent")
            selected = sorted((t for t in self.gguf.tensors if t.name.startswith("blk.40.")), key=lambda t: t.offset)
            need(len(selected) == 30, "expected 30 pinned MTP tensors")
            cursor = MTP_FIRST
            for t in selected:
                need(self.gguf.data_start + t.offset == cursor, "MTP payload is not contiguous")
                need(t.expected_bytes() is not None, "unknown MTP tensor byte count")
                cursor += t.expected_bytes()
            need(cursor == MTP_LAST + 1, "pinned MTP extent mismatch")

    def raw(self, tensor, start=0, size=None):
        size = tensor.expected_bytes() - start if size is None else size
        need(size >= 0 and start >= 0 and start + size <= tensor.expected_bytes(), "tensor read outside extent")
        absolute = self.gguf.data_start + tensor.offset + start - self.origin
        need(absolute >= 0 and absolute + size <= self.path.stat().st_size, "tensor payload unavailable")
        with self.path.open("rb") as f:
            f.seek(absolute)
            raw = f.read(size)
        need(len(raw) == size, "short tensor read")
        return raw


def build_mtp_rt(header, output, draft_vocab, payload=None, reference_runtime=None):
    s = Source(header, payload)
    g, out = s.gguf, Path(output)
    need(not out.exists(), "runtime output already exists")
    need(g.metadata.get("general.architecture") == "qwen4exp", "expected Qwen4Exp")
    p = "qwen4exp."
    nmtp = int(g.metadata.get(p + "nextn_predict_layers", 0))
    trunk = int(g.metadata[p + "block_count"]) - nmtp
    need(nmtp == 1 and trunk == 40, "expected one MTP block after 40 trunk layers")
    b = f"blk.{trunk}."
    get = lambda key: int(g.metadata[p + key])
    n, ff, ne = get("embedding_length"), get("expert_feed_forward_length"), get("expert_count")
    shared = int(g.metadata.get(p + "expert_shared_feed_forward_length") or ff)
    hc, lr = get("hyper_connection.count"), get("hyper_connection.low_rank")
    nh, nkv, hd = get("attention.head_count"), get("attention.head_count_kv"), get("attention.key_length")
    hdim = hc * n
    need(all(x > 0 for x in (n, ff, shared, ne, hc, lr, nh, nkv, hd)) and n % 32 == 0,
         "invalid MTP geometry")
    consumed = set()

    def req(suffix, rows=None, cols=None):
        t = s.tensors[b + suffix]
        consumed.add(t.name)
        if rows is not None:
            need(t.shape == ([cols] if rows == 1 and len(t.shape) == 1 else [cols, rows]),
                 f"wrong dimensions: {t.name}")
        return t

    def f32(t, shape):
        a = dequantize(s.raw(t), t.type_name)
        need(a.size == int(np.prod(shape)), "wrong decoded tensor extent: " + t.name)
        return a.reshape(shape)

    entries = []

    def norm(dst, suffix, size):
        entries.append((dst, "f32", 1, size, f32(req(suffix, 1, size), (size,)).astype("<f4").tobytes()))

    def q8(dst, suffix, rows, cols):
        t = req(suffix, rows, cols)
        raw = s.raw(t) if t.type_name == "Q8_0" else q8_0(f32(t, (rows, cols)))
        entries.append((dst, "q8_0", rows, cols, raw))

    def pair(dst, prefix):
        if b + prefix + "_down_inject.weight" in s.tensors:
            a = f32(req(prefix + "_down_inject.weight", lr + hc, hdim), (lr + hc, hdim))
            down, inj = a[:lr], a[lr:]
        else:
            down = f32(req(prefix + "_down.weight", lr, hdim), (lr, hdim))
            inj = f32(req(prefix + "_inject.weight", hc, hdim), (hc, hdim))
        up = f32(req(prefix + "_up.weight", hdim, lr), (hdim, lr))
        for suffix, rows, cols, a in [("input_mix_weight_down.weight", lr, hdim, down),
                                     ("block_inject_weight.weight", hc, hdim, inj),
                                     ("input_mix_weight_up.weight", hdim, lr, up)]:
            entries.append((dst + "." + suffix, "bf16", rows, cols, bf16(a)))

    norm("pre_fc_norm_embedding.weight", "nextn.enorm.weight", n)
    norm("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", hdim)
    eh = req("nextn.eh_proj.weight", n, 2 * n)
    if eh.type_name == "Q8_0":
        raw = np.frombuffer(s.raw(eh), np.uint8).reshape(n, 2 * n // 32 * 34)
        halves = [np.ascontiguousarray(raw[:, :n // 32 * 34]).tobytes(),
                  np.ascontiguousarray(raw[:, n // 32 * 34:]).tobytes()]
    else:
        a = f32(eh, (n, 2 * n))
        halves = [q8_0(a[:, :n]), q8_0(a[:, n:])]
    for name, raw in zip(("fc_embedding.weight", "fc_hidden.weight"), halves):
        entries.append((name, "q8_0", n, n, raw))
    norm("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", hdim)
    pair("attn_hyper_connection", "hc_attn")
    for dst, suffix, rows, cols in [("q", "q", nh * 2 * hd, n), ("k", "k", nkv * hd, n),
                                    ("v", "v", nkv * hd, n), ("o", "output", n, nh * hd)]:
        q8(f"self_attn.{dst}_proj.weight", f"attn_{suffix}.weight", rows, cols)
    norm("self_attn.q_norm.weight", "attn_q_norm.weight", hd)
    norm("self_attn.k_norm.weight", "attn_k_norm.weight", hd)
    norm("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", hdim)
    pair("mlp_hyper_connection", "hc_ffn")
    entries.append(("mlp.gate.weight", "bf16", ne, n, bf16(f32(req("ffn_gate_inp.weight", ne, n), (ne, n)))))
    entries.append(("mlp.shared_expert_gate.weight", "bf16", 1, n,
                    bf16(f32(req("ffn_gate_inp_shexp.weight", 1, n), (1, n)))))
    for dst, suffix, rows, cols in [("gate", "gate", shared, n), ("up", "up", shared, n),
                                    ("down", "down", n, shared)]:
        q8(f"mlp.shared_expert.{dst}_proj.weight", f"ffn_{suffix}_shexp.weight", rows, cols)
    norm("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", hdim)
    for suffix, dst, rows, cols in [("down", "input_mix_weight_down", lr, hdim),
                                    ("up", "input_mix_weight_up", hdim, lr)]:
        entries.append((f"hyper_connection_mixer.{dst}.weight", "bf16", rows, cols,
                        bf16(f32(req(f"nextn.hc_head_{suffix}.weight", rows, cols), (rows, cols)))))
    gt, ut, dt = (req(f"ffn_{k}_exps.weight") for k in ("gate", "up", "down"))
    need(gt.shape == ut.shape == [n, ff, ne] and dt.shape == [ff, n, ne], "wrong expert geometry")
    need(gt.type_id == ut.type_id and gt.type_name in BLOCK_GEOMETRY and dt.type_name in BLOCK_GEOMETRY,
         "unsupported native expert layout")
    gb, gs = BLOCK_GEOMETRY[gt.type_name]
    db, ds = BLOCK_GEOMETRY[dt.type_name]
    need(n % gb == 0 and ff % db == 0, "expert row/block mismatch")
    gsize, dsize = ff * (n // gb) * gs, n * (ff // db) * ds
    blob = 2 * gsize + dsize
    # Native MTP uses dense window attention (src/core/mtp.cpp), so the
    # pinned donor deliberately omits its four sparse-indexer tensors.
    # Validate that exact optional closure instead of silently ignoring any
    # future/unrecognized MTP tensor.
    omitted = {}
    expected_indexer = {"indexer.k_norm.weight": ("F32", [128]),
                       "indexer.k_proj.weight": ("BF16", [n, 128]),
                       "indexer.q_norm.weight": ("F32", [128]),
                       "indexer.q_proj.weight": ("BF16", [n, 512])}
    unmapped = {t.name for t in g.tensors if t.name.startswith(b)} - consumed
    if unmapped:
        need(unmapped == {b + name for name in expected_indexer}, "unmapped MTP tensors")
        for suffix, (kind, shape) in expected_indexer.items():
            t = s.tensors[b + suffix]
            need(t.type_name == kind and t.shape == shape, "unexpected omitted indexer descriptor")
            omitted[t.name] = {"type": kind, "shape": shape, "sha256": hashlib.sha256(s.raw(t)).hexdigest()}
    vocab = Path(draft_vocab).read_bytes()
    need(len(vocab) > 0 and len(vocab) % 4 == 0, "invalid draft vocabulary extent")
    ids = np.frombuffer(vocab, "<u4")
    need(len(np.unique(ids)) == len(ids) and np.all(ids < 248320), "invalid draft token IDs")
    out.mkdir(parents=True)
    try:
        off, lines = 0, []
        with (out / "dense.bin").open("xb") as f:
            for name, kind, rows, cols, raw in entries:
                pad = (-off) % 256
                f.write(b"\0" * pad)
                off += pad
                f.write(raw)
                lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
                off += len(raw)
        (out / "dense.txt").write_text("\n".join(lines) + "\n")
        with (out / "experts.bin").open("xb") as f:
            for i in range(ne):
                f.write(s.raw(gt, i * gsize, gsize))
                f.write(s.raw(ut, i * gsize, gsize))
                f.write(s.raw(dt, i * dsize, dsize))
        (out / "experts.txt").write_text(f"format native\ngu_type {gt.type_id}\nd_type {dt.type_id}\n"
                                          f"n_expert {ne}\nn_embd {n}\nn_ff {ff}\nblob_bytes {blob}\n")
        (out / "draft_vocab.bin").write_bytes(vocab)
        files = {name: identity(out / name) for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "draft_vocab.bin")}
        if reference_runtime:
            reference = Path(reference_runtime)
            need(all(identity(reference / name) == info for name, info in files.items()),
                 "supported converter differs from qualified runtime")
        result = {"kind": "qwen4-native-mtp-runtime", "converter_donor_revision": MTP_DONOR_PIN,
                  "block": trunk, "dense_tensors": len(entries), "files": files,
                  "expert_type_ids": [gt.type_id, dt.type_id], "reference_byte_equal": bool(reference_runtime),
                  "source_header_sha256": sha(header, 0, g.data_start),
                  "source_tensors": [{"name": name, "sha256": hashlib.sha256(s.raw(s.tensors[name])).hexdigest()}
                                     for name in sorted(consumed)],
                  "omitted_indexer_tensors": omitted,
                  "indexer_omission_reason": "native MTP dense window attention does not read indexer state",
                  "gpu_qualified": False, "production_changed": False}
        write_json(out / "manifest.json", result)
    except BaseException:
        # This directory was created here; no preexisting runtime is removed.
        shutil.rmtree(out)
        raise
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True, type=Path, help="full GGUF or bounded donor header")
    p.add_argument("--payload", type=Path, help="pinned contiguous blk.40 HTTP Range payload")
    p.add_argument("--draft-vocab", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--experts", choices=("native",), default="native")
    p.add_argument("--reference-runtime", type=Path, help="require every runtime file to reproduce a qualified artifact")
    a = p.parse_args()
    print(json.dumps(build_mtp_rt(a.gguf, a.out, a.draft_vocab, a.payload, a.reference_runtime), indent=2))


if __name__ == "__main__":
    main()
