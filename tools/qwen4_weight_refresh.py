#!/usr/bin/env python3
"""Pinned Qwen4 component acquisition, FP32 head merge and immutable graft.

Fetches only named tensor ranges, never a full donor model. Merge accepts the
original BF16 head and Global v3.2 LoRA once. Replacement makes a new GGUF and
proves that every byte outside output.weight is unchanged. NumPy only.
See docs/QWEN4_WEIGHT_REFRESH.md for provenance and qualification boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import urllib.request

import numpy as np

from gguf_reader import GGUFFile
from qwen4_native_pack import GGML_PIN, dequantize, q8_0

BASE_PIN = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
ADAPTER_PIN = "b34eb577a3a488f593a992c8f7a2f82cbf940a67"
MTP_PIN = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{BASE_PIN}"
ADAPTER = f"https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/resolve/{ADAPTER_PIN}"
MTP_URL = (f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{MTP_PIN}/"
           "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
VOCAB, WIDTH, RANK = 248320, 2048, 37
HEAD_BYTES = VOCAB * WIDTH // 32 * 34


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path, first=0, size=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        f.seek(first)
        while size is None or size:
            b = f.read(4 << 20 if size is None else min(4 << 20, size))
            if not b:
                need(size in (None, 0), "short input while hashing")
                break
            h.update(b)
            if size is not None:
                size -= len(b)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def identity(path):
    return {"bytes": Path(path).stat().st_size, "sha256": sha(path)}


def fetch_range(url, first, last, total, output, opener=urllib.request.urlopen):
    output = Path(output)
    need(0 <= first <= last < total, "invalid range")
    need(not output.exists(), f"destination exists: {output}")
    pending = output.with_name(output.name + ".incoming")
    need(not pending.exists(), f"pending destination exists: {pending}")
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}",
                                    "Accept-Encoding": "identity", "User-Agent": "GCNStrata-weight-refresh"})
    h, received = hashlib.sha256(), 0
    try:
        with opener(request, timeout=90) as response:
            expected = f"bytes {first}-{last}/{total}"
            need(response.status == 206 and response.headers.get("Content-Range", "").strip() == expected,
                 "HTTP server did not honor the exact bounded range")
            need(response.headers.get("Content-Encoding", "identity") == "identity", "encoded range response")
            length = response.headers.get("Content-Length")
            need(length is None or int(length) == last - first + 1, "wrong range Content-Length")
            with pending.open("xb") as f:
                while True:
                    b = response.read(min(4 << 20, last - first + 2 - received))
                    if not b:
                        break
                    received += len(b)
                    need(received <= last - first + 1, "range body overflow")
                    h.update(b)
                    f.write(b)
                f.flush()
                os.fsync(f.fileno())
            need(received == last - first + 1, "range body truncated")
            record = {"url": url, "first": first, "last": last, "total": total,
                      "status": response.status, "content_range": expected,
                      "etag": response.headers.get("ETag"), "file": output.name,
                      "bytes": received, "sha256": h.hexdigest()}
        pending.rename(output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    return record


def fetch_small(url, output, limit):
    """Tokenizer/config objects only, with a bound enforced while reading."""
    output = Path(output)
    need(not output.exists(), "destination exists")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept-Encoding": "identity"}), timeout=90) as r:
        need(r.status == 200 and r.headers.get("Content-Encoding", "identity") == "identity", "unexpected response")
        b = r.read(limit + 1)
        need(len(b) <= limit, "small public object exceeds limit")
    with output.open("xb") as f:
        f.write(b)
    return {"url": url, "file": output.name, **identity(output)}


def safetensor_descriptor(header_path, name, shape, absolute_range):
    raw = Path(header_path).read_bytes()
    need(len(raw) >= 8 and struct.unpack("<Q", raw[:8])[0] == len(raw) - 8, "invalid safetensors header extent")
    data = json.loads(raw[8:])
    t = data[name]
    need(t["dtype"] == "BF16" and t["shape"] == list(shape), f"wrong tensor descriptor: {name}")
    offsets = t["data_offsets"]
    need(offsets[1] - offsets[0] == int(np.prod(shape)) * 2, "wrong BF16 tensor byte count")
    got = (len(raw) + offsets[0], len(raw) + offsets[1] - 1)
    need(got == tuple(absolute_range), f"wrong tensor range: {name}")
    return {"name": name, "dtype": "BF16", "shape": list(shape), "range": list(got),
            "header_sha256": hashlib.sha256(raw[8:]).hexdigest()}


def fetch_head(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    progress = root / "fetch-progress.json"
    pin = {"kind": "qwen4-head-v3.2-inputs", "base_revision": BASE_PIN, "adapter_revision": ADAPTER_PIN}
    need(not (root / "inputs.json").exists(), "completed input manifest already exists")
    if progress.exists():
        saved = json.loads(progress.read_text())
        need(all(saved.get(k) == v for k, v in pin.items()), "resume provenance mismatch")
        records = saved["records"]
        need(len({r["file"] for r in records}) == len(records), "duplicate resume entry")
        for r in records:
            need(Path(r["file"]).name == r["file"], "invalid resume filename")
            need(identity(root / r["file"]) == {k: r[k] for k in ("bytes", "sha256")}, "resume file changed")
        need({p.name for p in root.iterdir()} == {r["file"] for r in records} | {progress.name},
             "unrecorded files in resume directory")
    else:
        need(not any(root.iterdir()), "fetch output must be empty or have a validated checkpoint")
        records = []

    def remember(record):
        records.append(record)
        pending = progress.with_name(progress.name + ".incoming")
        with pending.open("x", encoding="utf-8") as f:
            json.dump({**pin, "records": records}, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        pending.replace(progress)
        return record

    def bounded(name, url, lo, hi, total):
        prior = next((r for r in records if r["file"] == name), None)
        if prior:
            need((prior.get("url"), prior.get("first"), prior.get("last"), prior.get("total"), prior.get("status")) ==
                 (url, lo, hi, total, 206), "resume range binding mismatch")
            return prior
        return remember(fetch_range(url, lo, hi, total, root / name))

    def small(name, url, bound):
        prior = next((r for r in records if r["file"] == name), None)
        if prior:
            need(prior["url"] == url and prior["bytes"] <= bound, "resume small-object binding mismatch")
            return prior
        return remember(fetch_small(url, root / name, bound))
    base_url = BASE + "/model-00032-of-00033.safetensors"
    adapter_url = ADAPTER + "/peft/adapter_model.safetensors"
    requests = [
        ("base.header", base_url, 0, 59191, 3983571640),
        ("adapter.header", adapter_url, 0, 221, 18527454),
    ]
    for name, url, lo, hi, total in requests:
        bounded(name, url, lo, hi, total)
    descriptors = [
        safetensor_descriptor(root / "base.header", "lm_head.weight", (VOCAB, WIDTH), (59192, 1017177911)),
        safetensor_descriptor(root / "adapter.header", "base_model.model.lm_head.lora_A.weight", (RANK, WIDTH), (222, 151773)),
        safetensor_descriptor(root / "adapter.header", "base_model.model.lm_head.lora_B.weight", (VOCAB, RANK), (151774, 18527453)),
    ]
    need(descriptors[0]["header_sha256"] == "23206810e0c3d2d5399757f17c7d4996b9caaa4ac295fecb15ac3ede16904002", "base header pin differs")
    need(descriptors[1]["header_sha256"] == "a3376e6040035b4ec56769f14098ce2684140567dffffb3f07abe5fb29d13bec", "adapter header pin differs")
    for name, url, lo, hi, total in [
        ("base.bf16", base_url, 59192, 1017177911, 3983571640),
        ("lora-a.bf16", adapter_url, 222, 151773, 18527454),
        ("lora-b.bf16", adapter_url, 151774, 18527453, 18527454),
    ]:
        record = bounded(name, url, lo, hi, total)
        print(json.dumps({k: record[k] for k in ("file", "bytes", "sha256")}), flush=True)
    for name, url, bound in [("adapter_config.json", ADAPTER + "/peft/adapter_config.json", 65536),
                              ("tokenizer.json", BASE + "/tokenizer-compat/tokenizer.json", 32 << 20)]:
        small(name, url, bound)
    manifest = {**pin, "descriptors": descriptors, "records": records}
    write_json(root / "inputs.json", manifest)
    progress.unlink()
    return manifest


def validate_inputs(root):
    root = Path(root)
    m = json.loads((root / "inputs.json").read_text())
    need((m["kind"], m["base_revision"], m["adapter_revision"]) ==
         ("qwen4-head-v3.2-inputs", BASE_PIN, ADAPTER_PIN), "wrong merge input provenance")
    files = {r["file"] for r in m["records"]}
    need(files == {"base.header", "adapter.header", "base.bf16", "lora-a.bf16", "lora-b.bf16",
                   "adapter_config.json", "tokenizer.json"}, "wrong input file closure")
    for r in m["records"]:
        need(Path(r["file"]).name == r["file"], "invalid manifest name")
        need(identity(root / r["file"]) == {k: r[k] for k in ("bytes", "sha256")}, "input bytes changed: " + r["file"])
    c = json.loads((root / "adapter_config.json").read_text())
    for key, value in {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "r": RANK,
                       "lora_alpha": RANK, "target_modules": ["lm_head"], "bias": "none",
                       "fan_in_fan_out": False, "peft_type": "LORA", "modules_to_save": None}.items():
        need(c.get(key) == value, "unsupported adapter config: " + key)
    need(not c.get("use_dora", False) and not c.get("use_rslora", False), "unsupported adapter scaling")
    return m


def validate_tokenizer(gguf_header, tokenizer):
    g = GGUFFile(Path(gguf_header))
    need(g.metadata.get("general.architecture") == "qwen4exp", "wrong target architecture")
    tokens = g.metadata["tokenizer.ggml.tokens"]
    need(len(tokens) == VOCAB, "wrong target vocabulary size")
    hf = json.loads(Path(tokenizer).read_text())
    rows = {int(i): token for token, i in hf["model"]["vocab"].items()}
    for added in hf.get("added_tokens", []):
        token, index = added["content"], int(added["id"])
        need(index not in rows or rows[index] == token, "conflicting HF token row")
        rows[index] = token
    # Qwen publishes 248077 real IDs and pads the weight vocabulary to
    # 248320. The pinned GGUF conversion names the unused tail explicitly.
    real_rows = 248077
    need(set(rows) == set(range(real_rows)), "HF real vocabulary differs from pinned Qwen4")
    need(all(rows[i] == tokens[i] for i in rows), "target/HF token row mapping differs")
    types = g.metadata["tokenizer.ggml.token_type"]
    need(len(types) == VOCAB and all(tokens[i] == f"[PAD{i}]" and types[i] == 5
                                     for i in range(real_rows, VOCAB)), "unexpected padded token mapping")
    blob = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode()
    return {"rows": len(tokens), "real_rows": real_rows, "unused_padding_rows": VOCAB - real_rows,
            "row_strings_sha256": hashlib.sha256(blob).hexdigest(),
            "tokenizer_ggml_pre": g.metadata.get("tokenizer.ggml.pre"), "all_real_rows_equal": True,
            "padded_rows_match_pinned_conversion": True}


def widen_bf16(path, shape):
    need(Path(path).stat().st_size == int(np.prod(shape)) * 2, "BF16 file shape differs")
    return np.memmap(path, dtype="<u2", mode="r", shape=shape)


def merge_head(root, target_header, output, rows_per_chunk=512):
    root, output = Path(root), Path(output)
    manifest = validate_inputs(root)
    need(1 <= rows_per_chunk <= 8192, "invalid merge chunk size")
    need(not output.exists(), "merge output exists")
    tok = validate_tokenizer(target_header, root / "tokenizer.json")
    base = widen_bf16(root / "base.bf16", (VOCAB, WIDTH))
    a = (widen_bf16(root / "lora-a.bf16", (RANK, WIDTH)).astype("<u4") << 16).view("<f4")
    b = widen_bf16(root / "lora-b.bf16", (VOCAB, RANK))
    need(np.isfinite(a).all(), "nonfinite LoRA A")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".incoming")
    base_q8_hash, merge_f32_hash = hashlib.sha256(), hashlib.sha256()
    stats = {"elements": 0, "squared_error": 0.0, "squared_weights": 0.0,
             "max_abs_quant_error": 0.0, "delta_squared": 0.0, "max_abs_delta": 0.0}
    try:
        with pending.open("xb") as f:
            for lo in range(0, VOCAB, rows_per_chunk):
                hi = min(VOCAB, lo + rows_per_chunk)
                w = (np.asarray(base[lo:hi]).astype("<u4") << 16).view("<f4")
                bb = (np.asarray(b[lo:hi]).astype("<u4") << 16).view("<f4")
                # FP32 GEMM, FP32 addition, scale alpha/r=1; never widen a
                # premerged/quantized head or quantize the adapter separately.
                delta = np.matmul(bb, a, dtype=np.float32)
                merged = np.add(w, delta, dtype=np.float32)
                raw = q8_0(merged)
                f.write(raw)
                base_q8_hash.update(q8_0(w))
                merge_f32_hash.update(merged.astype("<f4", copy=False).tobytes())
                error = dequantize(raw, "Q8_0").reshape(merged.shape) - merged
                stats["elements"] += merged.size
                stats["squared_error"] += float(np.sum(error.astype(np.float64) ** 2))
                stats["squared_weights"] += float(np.sum(merged.astype(np.float64) ** 2))
                stats["delta_squared"] += float(np.sum(delta.astype(np.float64) ** 2))
                stats["max_abs_quant_error"] = max(stats["max_abs_quant_error"], float(np.max(np.abs(error))))
                stats["max_abs_delta"] = max(stats["max_abs_delta"], float(np.max(np.abs(delta))))
            f.flush()
            os.fsync(f.fileno())
        need(pending.stat().st_size == HEAD_BYTES, "merged head extent differs")
        pending.rename(output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    result = {"kind": "qwen4-global-v3.2-q8-head", "base_revision": BASE_PIN,
              "adapter_revision": ADAPTER_PIN, "ggml_quantizer_revision": GGML_PIN,
              "formula": "FP32(W_BF16 + B_BF16 @ A_BF16); alpha/r = 1; Q8_0 once",
              "shape": [WIDTH, VOCAB], "type_id": 8, "head": identity(output),
              "base_requantized_q8_sha256": base_q8_hash.hexdigest(),
              "merged_fp32_sha256": merge_f32_hash.hexdigest(), "tokenizer": tok,
              "numpy_version": np.__version__, "rows_per_chunk": rows_per_chunk,
              "quantization": stats, "input_manifest_sha256": sha(root / "inputs.json"),
              "target_header_sha256": sha(target_header, 0, GGUFFile(Path(target_header)).data_start),
              "gpu_qualified": False, "production_changed": False}
    write_json(output.with_name(output.name + ".json"), result)
    return result


def replace_head(source, head, output):
    source, head, output = map(lambda p: Path(p).resolve(), (source, head, output))
    need(source != output and not output.exists(), "replacement must create a new artifact")
    need(source.is_file() and head.is_file(), "replacement source missing")
    g = GGUFFile(source)
    rows = [t for t in g.tensors if t.name == "output.weight"]
    need(len(rows) == 1, "expected one output.weight")
    t = rows[0]
    need(t.type_id == 8 and t.shape == [WIDTH, VOCAB], "target head shape/quantization differs")
    size, offset = t.expected_bytes(), g.data_start + t.offset
    need(size == HEAD_BYTES and head.stat().st_size == size, "replacement head byte count differs")
    need(source.stat().st_size >= offset + size, "target is incomplete")
    receipt = json.loads(head.with_name(head.name + ".json").read_text())
    need(receipt["kind"] == "qwen4-global-v3.2-q8-head" and receipt["head"] == identity(head), "head provenance mismatch")
    need(receipt["shape"] == t.shape and receipt["type_id"] == t.type_id, "head descriptor mismatch")
    need(sha(source, 0, g.data_start) == receipt["target_header_sha256"],
         "target metadata/tokenizer/tensor directory differs from the verified merge target")
    old_head = sha(source, offset, size)
    # This proves the chosen official BF16 head is the target's unmodified
    # base across every row, independently of names and token strings.
    need(old_head == receipt["base_requantized_q8_sha256"], "target is not the verified original Q8_0 head")
    total = source.stat().st_size
    before = {"prefix_sha256": sha(source, 0, offset),
              "suffix_sha256": sha(source, offset + size, total - offset - size)}
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".incoming")
    need(not pending.exists(), "replacement pending output exists")
    try:
        # Reflink when available; cp falls back to copying. The original is
        # never opened writable, linked into the output, or patched in place.
        subprocess.run(["cp", "--reflink=auto", "--", str(source), str(pending)], check=True)
        with pending.open("r+b") as f, head.open("rb") as h:
            f.seek(offset)
            shutil.copyfileobj(h, f, 4 << 20)
            f.flush()
            os.fsync(f.fileno())
        need(pending.stat().st_size == total, "GGUF extent changed")
        after = {"prefix_sha256": sha(pending, 0, offset),
                 "suffix_sha256": sha(pending, offset + size, total - offset - size)}
        need(before == after and sha(pending, offset, size) == receipt["head"]["sha256"], "replacement byte proof failed")
        pending.rename(output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    result = {"kind": "qwen4-head-only-graft", "tensor": t.name, "offset": offset,
              "bytes": size, "gguf_bytes": total, "old_head_sha256": old_head,
              "new_head_sha256": receipt["head"]["sha256"], "unchanged_bytes": before,
              "tensor_count": len(g.tensors), "non_head_bytes_equal": True,
              "metadata_tokenizer_directory_equal": True, "gpu_qualified": False,
              "production_changed": False}
    write_json(output.with_name(output.name + ".json"), result)
    return result


def fetch_mtp(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    need(not any(root.iterdir()), "fetch output must be empty")
    rows = [fetch_range(MTP_URL, lo, hi, 23664328800, root / name)
            for name, lo, hi in [("header.gguf", 0, 11006559),
                                 ("mtp.payload", 22180463712, 22774349919)]]
    result = {"kind": "qwen4-mtp1207-inputs", "revision": MTP_PIN, "records": rows}
    write_json(root / "inputs.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("fetch-head", "fetch-mtp"):
        sub.add_parser(name).add_argument("--out", type=Path, required=True)
    merge = sub.add_parser("merge-head")
    merge.add_argument("--inputs", type=Path, required=True)
    merge.add_argument("--target-header", type=Path, required=True)
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("--rows-per-chunk", type=int, default=512)
    replace = sub.add_parser("replace-head")
    replace.add_argument("--source", type=Path, required=True)
    replace.add_argument("--head", type=Path, required=True)
    replace.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "fetch-head":
        result = fetch_head(a.out)
    elif a.mode == "fetch-mtp":
        result = fetch_mtp(a.out)
    elif a.mode == "merge-head":
        result = merge_head(a.inputs, a.target_header, a.out, a.rows_per_chunk)
    else:
        result = replace_head(a.source, a.head, a.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
