#!/usr/bin/env python3
"""Make deterministic synthetic Q2_0/type42 expert blobs for CPU numerical tests.

This is not a model-weight fixture or inference qualification. It exercises the
existing scalar/VNNI oracle and exact serial/pool comparisons without private
weights. The source header supplies the layout dimensions; every expert has
distinct nonzero codes and finite, nonzero half scales. Existing files are never
overwritten. Run expert_parity/pool_test with --selftest --file OUTPUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import struct


def make(output: Path, seed: int = 906, experts: int = 10) -> dict:
    header = Path(__file__).resolve().parents[1] / "include/strata/kernels/cpu/expert.hpp"
    source = header.read_text()
    dims = {}
    for name in ("H", "FF", "NE", "QK", "BB"):
        match = re.search(rf"inline constexpr int {name} = ([0-9]+);", source)
        if match is None:
            raise ValueError(f"expert layout constant {name} needs an explicit fixture update")
        dims[name] = int(match[1])
    h, ff, qk, bb = (dims[n] for n in ("H", "FF", "QK", "BB"))
    if qk != 64 or bb != 18 or h % qk or ff % qk or not 2 <= experts <= dims["NE"]:
        raise ValueError("unsupported Q2_0 fixture layout/expert count")
    codes = 3 * h * ff // 4
    scales = 3 * h * ff // qk
    blob_bytes = codes + scales * 2
    result = {"kind": "synthetic-Q2_0-type42", "not_model_weights": True,
              "seed": seed, "layout": dims, "blob_bytes": blob_bytes,
              "header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(), "experts": []}
    digest = hashlib.sha256()
    with output.open("xb") as out:
        for expert in range(experts):
            rng = random.Random(seed + expert * 0x9E3779B1)
            blob = bytearray(rng.randbytes(codes))
            # Positive half values in [2^-9, 2^-8); avoid zeros, subnormals and NaNs.
            for _ in range(scales):
                blob.extend(struct.pack("<H", 0x1800 + rng.randrange(1024)))
            if len(blob) != blob_bytes:
                raise AssertionError("fixture layout mismatch")
            out.write(blob)
            digest.update(blob)
            result["experts"].append({"index": expert, "sha256": hashlib.sha256(blob).hexdigest()})
    result.update(bytes=blob_bytes * experts, sha256=digest.hexdigest())
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=906)
    p.add_argument("--experts", type=int, default=10)
    args = p.parse_args()
    print(json.dumps(make(args.output, args.seed, args.experts), indent=2))


if __name__ == "__main__":
    main()
