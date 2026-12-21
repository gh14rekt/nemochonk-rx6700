#!/usr/bin/env python3
"""CPU-only, exact 80-matrix HC-down normal-half admission from a native pack.

prepare reads index/retained evidence only. scan reads the selected raw BF16
spans twice, never opens GPU devices, never writes model data and never creates
a half-weight cache. Receipts are private; a CPU pass is not a device/PP result.
"""
from __future__ import annotations

import argparse
import array
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

N, K, SLAB_ROWS = 256, 8192, 64
MATRIX_BYTES = N * K * 2
TARGETS = tuple(f"blk.{layer}.hc_{half}_down.weight"
                for layer in range(40) for half in ("attn", "ffn"))
ANCHOR_NAMES = {f"blk.{layer}.hc_{half}_down.weight"
                for layer in (0, 3, 20, 39) for half in ("attn", "ffn")}
SOURCE_BASE = "5c23dd4cd0268a639a48a4f81e25bed8bd0d91da"
GUARD = Path(__file__).with_name("bf16_hpa_meta.hpp")
HEX64 = re.compile(r"[0-9a-f]{64}")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size,
            s.st_mtime_ns, s.st_ctime_ns)


def read_regular(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit,
             "bounded regular input required: " + Path(path).name)
        data = pread_exact(fd, 0, before.st_size)
        need(signature(before) == signature(os.fstat(fd)), "input changed during read")
        return data
    finally:
        os.close(fd)


def pread_exact(fd, offset, size):
    parts, total = [], 0
    while total < size:
        part = os.pread(fd, min(size-total, 4 << 20), offset+total)
        need(bool(part), "short source span")
        total += len(part)
        parts.append(part)
    return b"".join(parts)


def pairs_unique(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, "duplicate JSON key")
        out[k] = v
    return out


def json_read(data):
    def invalid(value):
        raise ValueError("nonfinite JSON literal: " + value)
    return json.loads(data, object_pairs_hook=pairs_unique, parse_constant=invalid)


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def parse_index(data):
    """Match all 19 native fields; only the current raw-BF16 HC form is admitted."""
    need(len(data) <= 1 << 20, "index exceeds bound")
    lines = data.decode("utf-8-sig").splitlines()
    header, seen, selected = None, set(), {}
    target_re = re.compile(r"blk\.([0-9]+)\.hc_(attn|ffn)_down\.weight")
    for line in lines:
        if line.startswith("#"):
            match = re.fullmatch(r"# align ([0-9]+) pool ([0-9]+) tensors ([0-9]+)", line)
            if match:
                need(header is None, "duplicate native index header")
                header = tuple(map(int, match.groups()))
            continue
        need(bool(line), "blank native index row")
        fields = line.split()
        need(len(fields) == 19 and len(fields[0]) <= 255, "native row must have 19 fields")
        name = fields[0]
        need(name not in seen, "duplicate native tensor: " + name)
        seen.add(name)
        need(all(re.fullmatch(r"-?[0-9]+", x) for x in fields[1:]), "noninteger native field")
        values = list(map(int, fields[1:]))
        if not target_re.fullmatch(name):
            continue
        need(name in TARGETS, "unexpected HC-down tensor outside trunk40: " + name)
        fid, kind, off, nbytes, dst, dstbytes, k, n = values[:8]
        need((fid, kind, nbytes, dstbytes, k, n) == (0, 4, MATRIX_BYTES, MATRIX_BYTES, K, N),
             "requires dense.bin raw kind4 BF16 256x8192: " + name)
        need(values[8:] == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], "unexpected HC quant/layout metadata")
        need(off >= 0 and dst >= 0, "negative HC source/destination offset")
        selected[name] = dict(name=name, source_file="dense.bin", source_kind=4,
                              source_offset=off, source_bytes=nbytes,
                              destination_offset=dst, n=N, k=K)
    need(header is not None, "missing native index header")
    align, pool, count = header
    need(align == 64 and pool > 0 and count == len(seen), "native header/row count mismatch")
    need(set(selected) == set(TARGETS), "exactly 40 layers times attn/ffn HC down required")
    ordered = [selected[name] for name in TARGETS]
    previous_end = 0
    for r in sorted(ordered, key=lambda x: x["source_offset"]):
        need(r["source_offset"] % align == 0 and r["destination_offset"] % align == 0,
             "unaligned HC extent")
        need(r["source_offset"] >= previous_end, "overlapping HC source extents")
        previous_end = r["source_offset"] + MATRIX_BYTES
        need(r["destination_offset"] + MATRIX_BYTES <= pool, "HC destination outside native pool")
    return dict(sha256=digest(data), bytes=len(data), align=align, pool_bytes=pool,
                tensor_rows=count), ordered


def anchors_from(data):
    document = json_read(data)
    rows = document["weight_coverage"]
    anchors = {x["weight_name"]: x["weight_sha256"] for x in rows}
    need(len(rows) == 8 and set(anchors) == ANCHOR_NAMES, "retained eight-W anchor inventory changed")
    need(all(isinstance(v, str) and HEX64.fullmatch(v) for v in anchors.values()), "bad retained SHA")
    return anchors


def plan_from(index_data, anchor_data):
    idx, targets = parse_index(index_data)
    return dict(schema=1, kind="hc_down_normal_half_inventory_plan", source_base=SOURCE_BASE,
                scanner_sha256=digest(Path(__file__).read_bytes()),
                guard_sha256=digest(GUARD.read_bytes()), index=idx, targets=targets,
                anchor_receipt_sha256=digest(anchor_data), anchors=anchors_from(anchor_data),
                matrix_count=80, slab_count=320, source_bytes=80*MATRIX_BYTES,
                admission="every nonzero W is normal BF16 with exponent [-14,15]; every 64-row slab has a normal value; zeros preserve sign",
                gpu_execution=False, performance_claim=False)


def prepare(index, index_sha, anchors, anchors_sha, out):
    need(HEX64.fullmatch(index_sha or "") and HEX64.fullmatch(anchors_sha or ""), "explicit SHA256 pins required")
    data, history = read_regular(index, 1 << 20), read_regular(anchors, 2 << 20)
    need(digest(data) == index_sha, "selected pack index SHA mismatch")
    need(digest(history) == anchors_sha, "retained coverage receipt SHA mismatch")
    plan = plan_from(data, history)
    write_json(out, plan)
    return plan


def normal_half_word(word):
    """Exact only for normal-half operands and signed zero, matching probe guard."""
    need(type(word) is int and 0 <= word <= 65535, "BF16 word outside range")
    if (word & 0x7fff) == 0:
        return word
    exponent = (word >> 7) & 255
    if not 113 <= exponent <= 142:
        return None
    return (word & 0x8000) | ((exponent-112) << 10) | ((word & 127) << 3)


def classify_counts(counts):
    normal = zero_pos = zero_neg = subnormal = nonfinite = rejected = 0
    emin, emax = 128, -127
    for word, count in counts.items():
        need(type(word) is int and 0 <= word <= 65535 and type(count) is int and count > 0,
             "invalid word histogram")
        e, fraction = (word >> 7) & 255, word & 127
        if e == 0:
            if fraction:
                subnormal += count
            elif word & 0x8000:
                zero_neg += count
            else:
                zero_pos += count
        elif e == 255:
            nonfinite += count
        else:
            normal += count
            emin, emax = min(emin, e-127), max(emax, e-127)
        if normal_half_word(word) is None:
            rejected += count
    return dict(words=sum(counts.values()), normal=normal, zero_positive=zero_pos,
                zero_negative=zero_neg, subnormal=subnormal, nonfinite=nonfinite,
                emin=emin if normal else None, emax=emax if normal else None,
                outside_normal_half_policy=rejected, exact_normal_half_words=sum(counts.values())-rejected,
                weights_only_admitted=bool(normal and rejected == 0))


def scan_payload(data):
    need(len(data) == MATRIX_BYTES, "HC-down payload size mismatch")
    result = []
    span = SLAB_ROWS*K*2
    for slab in range(N//SLAB_ROWS):
        words = array.array("H")
        words.frombytes(data[slab*span:(slab+1)*span])
        if sys.byteorder != "little":
            words.byteswap()
        row = classify_counts(Counter(words))
        need(row["words"] == SLAB_ROWS*K, "incomplete slab histogram")
        result.append(dict(slab=slab, row_begin=slab*SLAB_ROWS, rows=SLAB_ROWS, **row))
    return result


def load_plan(path, expected_sha):
    need(HEX64.fullmatch(expected_sha or ""), "explicit plan SHA256 required")
    data = read_regular(path, 256 << 10)
    need(digest(data) == expected_sha, "inventory plan SHA mismatch")
    plan = json_read(data)
    need(plan.get("schema") == 1 and plan.get("kind") == "hc_down_normal_half_inventory_plan", "wrong inventory plan")
    need(plan.get("source_base") == SOURCE_BASE and plan.get("gpu_execution") is False and
         plan.get("performance_claim") is False, "wrong inventory scope")
    need(plan.get("scanner_sha256") == digest(Path(__file__).read_bytes()) and
         plan.get("guard_sha256") == digest(GUARD.read_bytes()), "scanner/guard changed after prepare")
    need(plan.get("matrix_count") == 80 and plan.get("slab_count") == 320 and
         plan.get("source_bytes") == 80*MATRIX_BYTES, "incomplete planned inventory")
    need(set(plan.get("anchors", {})) == ANCHOR_NAMES and
         all(isinstance(v, str) and HEX64.fullmatch(v) for v in plan["anchors"].values()), "wrong retained anchors")
    return plan


def scan_pack(pack, plan_path, plan_sha, out):
    plan = load_plan(plan_path, plan_sha)
    out = Path(out)
    resolved_pack, resolved_out = Path(pack).resolve(), out.resolve()
    need(resolved_pack != resolved_out and resolved_pack not in resolved_out.parents,
         "output must be outside the read-only model pack")
    out.mkdir(mode=0o700)
    index_fd = dense_fd = directory_fd = None
    try:
        write_json(out/"identity.private.json", dict(schema=1, plan_sha256=plan_sha,
                   source_base=SOURCE_BASE, scanner_sha256=plan["scanner_sha256"],
                   guard_sha256=plan["guard_sha256"], model_scope="selected raw HC-down spans only",
                   pack=str(Path(pack).absolute()), gpu_execution=False, status="RUNNING"))
        directory_fd = os.open(pack, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        index_fd = os.open("index.txt", flags, dir_fd=directory_fd)
        dense_fd = os.open("dense.bin", flags, dir_fd=directory_fd)
        ib, db = os.fstat(index_fd), os.fstat(dense_fd)
        need(stat.S_ISREG(ib.st_mode) and stat.S_ISREG(db.st_mode), "native inputs must be regular files")
        need(0 < ib.st_size <= 1 << 20, "invalid native index size")
        index_data = pread_exact(index_fd, 0, ib.st_size)
        idx, targets = parse_index(index_data)
        need(idx == plan["index"] and targets == plan["targets"], "native index differs from frozen plan")
        need(max(r["source_offset"]+MATRIX_BYTES for r in targets) <= db.st_size,
             "HC source extent exceeds dense.bin")
        records = []
        with (out/"weights.private.jsonl").open("x", encoding="utf-8") as journal:
            for target in targets:
                data = pread_exact(dense_fd, target["source_offset"], MATRIX_BYTES)
                sha = digest(data)
                expected = plan["anchors"].get(target["name"])
                need(expected is None or sha == expected, "retained W anchor changed: " + target["name"])
                slabs = scan_payload(data)
                row = dict(**target, sha256=sha, slabs=slabs, retained_anchor_matched=expected is not None,
                           admitted_slabs=sum(x["weights_only_admitted"] for x in slabs))
                records.append(row)
                journal.write(json.dumps(row, sort_keys=True)+"\n")
                journal.flush()
        # A second complete range pass detects payload change, including input
        # replacement that preserves the index and plausible exponent bounds.
        for row in records:
            need(digest(pread_exact(dense_fd, row["source_offset"], MATRIX_BYTES)) == row["sha256"],
                 "HC payload changed after scan: " + row["name"])
        need(signature(ib) == signature(os.fstat(index_fd)) and
             signature(db) == signature(os.fstat(dense_fd)), "native input changed during inventory")
        need(digest(pread_exact(index_fd, 0, ib.st_size)) == idx["sha256"], "native index changed after scan")
        # Bind path identity too: an unchanged open descriptor alone would miss
        # a replacement of the selected path while the old inode remains open.
        for name, fd in (("index.txt", index_fd), ("dense.bin", dense_fd)):
            now = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            need(signature(now) == signature(os.fstat(fd)), "native path replaced during scan")
        need(signature(os.stat(pack, follow_symlinks=False)) == signature(os.fstat(directory_fd)),
             "native pack directory replaced during scan")
        admitted = sum(r["admitted_slabs"] for r in records)
        passed = admitted == 320
        receipt = dict(schema=1, status="PASS_CPU_ADMISSION" if passed else "FAIL_ADMISSION",
                       plan_sha256=plan_sha, index=idx, matrices=len(records), slabs=320,
                       admitted_slabs=admitted, all_matrix_payloads_checked_twice=True,
                       selected_read_bytes=2*80*MATRIX_BYTES, retained_anchors_matched=8,
                       weights=records, gpu_execution=False, device_parity=False,
                       performance_claim=False, runtime_changed=False)
        write_json(out/"receipt.private.json", receipt)
        return receipt
    except Exception as error:
        write_json(out/"failure.private.json", dict(status="FAIL", reason=str(error),
                   plan_sha256=plan_sha, gpu_execution=False, runtime_changed=False))
        raise
    finally:
        for fd in (index_fd, dense_fd, directory_fd):
            if fd is not None:
                os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    for name in ("index", "anchors", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("index-sha256", "anchors-sha256"):
        p.add_argument("--"+name, required=True)
    p = sub.add_parser("scan")
    for name in ("pack", "plan", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            result = prepare(args.index, args.index_sha256, args.anchors, args.anchors_sha256, args.out)
            print(json.dumps(dict(status="PREPARED_NOT_SCANNED", matrices=result["matrix_count"],
                                  plan_sha256=digest(args.out.read_bytes()), gpu_execution=False)))
            return 0
        result = scan_pack(args.pack, args.plan, args.plan_sha256, args.out)
        print(json.dumps({k: result[k] for k in ("status", "matrices", "slabs", "admitted_slabs", "gpu_execution")}))
        return 0 if result["status"] == "PASS_CPU_ADMISSION" else 2
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps(dict(status="FAIL", reason=str(error), gpu_execution=False)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
