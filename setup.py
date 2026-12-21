#!/usr/bin/env python3
"""Prepare and validate explicit gfx906 configurations for Qwen4Exp and Inkling-2-Mini.

Build the HIP engines with CMake first. This tool neither starts an engine nor
changes a deployment, downloads weights, chooses placement or retunes a profile.
Use migrate to retain an existing profile's exact arguments and environment.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
from serve.model_scope import canonical_target_arch, config_path, read_header
from serve.runtime_config import validate_config
from tools.gguf_reader import split_headers

FAMILIES = ("qwen4exp", "inkling2")
SCHEMA_VERSION = 1


def read_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return cfg


def validate(cfg: dict) -> dict:
    """The server's admission plus local launch files; no ELF or model execution."""
    identity = validate_config(cfg, check_model=True)
    for artifact in [identity["target"], *identity["sidecars"]]:
        if "architecture" in artifact and artifact.get("format") != "runtime-pack":
            split_headers(Path(artifact["path"]))
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe:
        raise ValueError("exe must name an existing gfx906 engine")
    path = config_path(cfg, exe)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"engine is missing or not executable: {path}")
    tokenizer = cfg.get("tokenizer")
    if not isinstance(tokenizer, str) or not tokenizer:
        raise ValueError("tokenizer must name an extracted tokenizer directory")
    tok = config_path(cfg, tokenizer)
    missing = [n for n in ("vocab.json", "merges.txt", "tokenizer.json") if not (tok / n).is_file()]
    if missing:
        raise ValueError(f"tokenizer {tok}: missing {', '.join(missing)}; use setup.py tokenizer")
    meta = read_config(tok / "tokenizer.json")
    expected_pre = "qwen35" if identity["backend"] == "qwen4exp" else "inkling2"
    if meta.get("pre") != expected_pre:
        raise ValueError(f"tokenizer pre={meta.get('pre')!r} does not match {identity['backend']} (expected {expected_pre!r})")
    if cfg.get("vision"):
        vexe = config_path(cfg, cfg["vision"]["exe"])
        if not vexe.is_file() or not os.access(vexe, os.X_OK):
            raise ValueError(f"vision encoder is missing or not executable: {vexe}")
    return identity


def write_config(path: Path, cfg: dict, *, replace: bool = False) -> dict:
    """Validate before publishing a complete file, preserving the previous file on failure."""
    identity = validate(cfg)
    path = path.resolve()
    if path.exists() and not replace:
        raise ValueError(f"{path} already exists; choose a new output or explicitly use --replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".strata-config-", suffix=".tmp", delete=False) as out:
            tmp = Path(out.name)
            json.dump(cfg, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            # link is atomic and refuses an output another process created after validation.
            os.link(tmp, path)
            tmp.unlink()
        tmp = None
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return identity


def environment(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values:
        key, sep, val = value.partition("=")
        if not sep or not key or key in out:
            raise ValueError("each --env needs one unique KEY=VALUE")
        out[key] = val
    return out


def prepare(a) -> dict:
    if a.mtp:
        raise ValueError("--mtp is retired; Qwen4 uses DFlash2")
    extra = list(a.engine_arg)
    if a.engine_args_file:
        loaded = json.loads(a.engine_args_file.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, list) or not all(isinstance(x, str) for x in loaded):
            raise ValueError("--engine-args-file must contain a JSON list of strings")
        extra += loaded
    managed = {"--native", "--model", "--pack", "--max-context", "--mtp", "--draft-model", "--ple-gguf", "--vision"}
    if any(v.partition("=")[0] in managed for v in extra):
        raise ValueError("target, pack, context and sidecar selectors belong in their named setup options")
    if a.context <= 0:
        raise ValueError("--context must be positive")
    if not 1 <= a.port <= 65535:
        raise ValueError("--port must be in 1..65535")
    if a.gpu and (any(i < 0 for i in a.gpu) or len(set(a.gpu)) != len(a.gpu)):
        raise ValueError("--gpu needs distinct non-negative HIP indices")
    if a.vision_tokens <= 0 or a.vision_threads <= 0:
        raise ValueError("vision token and thread counts must be positive")
    if a.family == "qwen4exp" and not a.pack:
        raise ValueError("Qwen4Exp preparation requires --pack (tools/iq_pack.py or tools/strata_pack.py output)")
    args = ["--native" if a.family == "qwen4exp" else "--model", str(a.model.absolute()), "--max-context", str(a.context)]
    for flag, value in (("--pack", a.pack), ("--draft-model", a.draft_model), ("--ple-gguf", a.ple_gguf)):
        if value:
            args += [flag, str(value.absolute())]
    cfg = {"schema": SCHEMA_VERSION, "backend": "hip", "family": a.family,
           "cwd": str(a.cwd.resolve()), "exe": str(a.exe.resolve()),
           "tokenizer": str(a.tokenizer.resolve()), "args": args + extra, "env": environment(a.env),
           "host": a.host, "port": a.port}
    if a.name:
        cfg["model_name"] = a.name
    if a.gpu:
        cfg["gpu"] = a.gpu[0] if len(a.gpu) == 1 else a.gpu
    if a.vision_exe or a.mmproj:
        if not (a.vision_exe and a.mmproj):
            raise ValueError("vision needs both --vision-exe and --mmproj")
        cfg["vision"] = {"exe": str(a.vision_exe.resolve()), "model": str(a.model.absolute()),
                         "mmproj": str(a.mmproj.absolute()), "gpu": False, "elastic": a.family == "inkling2",
                         "threads": a.vision_threads, "max_tokens": a.vision_tokens}
        cfg["args"].append("--vision")
    identity = validate(cfg)
    cfg["arch"] = identity["architecture"]
    return cfg


def migrate(path: Path) -> dict:
    """Attach metadata identity to a copy; exact launch args/env and session knobs survive."""
    cfg = copy.deepcopy(read_config(path))
    identity = validate(cfg)
    cfg.update(schema=SCHEMA_VERSION, backend="hip", arch=identity["architecture"], family=identity["backend"])
    if identity["target"].get("manifest_sha256"):
        cfg["pack_identity"] = {"architecture": identity["architecture"],
                                "manifest_sha256": identity["target"]["manifest_sha256"]}
    return cfg


def tokenizer(gguf: Path, output: Path) -> dict:
    family = canonical_target_arch(read_header(gguf.resolve()).metadata.get("general.architecture"))
    output = output.resolve()
    if output.exists():
        raise ValueError(f"{output} already exists; extract to a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    from tools.strata_tokenizer import extract
    with tempfile.TemporaryDirectory(prefix=".strata-tokenizer-", dir=output.parent) as tmp:
        result = extract(gguf, tmp)
        expected = "qwen35" if family == "qwen4exp" else "inkling2"
        if result["pre"] != expected:
            raise ValueError(f"target family {family} needs tokenizer pre={expected}")
        os.rename(Path(tmp) / "tokenizer", output)
    return result


def summary(cfg: dict, identity: dict, output: Path | None = None) -> dict:
    # Configs may contain API keys. Report identity and key names only, never their values.
    return {"config": str(output.resolve()) if output else None, "backend": "hip", "qualification_gpu": "gfx906",
            "architecture": identity["architecture"], "family": identity["backend"],
            "target": identity["target"], "sidecars": identity["sidecars"],
            "argument_count": len(cfg["args"]), "environment_keys": sorted((cfg.get("env") or {}).keys()),
            "validation": "scope and local files; GPU parity/performance require separate qualification"}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="write an explicit gfx906 run config from existing local artifacts")
    p.add_argument("--family", choices=FAMILIES, required=True)
    for name in ("model", "exe", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("pack", "mtp", "draft-model", "ple-gguf", "vision-exe", "mmproj", "engine-args-file"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--cwd", type=Path, default=ROOT)
    p.add_argument("--context", type=int, required=True, help="explicit context; placement/precision stay in engine args")
    p.add_argument("--name", help="stable model name exposed by the API")
    p.add_argument("--engine-arg", action="append", default=[], help="one exact argument; for options use --engine-arg=--flag")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--gpu", action="append", type=int, help="HIP device index; repeat for multiple devices")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--vision-tokens", type=int, default=1024)
    p.add_argument("--vision-threads", type=int, default=16)
    p.add_argument("--replace", action="store_true", help="atomically replace the selected output after validation")
    p = sub.add_parser("validate", help="check scope, sidecar roles and local launch files without starting a model")
    p.add_argument("config", type=Path)
    p = sub.add_parser("migrate", help="copy an existing profile with canonical metadata identity; args/env stay exact")
    p.add_argument("config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--replace", action="store_true")
    p = sub.add_parser("tokenizer", help="extract a retained model tokenizer atomically to a new directory")
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("inspect", help="read local or remote GGUF headers and compare historical fingerprints")
    p.add_argument("source")
    p.add_argument("variant", nargs="?")
    return ap


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    try:
        if a.command == "inspect":
            return subprocess.call([sys.executable, str(ROOT / "tools/strata_inspect.py"), a.source, *([a.variant] if a.variant else [])])
        if a.command == "tokenizer":
            result = tokenizer(a.model, a.output)
            print(json.dumps({"output": str(a.output.resolve()), **result}, indent=2))
            return 0
        if a.command == "validate":
            cfg = read_config(a.config)
            identity = validate(cfg)
            output = a.config
        else:
            if a.command == "migrate" and a.output.resolve() == a.config.resolve():
                raise ValueError("migrate requires a different output path; the source profile remains intact")
            cfg = prepare(a) if a.command == "prepare" else migrate(a.config)
            identity = write_config(a.output, cfg, replace=a.replace)
            output = a.output
        print(json.dumps(summary(cfg, identity, output), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError) as err:
        print(f"setup: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
