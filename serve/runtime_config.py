"""One launch profile for the retained engines; engine arithmetic getters remain lazy.

This module validates the product boundary, resolves config/process precedence once,
and produces a redacted receipt of the actual launch. It does not reinterpret tuning
values or modify native/poly session fingerprints.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Mapping


@lru_cache(maxsize=1)
def retired_controls() -> dict[str, str]:
    result = {}
    for line in Path(__file__).with_name("retired_env.def").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        match = re.fullmatch(r'STRATA_RETIRED_ENV\((STRATA_[A-Z0-9_]+),\s*("(?:[^"\\]|\\.)*")\)', line)
        if match is None:
            raise RuntimeError("invalid retired-control schema")
        name, reason = match.groups()
        if name in result:
            raise RuntimeError(f"duplicate retired control {name}")
        result[name] = ast.literal_eval(reason)
    return result


def validate_environment(env: Mapping[str, object], *, cfg: dict | None = None) -> None:
    for name, reason in retired_controls().items():
        if name in env:
            raise ValueError(f"{name} is retired: {reason}; remove it from the launch environment/config")
    if cfg is not None and is_poly(cfg) and "STRATA_BATCH_MTP" in env:
        raise ValueError("STRATA_BATCH_MTP is native Qwen only; remove it from the Inkling environment/config")


def validate_config(cfg: dict, *, check_model: bool = False) -> dict | None:
    if not isinstance(cfg, dict):
        raise ValueError("engine config must be a JSON object")
    if cfg.get("backend") not in (None, "hip"):
        raise ValueError("GCNStrata requires backend=hip with a gfx906 build; other GPU backends are retired")
    args = cfg.get("args", [])
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        raise ValueError("args must be a list of strings (one flag/value per entry)")
    env = cfg.get("env")
    if env is None:
        env = {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and k and "=" not in k and "\0" not in k for k in env):
        raise ValueError("env must be an object with environment-variable names")
    if any(not isinstance(v, (str, int, float, bool)) or "\0" in str(v) for v in env.values()):
        raise ValueError("env values must be scalar strings or numbers without NUL")
    validate_environment(env, cfg=cfg)
    if cfg.get("images"):
        raise ValueError("Qwen-Image generation is retired; use vision for retained model image inputs")
    if not is_poly(cfg):
        from serve.cache_policy import native_cache_policy
        native_cache_policy(cfg)
    retired_args = {"--kv-grow", "--no-kv-grow", "--vram-elastic", "--vram-segment-mib"}
    if any(arg.split("=", 1)[0] in retired_args for arg in args):
        raise ValueError("native CUDA-driver VMM options are retired on gfx906; remove kv-grow/vram-elastic options")
    if cfg.get("vram_segment_mib") is not None:
        raise ValueError("vram_segment_mib is retired with the native segmented cache")
    if cfg.get("vram_elastic") and not is_poly(cfg):
        raise ValueError("vram_elastic is unavailable for native Qwen on gfx906; CPU vision elastic remains supported")
    if is_poly(cfg):
        batch_args = {"--batch", "--slots", "--batch-mtp", "--check-batch"}
        if any(arg.split("=", 1)[0] in batch_args for arg in args) or cfg.get("parallel") not in (None, False, 0, 1):
            raise ValueError("Inkling uses one sequence per engine: parallel/--batch/--slots/--batch-mtp/"
                             "--check-batch are unavailable; use independent replicas for concurrency")
        native_split = {"--layer-split", "--split-skip-if-fits"}
        if any(arg.split("=", 1)[0] in native_split for arg in args) or any(
                key in cfg for key in ("layer_split", "split_skip_if_fits")):
            raise ValueError("layer_split/--layer-split and split_skip_if_fits belong to native Qwen; "
                             "remove them from the Inkling config and keep its explicit TP/DualTP arguments")
    if cfg.get("hip_ordinal") is not None:
        raise ValueError("hip_ordinal was a Windows adapter override; set gpu to the Linux HIP ordinal instead")
    if "prevent_sleep" in cfg:
        raise ValueError("prevent_sleep was a Windows-only power hook; remove it from the Linux launch config")
    if cfg.get("lib_dirs") is not None and (not isinstance(cfg["lib_dirs"], list) or
                                            not all(isinstance(x, str) for x in cfg["lib_dirs"])):
        raise ValueError("lib_dirs must be a list of library directories")
    if check_model:
        from serve.model_scope import validate_model_config
        return validate_model_config(cfg)
    return None


def is_poly(cfg: dict) -> bool:
    """The retained Poly executable, including installed commit-suffixed binaries."""
    name = Path(str(cfg.get("exe") or "")).name.lower()
    if name in ("strata-glm", "strata-glm.exe"):
        raise ValueError("strata-glm is retired; use the gfx906 strata-poly Inkling engine")
    args = cfg.get("args") or []
    if "--model" in args and "--native" not in args:
        return True
    arch = cfg.get("arch", cfg.get("architecture"))
    if arch in ("inkling2", "inkling2_loop"):
        return True
    if arch == "qwen4exp" or "--native" in args:
        return False
    return re.fullmatch(r"strata-poly(?:-[0-9a-f]{8}(?:[0-9a-f]{4})?)?(?:\.exe)?", name) is not None


_SENSITIVE = re.compile(r"API_?KEY|PASSWORD|SECRET|ACCESS_?TOKEN|AUTH|CREDENTIAL", re.I)


def _receipt_args(args: tuple[str, ...]) -> list[str]:
    result = []
    hide_next = False
    for arg in args:
        if hide_next:
            result.append("<redacted>")
            hide_next = False
            continue
        flag, eq, _ = arg.partition("=")
        private = flag.startswith("--") and (_SENSITIVE.search(flag.replace("-", "_")) or flag == "--token")
        result.append(flag + "=<redacted>" if private and eq else arg)
        hide_next = bool(private and not eq)
    return result


@dataclass(frozen=True)
class ResolvedProfile:
    engine: str
    argv: tuple[str, ...]
    environment: dict[str, str] = field(repr=False)
    env_sources: dict[str, str] = field(repr=False)
    backend: str = "hip"

    def receipt(self) -> dict:
        # Never serialize the whole inherited environment or arbitrary config keys.
        # Numeric research controls and the device selector are safe allowlisted data;
        # paths/other strings stay private, and absent controls keep engine defaults.
        env = {}
        for name, value in sorted(self.environment.items()):
            if _SENSITIVE.search(name):
                continue
            if name == "HIP_VISIBLE_DEVICES" or (name.startswith("STRATA_") and
                    re.fullmatch(r"[-+0-9.,:eE\s]*", value)):
                env[name] = {"value": value, "source": self.env_sources.get(name, "process")}
        return {"schema": 1, "engine": self.engine, "backend": self.backend,
                "session_backend": "hip" if self.engine == "inkling2" else "cuda",
                "argv": _receipt_args(self.argv), "env": env,
                "tuning_resolution": "supplied values; engine getters retain their original parsing and first-use defaults"}


def resolve_profile(cfg: dict, *, parent_env: Mapping[str, str] | None = None,
                    resolved_args: list[str] | tuple[str, ...] | None = None,
                    visible_devices: list[int] | None = None) -> ResolvedProfile:
    validate_config(cfg)
    env = dict(os.environ if parent_env is None else parent_env)
    sources = {}
    if visible_devices:
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible_devices)
        sources["HIP_VISIBLE_DEVICES"] = "config.gpu"
    for name, value in (cfg.get("env") or {}).items():
        env[name] = str(value)  # Preserve the launcher's existing string conversion.
        sources[name] = "config.env"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        key = "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join(dirs + ([env[key]] if env.get(key) else []))
        sources[key] = "config.lib_dirs"
    validate_environment(env, cfg=cfg)
    args = cfg.get("args", []) if resolved_args is None else resolved_args
    if not is_poly(cfg):
        from serve.cache_policy import native_cache_policy
        native_cache_policy(cfg, args)
    return ResolvedProfile("inkling2" if is_poly(cfg) else "qwen4exp", tuple(args), env, sources)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and print a redacted GCNStrata launch profile")
    parser.add_argument("config", type=Path)
    parser.add_argument("--check-model", action="store_true", help="also validate GGUF target and sidecar identities")
    args = parser.parse_args()
    from serve.server import engine_args, hip_visible, run_config
    cfg = run_config(args.config)
    validate_config(cfg, check_model=args.check_model)
    print(json.dumps(resolve_profile(cfg, resolved_args=engine_args(cfg), visible_devices=hip_visible(cfg)).receipt(), indent=2))


if __name__ == "__main__":
    main()
