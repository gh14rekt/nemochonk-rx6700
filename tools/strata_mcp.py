#!/usr/bin/env python3
"""MCP operations for prepared gfx906 Qwen4Exp and Inkling configurations.

Lists admitted run configs, checks status, starts/stops owned server processes,
reads bounded logs and runs explicit benchmark requests. Model installation and
automatic hardware/quantization recommendations are intentionally absent; use
setup.py prepare/migrate/validate to create a reviewed local configuration.
Process identity guards prevent stopping a reused PID or an unrelated server.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

PROTOCOL = "2025-06-18"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")   # the revisions this server answers in
VERSION = "0.1.0"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEFAULT_ROOT))
DEFAULT_PORT = 8080
STATE_DIR = ".strata-mcp"                             # in the Strata folder (git-ignored)

BENCH_PROMPT = ("Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle. "
                "Plain prose, no title.")

def log(msg: str) -> None:
    """Diagnostics go to stderr: stdout carries only the protocol."""
    try:
        sys.stderr.write(f"[strata-mcp] {msg}\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


# ------------------------------------------------------------------------------------------------ processes
def proc_identity(pid) -> str | None:
    """A token for a RUNNING process: its start time (so a reused process id is never mistaken for ours), or None
    when no such process runs."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    stat = Path(f"/proc/{pid}/stat")
    try:
        fields = stat.read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):                     # a zombie has ended
            return None
        return f"linux:{fields[19]}"                    # field 22 of stat: the start time in clock ticks
    except (OSError, IndexError):
        return None                                    # fail closed without Linux process identity


def proc_alive(pid, ident) -> bool:
    return bool(ident) and proc_identity(pid) == ident


def proc_terminate(pid, ident) -> bool:
    """Ask a process WE started to end with SIGTERM, the server's clean path. Never
    touches a process whose start time differs from the one recorded."""
    if not proc_alive(pid, ident):
        return False
    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except OSError:
        return False


def proc_kill_tree(pid, ident) -> bool:
    """End a server WE started together with its engine process group."""
    if not proc_alive(pid, ident):
        return False
    try:
        os.killpg(int(pid), signal.SIGKILL)             # started as a session leader: its group is its own
        return True
    except OSError:
        try:
            os.kill(int(pid), signal.SIGKILL)
            return True
        except OSError:
            return False


def end_group_leftovers(pgid) -> None:
    """POSIX: after the server WE started (a session leader) is gone, end what is left of its process group - an
    engine it started but could not close (e.g. stopped while loading, before its own SIGTERM handler existed).
    While any member lives, the group id cannot belong to anybody else."""
    if not pgid:
        return
    for sig, wait in ((signal.SIGTERM, 20.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(int(pgid), sig)
        except OSError:
            return                                      # no such group left
        end = time.time() + wait
        while time.time() < end:
            try:
                os.killpg(int(pgid), 0)
            except OSError:
                return
            time.sleep(0.25)


def wait_gone(pid, ident, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not proc_alive(pid, ident):
            return True
        time.sleep(0.25)
    return not proc_alive(pid, ident)


def spawn_detached(cmd: list, cwd: Path, log_path: Path, env: dict | None = None) -> subprocess.Popen:
    """Start a background process whose output goes to log_path.  It keeps running when the AI client (and this
    server) ends in its own process group and session."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as logf:
        kw = dict(cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                  env=env, close_fds=True)
        return subprocess.Popen(cmd, start_new_session=True, **kw)


def run_quiet(cmd, timeout=30) -> str:
    """A command's stdout ('' when it is missing or fails)."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              ).stdout or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def read_tail(path: Path, lines: int, max_bytes: int = 512 * 1024) -> list[str]:
    """The last lines of a log; a progress line rewritten with \\r counts as its last version."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for raw in data.split("\n"):
        part = [p for p in raw.split("\r") if p.strip()]
        if part:
            out.append(part[-1].rstrip())
    return out[-lines:]


# ------------------------------------------------------------------------------------------------ HTTP
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # localhost: never through a proxy


def http_json(url: str, method="GET", body=None, api_key=None, timeout=3.0):
    """(status, JSON or None); status 0 when nothing answers."""
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except (OSError, ValueError):
        return 0, None
    try:
        return status, json.loads(raw or b"null")
    except ValueError:
        return status, None


def port_free(port: int, host="127.0.0.1") -> bool:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------ validation
class ToolError(Exception):
    """A clear message for the AI (and its user): the tool result is an error, the server goes on."""


def check_schema(schema: dict, args) -> dict:
    """The tools' JSON schemas, enforced: object, known properties only, types, enums, ranges, patterns."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    props = schema.get("properties", {})
    for k in args:
        if k not in props:
            raise ToolError(f"unknown argument {k!r}; this tool takes: {', '.join(props) or 'no arguments'}")
    for k in schema.get("required", []):
        if k not in args:
            raise ToolError(f"missing argument {k!r}")
    for k, v in args.items():
        p = props[k]
        t = p.get("type")
        if t == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            if isinstance(v, float) and v.is_integer():
                v = args[k] = int(v)
            elif isinstance(v, str) and re.fullmatch(r"\d{1,7}", v.strip()):
                v = args[k] = int(v.strip())              # some clients send numbers as strings
            else:
                raise ToolError(f"{k} must be a whole number")
        if t == "boolean" and not isinstance(v, bool):
            if v in ("true", "false"):
                v = args[k] = v == "true"
            else:
                raise ToolError(f"{k} must be true or false")
        if t == "string":
            if not isinstance(v, str):
                raise ToolError(f"{k} must be a string")
            if len(v) > p.get("maxLength", 300) or "\x00" in v or "\n" in v or "\r" in v:
                raise ToolError(f"{k} is too long or contains control characters")
            if "pattern" in p and not re.fullmatch(p["pattern"], v):
                raise ToolError(f"{k}={v!r} is not valid ({p.get('description', p['pattern'])})")
        if "enum" in p and v not in p["enum"]:
            raise ToolError(f"{k} must be one of: {', '.join(map(str, p['enum']))} (got {v!r})")
        if t == "integer":
            if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
                raise ToolError(f"{k} must be between {p.get('minimum')} and {p.get('maximum')} (got {v})")
    return args


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def norm(p) -> Path:
    """An absolute path with links resolved for allowed-root comparisons."""
    return Path(os.path.normcase(os.path.realpath(os.path.abspath(str(p)))))


# ------------------------------------------------------------------------------------------------ Strata
class Strata:
    """One Strata folder: what is installed there, the PC, and the processes this server started."""

    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root).resolve()
        self.state_dir = self.root / STATE_DIR
        self.lock = threading.Lock()                    # start / stop one at a time
        self.children: list[subprocess.Popen] = []      # reaped now and then (no zombies on POSIX)
        self._hw_cache = None
        self.python_override: str | None = None         # tests: the interpreter that runs the server
        self.health_timeout = 2.0


    # ---- paths
    def settings_path(self) -> Path:
        return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"

    def data_dir(self) -> Path:
        try:
            s = json.loads(self.settings_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
        d = s.get("data_dir") if isinstance(s, dict) else None
        return Path(d) if d else self.root.parent / "Strata-data"

    def allowed_roots(self) -> list[Path]:
        return [norm(self.root), norm(self.data_dir())]

    def allowed(self, p) -> bool:
        p = norm(p)
        return any(is_inside(p, r) for r in self.allowed_roots())

    def venv_python(self) -> Path:
        return self.root / ".venv" / "bin/python"

    def run_python(self) -> str:
        return self.python_override or str(self.venv_python() if self.venv_python().exists() else Path(sys.executable))

    def state(self, name: str) -> dict:
        try:
            d = json.loads((self.state_dir / f"{name}.json").read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_state(self, name: str, d: dict | None) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        f = self.state_dir / f"{name}.json"
        if d is None:
            f.unlink(missing_ok=True)
        else:
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
            os.replace(tmp, f)

    def reap(self):
        self.children = [p for p in self.children if p.poll() is None]

    # ---- what is installed
    def configs(self) -> list[Path]:
        return sorted((p for p in self.root.glob("strata-*.json") if not p.name.endswith(".shared-settings.json")),
                      key=lambda p: p.stat().st_mtime, reverse=True)   # #346: the Chat settings file is no config

    @staticmethod
    def read_config(path: Path) -> dict:
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
            return cfg if isinstance(cfg, dict) else {}
        except (OSError, ValueError):
            return {}

    def describe_config(self, path: Path) -> dict:
        cfg = self.read_config(path)
        a = cfg.get("args") if isinstance(cfg.get("args"), list) else []

        def val(k):
            return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
        tag = path.stem[len("strata-"):]
        from serve.models import describe
        from serve.runtime_config import validate_config
        entry = describe(path)
        problem = None
        try:
            validate_config(cfg, check_model=True)
        except (ValueError, OSError) as err:
            problem = str(err)
        if entry is None:
            problem = problem or "not a model run config"
        elif entry["status"] == "unavailable":
            problem = problem or entry["problem"]
        missing = [problem] if problem else []
        script = self.root / f"run-{tag}.sh"
        vis = cfg.get("vision")
        return {"model": tag, "config": path.name, "model_name": cfg.get("model_name"),
                "context": int(val("--max-context")) if str(val("--max-context") or "").isdigit() else None,
                "kv": val("--kv"), "images": ("gpu" if vis.get("gpu") else "cpu") if isinstance(vis, dict) else "off",
                "port": cfg.get("port", DEFAULT_PORT), "host": cfg.get("host", "127.0.0.1"),
                "gpu": cfg.get("gpu"), "api_key_set": bool(cfg.get("api_key")),
                "low_ram": "--resident-experts" in a or "--mmap-experts" in a,
                "start_script": script.name if script.exists() else None,
                "ready": not missing and bool(cfg), "missing_files": missing[:3],
                "last_used": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))}

    def find_config(self, model: str | None) -> Path:
        have = self.configs()
        if not have:
            raise ToolError("no model is installed in " + str(self.root) + " yet: prepare one with setup.py prepare")
        if not model:
            return have[0]                              # the most recently used, as setup starts it
        m = model.strip().lower()
        exact = [c for c in have if c.stem[len("strata-"):] == m]
        if exact:
            return exact[0]
        by_name = [c for c in have if str(self.read_config(c).get("model_name", "")).lower() == m]
        if by_name:
            return by_name[0]
        ends = [c for c in have if c.stem.endswith("-" + m)]
        if len(ends) == 1:
            return ends[0]
        raise ToolError(f"no installed model {model!r}; installed: " +
                        ", ".join(c.stem[len("strata-"):] for c in have))

    def engine_info(self) -> dict:
        for d in ("engine",):
            try:
                meta = json.loads((self.root / d / "BUILD.json").read_text())
                return {"folder": d, "version": meta.get("version"), "source": meta.get("source"),
                        "backend": meta.get("backend")}
            except (OSError, ValueError):
                continue
        return {"folder": None, "version": None}

    def installed(self) -> dict:
        return {"strata_folder": str(self.root), "python_env": self.venv_python().exists(),
                "engine": self.engine_info(), "models": [self.describe_config(c) for c in self.configs()]}

    # ---- the PC
    def hardware(self, fresh=False) -> dict:
        if self._hw_cache and not fresh and time.time() - self._hw_cache[0] < 600:
            hw = dict(self._hw_cache[1])
        else:
            hw = self._hardware()
            self._hw_cache = (time.time(), hw)
            hw = dict(hw)
        hw["disk_free_gb"] = self.disk_free(self.data_dir())
        return hw

    @staticmethod
    def disk_free(p: Path) -> float | None:
        p = Path(p)
        while not p.exists() and p.parent != p:
            p = p.parent
        try:
            return round(shutil.disk_usage(p).free / 1e9, 1)
        except OSError:
            return None

    def _hardware(self) -> dict:
        from serve import telemetry
        gpus = []
        for index in range(64):
            reader = telemetry.gpu_reader(index, amd=True)
            if not reader.ok():
                break
            gpus.append({"index": index, "name": reader.name(), **reader.read()})
        return {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
                "python": platform.python_version(), "ram_gb": round(own_ram_gb(), 1),
                "cpu": {"name": platform.processor(), "threads": os.cpu_count()}, "gpus": gpus,
                "qualification_gpu": "gfx906", "placement": "from each explicit run config"}

    # ---- the running server
    def ports(self, port: int | None) -> list[int]:
        if port:
            return [port]
        ps = [self.state("server").get("port")] + [self.describe_config(c)["port"] for c in self.configs()]
        return list(dict.fromkeys(int(p) for p in [*ps, DEFAULT_PORT] if isinstance(p, int)))

    def api_key_for(self, port: int) -> str | None:
        """The key a config of this folder set for that port (used for our own requests; never shown)."""
        for c in self.configs():
            cfg = self.read_config(c)
            if cfg.get("api_key") and int(cfg.get("port", DEFAULT_PORT)) == port:
                return cfg["api_key"]
        for c in self.configs():
            if self.read_config(c).get("api_key"):
                return self.read_config(c)["api_key"]
        return None

    def probe(self, port: int, deep=True) -> dict | None:
        """What answers on 127.0.0.1:port: a Strata server's facts, {"other": True} for something else, None for
        nothing."""
        base = f"http://127.0.0.1:{port}"
        st, health = http_json(base + "/health", timeout=self.health_timeout)
        if st == 0:
            return None
        if st != 200 or not isinstance(health, dict) or health.get("service") != "strata":
            return {"port": port, "other": True, "note": "something else answers on this port (not a Strata server)"}
        info = {"port": port, "url": base, "model": health.get("model"), "context": health.get("max_context"),
                "images": health.get("images"), "loaded": health.get("loaded"),
                "api_key_required": bool(health.get("api_key"))}
        if not deep:
            return info
        key = self.api_key_for(port)
        st, v1 = http_json(base + "/v1/status", api_key=key, timeout=self.health_timeout)
        if st == 200 and isinstance(v1, dict):
            info["engine_version"] = v1.get("engine")
            info["uptime_s"] = v1.get("uptime_s")
            info["requests_served"] = (v1.get("activity") or {}).get("requests")
            m = v1.get("machine") or {}
            if m.get("gpu"):
                info["gpu"] = m["gpu"]
            if m.get("ram"):
                info["ram"] = m["ram"]
            if v1.get("last_timings"):
                lt = v1["last_timings"]
                info["last_request"] = {k: lt.get(k) for k in ("prompt_n", "prompt_per_second", "predicted_n",
                                                               "predicted_per_second") if k in lt}
        elif st == 401:
            info["note"] = "the server wants an API key this folder's configs do not have"
        st, s = http_json(base + "/status", api_key=key, timeout=self.health_timeout)
        if st == 200 and isinstance(s, dict):
            info["busy"] = bool(s.get("busy"))
            info["activity"] = {k: s.get(k) for k in ("phase", "generated", "tokens_per_s", "queued", "elapsed_s")
                                if s.get(k) is not None}
        if "gpu" not in info:                           # older servers: the Monitor's numbers
            st, met = http_json(base + "/metrics", api_key=key, timeout=self.health_timeout)
            if st == 200 and isinstance(met, dict):
                hwn = met.get("hardware") or {}
                if hwn.get("gpu_mem_total"):
                    info["gpu"] = {"used_mib": round(hwn.get("gpu_mem_used", 0) / 2**20),
                                   "total_mib": round(hwn["gpu_mem_total"] / 2**20)}
                if hwn.get("ram_total"):
                    info["ram"] = {"used_gib": round(hwn.get("ram_used", 0) / 2**30, 1),
                                   "total_gib": round(hwn["ram_total"] / 2**30, 1)}
                info["engine_version"] = (met.get("engine") or {}).get("version")
        return info

    def tracked_server(self) -> dict | None:
        """The server this MCP server started, while it still runs (else its record is cleared)."""
        s = self.state("server")
        if not s:
            return None
        if proc_alive(s.get("pid"), s.get("ident")):
            return s
        return {**s, "ended": True}


def own_ram_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) * 1024 / 2**30
    except OSError:
        pass
    return 0.0


# ------------------------------------------------------------------------------------------------ the tools
GPUS_PATTERN = r"all|\d{1,2}(,\d{1,2}){1,7}"
MODEL_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,48}"


def tool_defs() -> list:
    port = {"type": "integer", "minimum": 1024, "maximum": 65535}
    model = {"type": "string", "pattern": MODEL_ID_PATTERN, "maxLength": 49}
    def tool(name, description, properties, *, readonly=True, destructive=False):
        return {"name": name, "description": description,
                "inputSchema": {"type": "object", "additionalProperties": False, "properties": properties},
                "annotations": {"readOnlyHint": readonly, "destructiveHint": destructive, "openWorldHint": False}}
    return [
        tool("strata_status", "Inspect local server state, admitted run configs and AMD/CPU hardware without changing placement or launching an engine.",
             {"port": port, "hardware": {"type": "boolean"}}),
        tool("strata_models", "List prepared Qwen4Exp and Inkling configurations with metadata-based admission and any missing artifact or scope problem.", {}),
        tool("strata_start", "Start a prepared, admitted model configuration; existing profiles keep their arguments and session settings. Only an owned process is tracked.",
             {"model": model, "port": port, "gpu": {"type": "integer", "minimum": 0, "maximum": 63},
              "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 600}}, readonly=False),
        tool("strata_stop", "Unload a model through its API and stop a server owned by this tool. An external server is only asked to unload; busy requests require force.",
             {"port": port, "force": {"type": "boolean"}}, readonly=False, destructive=True),
        tool("strata_logs", "Read a bounded tail of the owned server log or a configured engine log within this installation's allowed paths; no arbitrary path input.",
             {"source": {"type": "string", "enum": ["server", "engine"]}, "model": model,
              "lines": {"type": "integer", "minimum": 1, "maximum": 500}}),
        tool("strata_benchmark", "Send a short fixed greedy request through the running server and report its observed rates; refuses a busy server and makes no GPU parity claim.",
             {"port": port, "max_tokens": {"type": "integer", "minimum": 16, "maximum": 512}}),
        tool("strata_connect_info", "Report local OpenAI and Anthropic endpoint URLs, model name and connection examples without revealing configured API credentials.", {"port": port}),
    ]


class Tools:
    def __init__(self, strata: Strata):
        self.s = strata

    def defs(self) -> list:
        return tool_defs()

    def call(self, name: str, args) -> dict:
        defs = {d["name"]: d for d in self.defs()}
        if name not in defs:
            raise KeyError(name)
        args = check_schema(defs[name]["inputSchema"], args)
        return getattr(self, name)(**args)

    # ---- strata_status
    def strata_status(self, port=None, hardware=True) -> dict:
        s = self.s
        s.reap()
        servers = []
        for p in s.ports(port):
            info = s.probe(p)
            if info is not None:
                servers.append(info)
        tracked = s.tracked_server()
        out = {}
        running = [x for x in servers if not x.get("other")]
        if tracked and not tracked.get("ended"):
            mine = next((x for x in running if x["port"] == tracked["port"]), None)
            if mine:
                mine["started_by"] = f"this MCP server (pid {tracked['pid']})"
            else:
                out["loading"] = {"model": tracked.get("model"), "port": tracked["port"], "pid": tracked["pid"],
                                  "since": tracked.get("started"),
                                  "last_log_line": (read_tail(Path(tracked.get("log", "")), 1) or [None])[-1]}
        elif tracked and tracked.get("ended"):
            out["last_start"] = {"model": tracked.get("model"), "ended": True,
                                 "last_log_lines": read_tail(Path(tracked.get("log", "")), 6)}
        for x in running:
            x.setdefault("started_by", "outside this MCP server (its own window, a start script or a service)")
        out["running"] = running
        others = [x for x in servers if x.get("other")]
        if others:
            out["ports_used_by_other_programs"] = others
        if running:
            r = running[0]
            summary = (f"Strata is running on port {r['port']}: {r.get('model')}"
                       + (", busy" if r.get("busy") else ", idle")
                       + ("" if r.get("loaded", True) else " (model unloaded; the next request loads it)"))
        elif "loading" in out:
            summary = f"Strata is loading {out['loading']['model']} (port {out['loading']['port']})"
        else:
            summary = "Strata is not running"
        inst = s.installed()
        if not inst["models"]:
            summary += "; no model is installed yet"
        else:
            summary += "; installed: " + ", ".join(m["model"] for m in inst["models"])
        out["installed"] = inst
        if hardware:
            hw = s.hardware()
            out["hardware"] = hw
        return {"summary": summary, **out}

    # ---- strata_models
    def strata_models(self) -> dict:
        return {"summary": "Prepared configurations for the two retained gfx906 model families",
                "families": ["qwen4exp", "inkling2"],
                "models": [self.s.describe_config(c) for c in self.s.configs()],
                "source": "local run configs; GGUF metadata and typed sidecars determine admission"}

    # ---- strata_start
    def strata_start(self, model=None, port=None, gpu=None, wait_seconds=50) -> dict:
        s = self.s
        with s.lock:
            cfg_path = s.find_config(model)
            desc = s.describe_config(cfg_path)
            if not desc["ready"]:
                raise ToolError(f"{cfg_path.name} cannot start: {'; '.join(desc['missing_files'])}; validate the explicit profile with setup.py validate")
            port = port or desc["port"] or DEFAULT_PORT
            tracked = s.tracked_server()
            if tracked and not tracked.get("ended"):
                info = s.probe(tracked["port"])
                return {"summary": f"Strata is already {'running' if info else 'loading'} ({tracked.get('model')}, "
                                   f"port {tracked['port']}, started by this MCP server)"
                                   + ("" if tracked.get("model") == desc["model"] else
                                      ": stop it first (strata_stop) to start another model"),
                        "server": info}
            info = s.probe(port, deep=False)
            if info and not info.get("other"):
                return {"summary": f"a Strata server already runs on port {port} ({info.get('model')}), started "
                                   "outside this MCP server; stop it (close its window) or use another port",
                        "server": info}
            if info or not port_free(port):
                raise ToolError(f"port {port} is used by another program; choose another port (port=...)")
            py = s.run_python()
            if not Path(py).exists():
                raise ToolError("the configured Python executable is missing")
            cmd = [py, str(s.root / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
                   "--port", str(port)]
            if gpu is not None:
                cmd += ["--gpu", str(gpu)]
            log_path = s.state_dir / "server.log"
            s.state_dir.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n===== strata-mcp: start {desc['model']} on port {port} at "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            try:
                os.utime(cfg_path)                      # the most recently used model, as setup's start marks it
            except OSError:
                pass
            p = spawn_detached(cmd, s.root, log_path, env)
            s.children.append(p)
            time.sleep(0.1)
            ident = proc_identity(p.pid)
            s.save_state("server", {"pid": p.pid, "ident": ident, "port": port, "model": desc["model"],
                                    "config": cfg_path.name, "log": str(log_path),
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        return self.wait_ready(p, ident, port, desc, wait_seconds, log_path)

    def wait_ready(self, p, ident, port, desc, wait_seconds, log_path) -> dict:
        s = self.s
        end = time.time() + wait_seconds
        while True:
            if p.poll() is not None or not proc_alive(p.pid, ident):
                tail = read_tail(log_path, 15)
                end_group_leftovers(p.pid)
                s.save_state("server", None)
                raise ToolError(f"Strata stopped while starting (exit code {p.poll()}). Its last output:\n"
                                + "\n".join(tail))
            info = s.probe(port)
            if info and not info.get("other"):
                return {"summary": f"Strata is running: {info.get('model')} on http://127.0.0.1:{port}/v1 "
                                   "(OpenAI and Anthropic APIs; chat page at http://127.0.0.1:" + str(port) + "/)",
                        "server": {**info, "pid": p.pid}}
            if time.time() >= end:
                return {"summary": f"Strata is loading {desc['model']} (this takes 1-3 minutes; the PC may be slow "
                                   "meanwhile). Check with strata_status in a minute.",
                        "loading": {"pid": p.pid, "port": port,
                                    "last_log_line": (read_tail(log_path, 1) or [None])[-1]}}
            time.sleep(1.0)

    # ---- strata_stop
    def strata_stop(self, port=None, force=False) -> dict:
        s = self.s
        with s.lock:
            tracked = s.tracked_server()
            if tracked and tracked.get("ended"):
                s.save_state("server", None)
                tracked = None
            if tracked:
                port = tracked["port"]
                key = s.api_key_for(port)
                st, body = http_json(f"http://127.0.0.1:{port}/status", api_key=key, timeout=3)
                if st == 200 and isinstance(body, dict) and body.get("busy") and not force:
                    raise ToolError("a request is running on Strata right now; wait for it, or call strata_stop "
                                    "with force=true to stop anyway")
                st, body = http_json(f"http://127.0.0.1:{port}/unload", "POST", api_key=key, timeout=120)
                unloaded = (body or {}).get("status") if isinstance(body, dict) else None
                if st == 409 and not force:
                    raise ToolError("Strata is busy (a request is running or queued); call again with force=true "
                                    "to stop anyway")
                proc_terminate(tracked["pid"], tracked["ident"])   # POSIX: SIGTERM = the server's own Ctrl+C path
                clean = wait_gone(tracked["pid"], tracked["ident"], 30)
                if not clean:
                    proc_kill_tree(tracked["pid"], tracked["ident"])
                    wait_gone(tracked["pid"], tracked["ident"], 15)
                s.reap()
                gone = not proc_alive(tracked["pid"], tracked["ident"])
                if gone:
                    end_group_leftovers(tracked["pid"])
                    s.save_state("server", None)
                return {"summary": "Strata stopped" + ("" if gone else " - but its process still runs; see strata_logs")
                                   + (" (the engine unloaded itself first)" if unloaded == "unloaded" else ""),
                        "model": tracked.get("model"), "port": port, "engine_unloaded": unloaded,
                        "ended_cleanly": clean}
            for p in s.ports(port):
                info = s.probe(p, deep=False)
                if info and not info.get("other"):
                    key = s.api_key_for(p)
                    st, body = http_json(f"http://127.0.0.1:{p}/unload", "POST", api_key=key, timeout=120)
                    r = body.get("status") if isinstance(body, dict) else None
                    if st == 409:
                        raise ToolError("Strata is busy (a request is running); try again when it is done")
                    if st == 401:
                        raise ToolError("Strata (started outside this MCP server) wants an API key this folder's "
                                        "configs do not have; close its window to stop it")
                    return {"summary": f"Strata on port {p} was started outside this MCP server (its own window or a "
                                       f"service), so only its model was unloaded ({r}): its VRAM and RAM are free, "
                                       "but the server still listens and loads the model again on the next request. "
                                       "Close its window to end it completely.",
                            "port": p, "engine_unloaded": r}
            return {"summary": "Strata is not running"}

    # ---- strata_logs
    def strata_logs(self, source=None, model=None, lines=80) -> dict:
        s = self.s
        source = source or "server"
        if source == "server":
            path = s.state_dir / "server.log"
        else:
            cfg = s.find_config(model or (s.state("server").get("model")))
            raw = s.read_config(cfg).get("log")
            if not raw:
                raise ToolError(f"{cfg.name} names no engine log")
            path = Path(raw)
            if not s.allowed(path):
                raise ToolError(f"{cfg.name}'s log {raw} is outside the Strata folder and its data folder: not shown")
        if not path.exists():
            return {"summary": f"no {source} log yet ({path})", "log": str(path), "lines": []}
        tail = read_tail(path, lines)
        return {"summary": f"last {len(tail)} lines of the {source} log", "log": str(path), "lines": tail}

    # ---- strata_benchmark
    def strata_benchmark(self, port=None, max_tokens=200) -> dict:
        s = self.s
        target = None
        for p in s.ports(port):
            info = s.probe(p, deep=False)
            if info and not info.get("other"):
                target = info
                break
        if target is None:
            raise ToolError("Strata is not running: start it first (strata_start)")
        p = target["port"]
        key = s.api_key_for(p)
        st, stat = http_json(f"http://127.0.0.1:{p}/status", api_key=key, timeout=3)
        if st == 200 and isinstance(stat, dict) and (stat.get("busy") or stat.get("queued")):
            raise ToolError("Strata is busy with a request; run the speed test when it is idle")
        body = {"model": target.get("model") or "strata", "max_tokens": max_tokens, "temperature": 0,
                "reasoning_effort": "none", "stream": False,
                "messages": [{"role": "user", "content": BENCH_PROMPT}]}
        t0 = time.time()
        st, r = http_json(f"http://127.0.0.1:{p}/v1/chat/completions", "POST", body, api_key=key, timeout=600)
        wall = time.time() - t0
        if st != 200 or not isinstance(r, dict):
            msg = (r or {}).get("error", {}).get("message") if isinstance(r, dict) else None
            raise ToolError(f"the request failed (HTTP {st}): {msg or 'no answer'}")
        usage, tm = r.get("usage") or {}, r.get("timings") or {}
        n = usage.get("completion_tokens") or tm.get("predicted_n") or 0
        out = {"model": r.get("model"), "port": p, "prompt_tokens": usage.get("prompt_tokens"),
               "output_tokens": n, "wall_s": round(wall, 2),
               "output_tok_s": round(tm["predicted_per_second"], 1) if tm.get("predicted_per_second") else None,
               "prompt_tok_s": round(tm["prompt_per_second"], 1) if tm.get("prompt_per_second") else None,
               "wall_tok_s": round(n / wall, 1) if wall > 0 and n else None,
               "finish_reason": ((r.get("choices") or [{}])[0]).get("finish_reason"),
               "settings": f"greedy (temperature 0), thinking off, max_tokens {max_tokens}, a fixed story prompt"}
        speed = out["output_tok_s"] or out["wall_tok_s"]
        out["summary"] = (f"{n} tokens at {speed} tokens/s" + (f" (prompt {out['prompt_tok_s']} tokens/s)"
                                                              if out["prompt_tok_s"] else "")
                          + f", {wall:.1f} s in total")
        out["note"] = ("output speed depends on the context length, the GPU's free VRAM and what else the PC does; "
                       "the first request after a start is slower")
        return out

    # ---- strata_connect_info
    def strata_connect_info(self, port=None) -> dict:
        s = self.s
        target = None
        for p in s.ports(port):
            info = s.probe(p, deep=False)
            if info and not info.get("other"):
                target = info
                break
        if port is None:
            cfgs = s.configs()
            port = target["port"] if target else (s.describe_config(cfgs[0])["port"] if cfgs else DEFAULT_PORT)
        model = (target or {}).get("model") or "strata"
        key_needed = (target or {}).get("api_key_required")
        if key_needed is None:
            key_needed = any(s.describe_config(c)["api_key_set"] for c in s.configs())
        key = "<your api_key from strata-<model>.json>" if key_needed else "none"
        base = f"http://127.0.0.1:{port}"
        return {
            "summary": (f"Strata {'runs' if target else 'will run'} at {base}: OpenAI base URL {base}/v1, Anthropic "
                        f"base URL {base}" + (" (an API key is required)" if key_needed else " (any API key works)")),
            "running": bool(target), "openai_base_url": f"{base}/v1", "anthropic_base_url": base,
            "anthropic_messages_endpoint": f"{base}/v1/messages", "chat_page": base + "/", "model": model,
            "api_key": ("required: the \"api_key\" value in the Strata folder's strata-<model>.json"
                        if key_needed else "not required (send any value)"),
            "examples": {
                "claude_code": {"env": {"ANTHROPIC_BASE_URL": base, "ANTHROPIC_AUTH_TOKEN": key,
                                        "ANTHROPIC_MODEL": "claude-sonnet-4-5"},
                                "note": "Claude Code needs a Claude model name it knows; Strata ignores the name"},
                "codex_cli": {"file": "~/.codex/config.toml",
                              "toml": f'model = "{model}"\nmodel_provider = "strata"\n\n[model_providers.strata]\n'
                                      f'name = "Strata"\nbase_url = "{base}/v1"\nwire_api = "chat"'},
                "openai_python": (f'from openai import OpenAI\nclient = OpenAI(base_url="{base}/v1", api_key="{key}")\n'
                                  f'r = client.chat.completions.create(model="{model}", messages=[{{"role": "user", '
                                  f'"content": "Hello!"}}])\nprint(r.choices[0].message.content)'),
                "curl": (f"curl {base}/v1/chat/completions -H \"Content-Type: application/json\" "
                         + (f"-H \"Authorization: Bearer {key}\" " if key_needed else "")
                         + f"-d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": "
                           "\"Hello!\"}]}'"),
                "openai_compatible_apps": {"base_url": f"{base}/v1", "api_key": key, "model": model,
                                           "apps": "Cursor (Settings > Models > OpenAI base URL override), "
                                                   "Continue, Open WebUI, LM Studio clients, aider "
                                                   f"(--openai-api-base {base}/v1)"}},
            "other_devices": "set host and api_key explicitly in the reviewed run config for network access (docs/DETAILS.md)"}


# ------------------------------------------------------------------------------------------------ MCP over stdio
INSTRUCTIONS = ("GCNStrata serves Qwen4Exp and Inkling-2-Mini on AMD gfx906. Call strata_status and strata_models "
                "to inspect prepared configurations. Start an admitted config with strata_start; strata_stop only "
                "ends owned processes or requests an external server to unload. Model preparation is explicit: "
                "setup.py prepare/migrate/validate. Use strata_logs and strata_connect_info for local operations.")


class McpServer:
    def __init__(self, strata: Strata, out=None):
        self.strata = strata
        self.tools = Tools(strata)
        self.out = out
        self.write_lock = threading.Lock()
        self.protocol = PROTOCOL

    def send(self, msg: dict) -> None:
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        with self.write_lock:
            self.out.write(data)
            self.out.flush()

    @staticmethod
    def result(rid, result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    @staticmethod
    def error(rid, code, message):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}

    def handle(self, msg) -> dict | None:
        """One JSON-RPC message -> its response (None for a notification or a response)."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return self.error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
        if "method" not in msg:
            return None                                 # a response to something we never ask: ignored
        method, rid, params = msg["method"], msg.get("id"), msg.get("params") or {}
        if "id" not in msg:
            return None                                 # notifications (initialized, cancelled ...): nothing to say
        if not isinstance(params, dict):
            return self.error(rid, -32602, "params must be an object")
        if method == "initialize":
            asked = str(params.get("protocolVersion") or PROTOCOL)
            self.protocol = asked if asked in PROTOCOLS else PROTOCOL
            return self.result(rid, {"protocolVersion": self.protocol,
                                     "capabilities": {"tools": {"listChanged": False}},
                                     "serverInfo": {"name": "strata", "title": "Strata", "version": VERSION},
                                     "instructions": INSTRUCTIONS})
        if method == "ping":
            return self.result(rid, {})
        if method == "tools/list":
            return self.result(rid, {"tools": self.tools.defs()})
        if method == "tools/call":
            name = params.get("name")
            try:
                res = self.tools.call(name, params.get("arguments"))
                return self.result(rid, self.content(res, error=False))
            except KeyError:
                return self.error(rid, -32602, f"unknown tool: {name}")
            except ToolError as e:
                return self.result(rid, self.content({"error": str(e)}, error=True))
            except Exception as e:                      # noqa: BLE001 - a bug must not end the server
                log("tool failed:\n" + traceback.format_exc())
                return self.result(rid, self.content({"error": f"internal error in {name}: {e}"}, error=True))
        if method in ("resources/list", "prompts/list"):
            return self.result(rid, {method.split("/")[0]: []})
        return self.error(rid, -32601, f"method not found: {method}")

    def content(self, res: dict, error: bool) -> dict:
        text = json.dumps(res, indent=1, ensure_ascii=False)
        out = {"content": [{"type": "text", "text": text}], "isError": error}
        if self.protocol >= "2025-06-18":
            out["structuredContent"] = res
        return out

    def serve(self, inp) -> None:
        """Read JSON-RPC lines until stdin closes; tool calls run in their own threads (a start waits for the model
        while pings and status calls are still answered)."""
        threads = []
        for raw in inp:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.send(self.error(None, -32700, "parse error"))
                continue
            batch = isinstance(msg, list)
            if batch or (isinstance(msg, dict) and msg.get("method") == "tools/call"):
                t = threading.Thread(target=self._run, args=(msg,), daemon=True)
                t.start()
                threads.append(t)
                threads = [x for x in threads if x.is_alive()]
            else:
                self._run(msg)
        for t in threads:
            t.join(timeout=5)

    def _run(self, msg) -> None:
        if isinstance(msg, list):
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            if out:
                data = (json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8")
                with self.write_lock:
                    self.out.write(data)
                    self.out.flush()
            return
        r = self.handle(msg)
        if r is not None:
            self.send(r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strata's MCP server (stdio): start, check and stop prepared gfx906 configurations "
                                             "from an AI assistant. See docs/MCP_SERVER.md.")
    ap.add_argument("--root", help="the Strata folder (default: the one this file is in)")
    a = ap.parse_args(argv)
    if sys.version_info < (3, 10):
        log("Python 3.10 or newer is needed")
        return 2
    root = Path(a.root).expanduser().resolve() if a.root else DEFAULT_ROOT
    if not (root / "setup.py").is_file() or not (root / "serve" / "server.py").is_file():
        log(f"{root} is not a Strata folder (no setup.py / serve/server.py)")
        return 2
    out = sys.stdout.buffer
    sys.stdout = sys.stderr                             # stray prints must never corrupt the protocol stream
    server = McpServer(Strata(root), out)
    log(f"ready (Strata folder {root})")
    try:
        server.serve(sys.stdin.buffer)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
