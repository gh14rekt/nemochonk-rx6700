"""MCP retained-config protocol and process lifecycle tests; no GPU or weights.

A fake server exercises real owned-process start, guarded stop, external-server
unload, PID reuse protection, bounded logs and argument validation.
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strata_mcp as M  # noqa: E402


FAKE_SERVER = r'''
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
a = sys.argv
port = int(a[a.index("--port") + 1])
cfg = json.loads(Path(a[a.index("--config") + 1]).read_text())
root = Path(__file__).resolve().parent.parent
print("loading the model (fake) ...", flush=True)
if cfg.get("crash"):
    print("engine failed: out of memory (fake)", flush=True)
    sys.exit(3)
time.sleep(cfg.get("delay", 0))
state = {"loaded": True}
class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass
    def js(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/health":
            self.js(200, {"status": "ok", "service": "strata", "model": cfg["model_name"], "max_context": 32768,
                          "images": False, "api_key": False, "loaded": state["loaded"]})
        elif p == "/status":
            self.js(200, {"busy": bool(cfg.get("busy")), "queued": 0})
        elif p == "/v1/status":
            self.js(200, {"service": "strata", "engine": "0.1.32", "uptime_s": 5, "activity": {"requests": 0},
                          "machine": {"gpu": {"name": "Fake GPU", "used_mib": 11000, "total_mib": 12227},
                                      "ram": {"used_gib": 40.0, "total_gib": 63.1}}})
        else:
            self.js(404, {"error": {"message": "not found"}})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        p = self.path.split("?")[0]
        if p == "/unload":
            state["loaded"] = False
            with open(root / "unloaded.txt", "a") as f:
                f.write(str(port) + "\n")
            self.js(200, {"status": "unloaded"})
        elif p == "/v1/chat/completions":
            with open(root / "bench-request.json", "w") as f:
                json.dump(body, f)
            self.js(200, {"model": cfg["model_name"], "choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
                          "usage": {"prompt_tokens": 30, "completion_tokens": body.get("max_tokens", 1)},
                          "timings": {"predicted_per_second": 61.5, "prompt_per_second": 400.0}})
        else:
            self.js(404, {})
httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
def term(*_):
    print("[strata] stopped (fake)", flush=True)
    os._exit(0)
signal.signal(signal.SIGTERM, term)
print(f"ready: http://127.0.0.1:{port}/v1", flush=True)
httpd.serve_forever()
'''


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_for(cond, seconds=30.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return cond()


FAKE_HW = {"os": "TestOS 1", "ram_gb": 64.0, "cpu": {"name": "Fake CPU", "cores": 12, "avx2": True, "avx512": True},
           "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.9, "arch": "120", "vendor": "nvidia",
                     "problem": None, "usable": True}]}


class FakeRoot(unittest.TestCase):
    """A temporary Strata folder with a fake HTTP server and local GGUF headers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root = base / "Strata"
        (self.root / "serve").mkdir(parents=True)
        (self.root / "setup.py").write_text("# prepared configurations only\n")
        (self.root / "serve" / "server.py").write_text(FAKE_SERVER)
        self.env_backup = {k: os.environ.get(k) for k in ("APPDATA", "XDG_CONFIG_HOME")}
        os.environ["APPDATA"] = os.environ["XDG_CONFIG_HOME"] = str(base / "config")
        self.strata = M.Strata(self.root)
        self.strata.python_override = sys.executable
        self.strata.health_timeout = 1.0
        self.strata._hardware = lambda: dict(FAKE_HW)
        self.strata.disk_free = lambda p: 1000.0
        self.tools = M.Tools(self.strata)
        self.extra = []

    def tearDown(self):
        for p in self.extra:
            if p.poll() is None:
                p.kill()
                p.wait(10)
        srv = self.strata.state("server")
        if srv and M.proc_alive(srv.get("pid"), srv.get("ident")):
            M.proc_kill_tree(srv["pid"], srv["ident"])
            M.wait_gone(srv["pid"], srv["ident"], 10)
        for p in self.strata.children:
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                pass
        for k, v in self.env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for _ in range(20):                             # wait for the fixture log to close
            try:
                self.tmp.cleanup()
                break
            except OSError:
                time.sleep(0.25)

    def call(self, name, args=None):
        """A tools/call through the JSON-RPC layer: (result dict, isError)."""
        srv = M.McpServer(self.strata, io.BytesIO())
        r = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": args or {}}})
        res = r["result"]
        return json.loads(res["content"][0]["text"]), res["isError"]

    def write_config(self, tag="q2_0", port=8080, **extra):
        from serve.test_model_scope import gguf
        target = gguf(self.root / "model.weights", "qwen4exp")
        tok = self.root / "tokenizer"
        tok.mkdir(exist_ok=True)
        (tok / "vocab.json").write_text("{}")
        cfg = {"exe": sys.executable, "args": ["--native", str(target), "--max-context", "32768"], "port": port,
               "cwd": str(self.root), "tokenizer": str(tok), "backend": "hip",
               "model_name": f"qwen3.8-flash-next-{tag}", "log": str(self.root / f"strata-{tag}.log"), **extra}
        (self.root / f"strata-{tag}.json").write_text(json.dumps(cfg))
        (self.root / f"strata-{tag}.log").write_text("engine line 1\nengine line 2\n")
        return cfg


# ------------------------------------------------------------------------------------------------ the protocol
class Protocol(FakeRoot):
    def run_lines(self, msgs):
        inp = io.BytesIO(("\n".join(m if isinstance(m, str) else json.dumps(m) for m in msgs) + "\n").encode())
        out = io.BytesIO()
        M.McpServer(self.strata, out).serve(inp)
        return {m.get("id"): m for m in (json.loads(x) for x in out.getvalue().decode().splitlines())}

    def test_handshake_list_call(self):
        r = self.run_lines([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "strata_models", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
        ])
        init = r[1]["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual(init["serverInfo"]["name"], "strata")
        names = [t["name"] for t in r[2]["result"]["tools"]]
        self.assertEqual(names, ["strata_status", "strata_models", "strata_start", "strata_stop",
                                 "strata_logs", "strata_benchmark", "strata_connect_info"])
        for t in r[2]["result"]["tools"]:
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertFalse(t["inputSchema"]["additionalProperties"])
            self.assertGreater(len(t["description"]), 60)
        call = r[3]["result"]
        self.assertFalse(call["isError"])
        self.assertIn("families", call["structuredContent"])
        self.assertEqual(call["structuredContent"]["families"], ["qwen4exp", "inkling2"])
        self.assertEqual(r[4]["result"], {})
        self.assertNotIn(None, r)                       # the notification got no answer

    def test_older_protocol_and_errors(self):
        r = self.run_lines([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            "{not json",
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "rm_rf", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 3, "method": "no/such"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "strata_logs", "arguments": []}},
        ])
        self.assertEqual(r[1]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(r[None]["error"]["code"], -32700)
        self.assertEqual(r[2]["error"]["code"], -32602)
        self.assertEqual(r[3]["error"]["code"], -32601)
        self.assertTrue(r[4]["result"]["isError"])
        self.assertNotIn("structuredContent", r[4]["result"])   # 2024-11-05 has no structured results

    def test_real_stdio_process(self):
        """The script itself over a pipe: stdout carries only JSON-RPC lines."""
        msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "strata_logs", "arguments": {"source": "server"}}}]
        p = subprocess.run([sys.executable, str(HERE / "strata_mcp.py"), "--root", str(self.root)],
                           input="\n".join(json.dumps(m) for m in msgs) + "\n", capture_output=True, text=True,
                           timeout=60, env=dict(os.environ))
        lines = [json.loads(x) for x in p.stdout.splitlines()]
        self.assertEqual(sorted(m["id"] for m in lines), [1, 2, 3])
        self.assertEqual(len(next(m for m in lines if m["id"] == 2)["result"]["tools"]), 7)
        self.assertIn("ready", p.stderr)

    def test_not_a_strata_folder(self):
        p = subprocess.run([sys.executable, str(HERE / "strata_mcp.py"), "--root", self.tmp.name], input="",
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)


# ------------------------------------------------------------------------------------------------ validation
class Validation(FakeRoot):
    def assertRejected(self, tool, args, text):
        res, err = self.call(tool, args)
        self.assertTrue(err, f"{tool} {args} was accepted: {res}")
        self.assertIn(text, res["error"])


    def test_installer_is_absent_and_target_metadata_blocks_start(self):
        self.assertNotIn("strata_install", [x["name"] for x in self.tools.defs()])
        self.write_config("q2_0")
        from serve.test_model_scope import gguf
        gguf(self.root / "model.weights", "llama")
        self.assertRejected("strata_start", {}, "architecture")

    def test_other_tools_arguments(self):
        self.assertRejected("strata_start", {"model": "../../etc/passwd"}, "not valid")
        self.assertRejected("strata_start", {"model": "q2_0"}, "no model is installed")
        self.write_config("q2_0")
        self.assertRejected("strata_start", {"model": "iq3_s"}, "no installed model 'iq3_s'")
        self.assertRejected("strata_start", {"wait_seconds": 100000}, "between")
        self.assertRejected("strata_logs", {"lines": 0}, "between")
        self.assertRejected("strata_logs", {"source": "/etc/passwd"}, "source must be one of")
        self.assertRejected("strata_benchmark", {"max_tokens": 100000}, "between")
        self.assertRejected("strata_stop", {"force": "yes"}, "true or false")

    def test_engine_log_outside_is_not_read(self):
        self.write_config("q2_0", log=str(Path(self.tmp.name).parent / "elsewhere.log"))
        res, err = self.call("strata_logs", {"source": "engine", "model": "q2_0"})
        self.assertTrue(err)
        self.assertIn("outside the Strata folder", res["error"])
        self.write_config("q2_0")
        res, err = self.call("strata_logs", {"source": "engine"})
        self.assertFalse(err)
        self.assertEqual(res["lines"], ["engine line 1", "engine line 2"])


# ------------------------------------------------------------------------------------------------ install


# ------------------------------------------------------------------------------------------------ start / stop / status
class StartStop(FakeRoot):
    def test_start_status_bench_stop(self):
        port = free_port()
        self.write_config("q2_0", port=port, delay=1.5)
        res, err = self.call("strata_start", {"wait_seconds": 30})
        self.assertFalse(err, res)
        self.assertIn("Strata is running", res["summary"])
        pid = res["server"]["pid"]

        st, _ = self.call("strata_status", {"hardware": False})
        self.assertIn(f"running on port {port}", st["summary"])
        srv = st["running"][0]
        self.assertEqual(srv["engine_version"], "0.1.32")
        self.assertEqual(srv["gpu"]["total_mib"], 12227)
        self.assertIn("this MCP server", srv["started_by"])

        res, err = self.call("strata_start", {})            # already running: nothing new
        self.assertIn("already running", res["summary"])

        b, err = self.call("strata_benchmark", {"max_tokens": 64})
        self.assertFalse(err, b)
        self.assertEqual(b["output_tok_s"], 61.5)
        sent = json.loads((self.root / "bench-request.json").read_text())
        self.assertEqual((sent["temperature"], sent["max_tokens"], sent["reasoning_effort"]), (0, 64, "none"))

        c, _ = self.call("strata_connect_info", {})
        self.assertEqual(c["openai_base_url"], f"http://127.0.0.1:{port}/v1")

        logs, _ = self.call("strata_logs", {"source": "server"})
        self.assertTrue(any(line.startswith("ready:") for line in logs["lines"]))

        res, err = self.call("strata_stop", {})
        self.assertFalse(err, res)
        self.assertIn("Strata stopped", res["summary"])
        self.assertEqual(res["engine_unloaded"], "unloaded")
        self.assertEqual((self.root / "unloaded.txt").read_text().split(), [str(port)])
        ident = M.proc_identity(pid)
        self.assertIsNone(ident)
        st, _ = self.call("strata_status", {"hardware": False})
        self.assertEqual(st["running"], [])
        res, _ = self.call("strata_stop", {})
        self.assertEqual(res["summary"], "Strata is not running")

    def test_start_reports_a_crash(self):
        self.write_config("q2_0", port=free_port(), crash=True)
        res, err = self.call("strata_start", {"wait_seconds": 30})
        self.assertTrue(err)
        self.assertIn("out of memory (fake)", res["error"])
        self.assertEqual(self.strata.state("server"), {})

    def test_loading_then_ready(self):
        port = free_port()
        self.write_config("q2_0", port=port, delay=3)
        res, err = self.call("strata_start", {"wait_seconds": 0})
        self.assertIn("loading", res["summary"])
        st, _ = self.call("strata_status", {"hardware": False})
        self.assertIn("loading", st["summary"])
        self.assertTrue(wait_for(lambda: self.strata.probe(port) is not None, 30))

    def test_stop_while_busy_needs_force(self):
        port = free_port()
        self.write_config("q2_0", port=port, busy=True)
        self.call("strata_start", {"wait_seconds": 30})
        res, err = self.call("strata_stop", {})
        self.assertTrue(err)
        self.assertIn("force=true", res["error"])
        res, err = self.call("strata_stop", {"force": True})
        self.assertFalse(err, res)

    def test_external_server_is_only_unloaded(self):
        port = free_port()
        self.write_config("q2_0", port=port)
        p = subprocess.Popen([sys.executable, str(self.root / "serve" / "server.py"), "--config",
                              str(self.root / "strata-q2_0.json"), "--port", str(port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.extra.append(p)
        self.assertTrue(wait_for(lambda: self.strata.probe(port) is not None, 30))
        st, _ = self.call("strata_status", {"hardware": False})
        self.assertIn("outside this MCP server", st["running"][0]["started_by"])
        res, err = self.call("strata_start", {})
        self.assertIn("started outside this MCP server", res["summary"])
        res, err = self.call("strata_stop", {})
        self.assertFalse(err, res)
        self.assertIn("only its model was unloaded", res["summary"])
        time.sleep(0.5)
        self.assertIsNone(p.poll())                      # the server itself was not touched

    def test_never_kills_an_unrelated_process(self):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.extra.append(other)
        # a stale record: this process id, but another start time (a reused id)
        self.strata.save_state("server", {"pid": other.pid, "ident": "linux:1",
                                          "port": free_port(), "model": "q2_0"})
        res, _ = self.call("strata_stop", {})
        self.assertEqual(res["summary"], "Strata is not running")
        self.assertFalse(M.proc_terminate(other.pid, "linux:1"))
        time.sleep(0.3)
        self.assertIsNone(other.poll())

    def test_status_sees_other_programs_on_the_port(self):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def log_message(self, *a):
                pass
        httpd = HTTPServer(("127.0.0.1", 0), H)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            self.write_config("q2_0", port=port)
            st, _ = self.call("strata_status", {"hardware": False})
            self.assertEqual(st["running"], [])
            self.assertEqual(st["ports_used_by_other_programs"][0]["port"], port)
            res, err = self.call("strata_start", {})
            self.assertTrue(err)
            self.assertIn("used by another program", res["error"])
        finally:
            httpd.shutdown()
            httpd.server_close()


# ------------------------------------------------------------------------------------------------ helpers


if __name__ == "__main__":
    unittest.main()
