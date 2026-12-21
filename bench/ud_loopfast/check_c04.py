#!/usr/bin/env python3
"""Evaluate reviewed P0 C04 outputs against the pre-existing frozen 43-case gate."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import typing

FROZEN_SHA = "bdb479e96dd3486956bac16ecc649692f438fd15791ee31601926b8460952cb1"
METHODS = {"strip", "split", "replace", "isdigit", "isascii", "update", "add",
           "append", "match", "fullmatch", "group"}
CALLS = {"all", "ValueError", "int", "set", "range", "sorted", "len"}


def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    assert level == 0
    if name == "re" and not fromlist:
        return re
    if name == "typing" and tuple(fromlist) == ("List",):
        return typing
    raise AssertionError("unreviewed import")


def extract(text):
    assert text.endswith("<|im_end|>")
    body = text[:-len("<|im_end|>")].strip()
    assert body.startswith("```python\n") and body.endswith("```")
    code = body[len("```python\n"):-3].strip() + "\n"
    assert "```" not in code and len(code) < 20000
    tree = ast.parse(code)
    assert len(tree.body) == 3
    imp, typ, fn = tree.body
    assert isinstance(imp, ast.Import) and len(imp.names) == 1
    assert imp.names[0].name == "re" and imp.names[0].asname is None
    assert isinstance(typ, ast.ImportFrom) and typ.module == "typing" and typ.level == 0
    assert len(typ.names) == 1 and typ.names[0].name == "List" and typ.names[0].asname is None
    assert isinstance(fn, ast.FunctionDef) and fn.name == "expand_ranges"
    assert not fn.decorator_list and len(fn.args.args) == 1 and fn.args.args[0].arg == "spec"
    assert ast.unparse(fn.args.args[0].annotation) == "str"
    assert ast.unparse(fn.returns) == "List[int]"
    assert not fn.args.defaults and not fn.args.posonlyargs and not fn.args.kwonlyargs
    assert fn.args.vararg is None and fn.args.kwarg is None
    for node in ast.walk(fn):
        assert not isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                                    ast.With, ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Lambda))
        if isinstance(node, ast.Name):
            assert not node.id.startswith("__")
        if isinstance(node, ast.Attribute):
            assert node.attr in METHODS
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id in CALLS
            else:
                assert isinstance(node.func, ast.Attribute) and node.func.attr in METHODS
    return code, tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-checker", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="00-B3_AL,01-UD_AL,02-UD_SL")
    a = ap.parse_args()
    assert hashlib.sha256(a.frozen_checker.read_bytes()).hexdigest() == FROZEN_SHA
    spec = importlib.util.spec_from_file_location("frozen_c04_gate", a.frozen_checker)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    result = {"frozen_checker_sha256": FROZEN_SHA, "primary_cases": len(gate.CASES),
              "scope": "one coding task, frozen requirement tests; not an AgentOps success score",
              "arms": {}}
    arms = a.arms.split(",")
    assert arms and len(set(arms)) == len(arms)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", arm) for arm in arms)
    for arm in arms:
        path = a.run / arm / "requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        row, = [r for r in rows if r["tag"] == "coding-C04"]
        assert row["finish"] == "stop"
        code, tree = extract(row["text"])
        scope = {"__builtins__": {"__import__": restricted_import, "all": all,
                 "ValueError": ValueError, "int": int, "str": str, "set": set,
                 "range": range, "sorted": sorted, "len": len}}
        exec(compile(tree, arm + "-reviewed-C04.py", "exec"), scope)
        primary = gate.evaluate(scope["expand_ranges"], gate.CASES)
        supplemental = gate.evaluate(scope["expand_ranges"], gate.SUPPLEMENTAL)
        passed = sum(v["pass_check"] for v in primary)
        result["arms"][arm] = {"passed": passed, "total": len(primary),
            "task_success": passed == len(primary), "failures": [v for v in primary if not v["pass_check"]],
            "supplemental": supplemental, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "requests_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "response_wall_ms": row["wall_ms"], "ttft_ms": row["ttft_ms"],
            "tg_ms": row["tg_ms"], "output_tokens": len(row["tokens"]),
            "single_response_wall_ms_if_correct": row["wall_ms"] if passed == len(primary) else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
