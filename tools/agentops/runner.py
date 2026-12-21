"""Guest-only adapter. Its output is data, never a trusted test verdict."""
import json
import sys

sys.path.insert(0, "/work/task")
import app

request = json.load(sys.stdin)
results = []
for case in request["cases"]:
    try:
        results.append({"value": app.solve(case)})
    except Exception as exc:
        results.append({"error": type(exc).__name__})
print(json.dumps({"results": results}, sort_keys=True))
