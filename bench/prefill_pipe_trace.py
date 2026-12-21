#!/usr/bin/env python3
"""Summarize STRATA_PREFILL_PIPE_TRACE host intervals; optionally emit a Perfetto trace.

These are observed host intervals on one shared steady-clock axis, not GPU active
cycles. Existing router/handoff synchronizations include queued GPU work; owner
service includes host grouping. Cross-owner intervals overlap and are NEVER
summed into an elapsed-time claim. Use clean runs, both trace flags absent, for PP.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def parse(lines):
    rows = []
    for line in lines:
        m = re.search(r"PFTRACE (span|chunk|route|mmq) (.*)", line)
        if not m:
            continue
        row = {"kind": m[1]}
        for k, v in re.findall(r"(\w+)=([^\s]+)", m[2]):
            try:
                row[k] = int(v)
            except ValueError:
                row[k] = v
        rows.append(row)
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["request"]].append(row)
    out = []
    for request, records in sorted(grouped.items()):
        request_span = next((r for r in records if r["kind"] == "span" and r["name"] == "request"), None)
        if request_span is None:
            continue
        start, end = request_span["start_us"], request_span["end_us"]
        owners = defaultdict(list)
        for r in records:
            if r is not request_span:
                owners[(r["device"], r["lb"], r["le"])].append(r)
        result = {"request": request, "pos": request_span["pos"], "rows": request_span["rows"],
                  "wall_ms": (end-start)/1000, "owners": [], "routing": [], "mmq_dispatch": []}
        for (device, lb, le), events in sorted(owners.items()):
            chunks = sorted((r for r in events if r["kind"] == "chunk" and r["work_end_us"]), key=lambda r:r["start_us"])
            if not chunks:
                continue
            spans = defaultdict(int)
            for r in events:
                if r["kind"] == "span":
                    spans[r["name"]] += r["end_us"] - r["start_us"]
            service = sum(r["work_end_us"]-r["start_us"] for r in chunks)
            chunk_wall = sum(r["end_us"]-r["start_us"] for r in chunks)
            internal_gaps = sum(max(0,b["start_us"]-a["end_us"]) for a,b in zip(chunks,chunks[1:]))
            result["owners"].append({"device": device, "layers": [lb,le], "chunks": len(chunks),
                "service_host_ms": service/1000, "chunk_wall_ms": chunk_wall/1000,
                "fill_ms": (chunks[0]["start_us"]-start)/1000,
                "after_last_chunk_ms": (end-chunks[-1]["end_us"])/1000,
                "between_chunks_ms": internal_gaps/1000,
                "spans_ms": {k: v/1000 for k,v in sorted(spans.items())}})
        routes = defaultdict(list)
        for r in records:
            if r["kind"] == "route":
                routes[(r["mmq"],r["gu_type"],r["down_type"])].append(r)
        for (mmq,gu,down), rr in sorted(routes.items()):
            sumkeys = ("routes","group_max_rows","padded8","padded32","sorted8","sorted32")
            counts = {k: sum(r[k] for r in rr) for k in sumkeys}
            sort_counts = ({k: sum(r[k] for r in rr) for k in
                ("sort_applied","sort_span","full_groups","tail_experts","sort_tail_kept")}
                if all("sort_applied" in r for r in rr) else None)
            sort_modes = {str(mode): sum(r.get("sort_mode") == mode for r in rr)
                for mode in sorted({r["sort_mode"] for r in rr if "sort_mode" in r})}
            result["routing"].append({"mmq":mmq,"gu_type":gu,"down_type":down,"layer_chunks":len(rr),
                "count_sums":counts,"sort_count_sums":sort_counts,"sort_mode_layer_chunks":sort_modes,
                "max_expert_rows":max(r["max"] for r in rr),
                "estimated_grid_inflation32": counts["padded32"]/max(1,counts["routes"]),
                "estimated_sorted_grid_inflation32":counts["sorted32"]/max(1,counts["routes"])})
        launches = defaultdict(list)
        keynames = ("device","lb","le","backend","type","w_rows","w_cols","I","J","threads","shared_bytes","compact")
        for r in records:
            if r["kind"] == "mmq":
                launches[tuple(r[k] for k in keynames)].append(r)
        for key, rr in sorted(launches.items()):
            counts = {k: sum(r[k] for r in rr) for k in
                ("launches","full_groups","tail_groups","experts","ctas","rectangular_ctas","useful_ctas")}
            result["mmq_dispatch"].append({**dict(zip(keynames,key)),**counts,
                "submitted_grid_inflation":counts["ctas"]/max(1,counts["useful_ctas"])})
        out.append(result)
    return {"scope":"Host pipeline diagnostics, not GPU utilization or clean throughput. Owner intervals overlap.", "requests":out}


def perfetto(rows):
    starts = [r["start_us"] for r in rows if "start_us" in r]
    origin = min(starts,default=0)
    result = []
    for r in rows:
        if r["kind"] in ("route","mmq"):
            continue
        if r["kind"] == "chunk":
            if not r["work_end_us"]:
                continue
            name, end = "owner service", r["work_end_us"]
        else:
            name,end = r["name"],r["end_us"]
        lane = "request" if name == "request" else f'GPU{r["device"]} owner L{r["lb"]}:{r["le"]} host'
        result.append({"name":name,"cat":"prefill_host","ph":"X","pid":r["request"],"tid":lane,
                       "ts":r["start_us"]-origin,"dur":max(0,end-r["start_us"]),
                       "args":{k:v for k,v in r.items() if k not in ("start_us","end_us","kind")}})
    return {"traceEvents":result,"displayTimeUnit":"ms"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs",nargs="+",type=Path)
    ap.add_argument("--json",type=Path)
    ap.add_argument("--trace",type=Path)
    args=ap.parse_args()
    rows=parse(line for p in args.logs for line in p.read_text(errors="replace").splitlines())
    if not rows:
        raise SystemExit("No PFTRACE records. Run one diagnostic arm with STRATA_PREFILL_PIPE_TRACE=1.")
    result=summarize(rows)
    print(json.dumps(result,indent=2))
    if args.json:
        args.json.write_text(json.dumps(result,indent=2)+"\n")
    if args.trace:
        args.trace.write_text(json.dumps(perfetto(rows))+"\n")

if __name__ == "__main__":
    main()
