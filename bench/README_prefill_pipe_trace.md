# Ordinary prefill pipeline diagnostics

`STRATA_PREFILL_PIPE_TRACE=1` enables a host timeline for the ordinary layer-split
prefill path. It records existing synchronization, direct-successor waits,
callbacks, chunk service spans and the observed routed expert counts. The flag
adds no HIP event, allocation, copy, kernel launch or stream synchronization.
It does add host timestamps, statistics and stderr output; never use its wall
or throughput numbers as clean performance evidence.

The `PFTRACE` records share one `steady_clock` axis across the stage threads.
Each public `Prefill::run` gets its own request ID, propagated to its successors.
A top-level generation that calls prefill more than once can contain multiple
request IDs. Loop itineraries are outside this diagnostic's request accounting.

- `chunk.start_us .. work_end_us`: host-observed time to the stage's existing
  completion synchronization. Includes host setup, grouping and queued GPU work.
- `successor_wait`: time blocked on the direct next stage's previous chunk.
- `router_sync`: CPU blocking at the existing per-MoE-layer sync. It can include
  previous-layer experts plus the current attention/router; it is not the time
  of the router kernel alone.
- `handoff_sync`: queued tail work plus the existing D2H handoff completion;
  with `STRATA_HANDOFF_PIPE>1`, only work completion is awaited and some copies
  can still be in flight. This is not a PCIe-copy-only timer.
- `tail_sync` and `callback`: the last owner's existing completion wait and
  progress/draft-layer callback respectively.
- `host_group`: post-router-sync host work until routed work is submitted,
  including existing shared-expert deferral, route-table preparation and the
  optional route diagnostic's cost.
- `route`: actual local expert counts and group-width cost estimates. `padded8`
  and `padded32` assume those token tile widths, rather than claiming the runtime
  selected them. `sorted*` is the hypothetical value under a complete row-count
  sort. Numerical admission of a different ordering is a separate gate.

A complementary run with `STRATA_PREFILL_TIMING=1` reports the existing GPU
phase event intervals, now labeled by owner/device/layer range/position. These
intervals include GPU waits for the host, and overlap across owners. Do not sum
them into wall time or treat their fractions as physical GPU utilization.
Hardware idle/occupancy requires a device activity trace/counters.

Read a diagnostic log:

```sh
python3 bench/prefill_pipe_trace.py candidate.log --json owner-summary.json --trace owner-timeline.json
```

The timeline JSON uses Trace Event format and can be opened in Perfetto. The
summary deliberately keeps request elapsed wall time and each owner's service,
backpressure and starvation gaps separate. Clean E2E comparisons should have
both `STRATA_PREFILL_TIMING` and `STRATA_PREFILL_PIPE_TRACE` **absent** from the
environment: the legacy timing flag is enabled even if its value is `0`.

Existing real-input capture is independent:
`STRATA_DUMP_MOE_INPUT=/path` and `STRATA_DUMP_MOE_LAYER=<layer>` write the first
matching chunk as three int64 values `(T,N,K)`, `T*N` FP32 mixed activations,
and `T*K` int32 routed IDs. This capture adds device synchronization; run it
only in a diagnostic arm.
