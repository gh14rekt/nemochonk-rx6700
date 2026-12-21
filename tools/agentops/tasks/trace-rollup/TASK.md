# Repair the multi-GPU inference trace rollup

A collector migrated from serial runs to hedged requests and distributed span
exports. Its utilization and retry charges no longer reconcile. Fix `solve(request)`;
only `app.py`, `collector.py` and `timeline.py` may change. See `examples.json`.

Input has four required fields. All intervals are half-open, in integer ticks.

* `window`: `[lo, hi]` in coordinator time, lo < hi. `offsets`: object mapping
  host names to signed integers. A timestamp `[host, tick]` means tick **plus**
  that host's offset. Hosts must be known.
* `attempts`: list of `[request_id, attempt_no, start, stop, status]`. Start and
  stop are coordinator integers, start <= stop. Attempt numbers are nonnegative
  integers unique per request. Status is `ok`, `error` or `open`; only for `open`,
  stop must instead be null. The winner per request is the `ok` attempt with
  smallest (stop, attempt_no), even outside the window. All others are waste.
* `spans`: unordered list of `[request_id, attempt_no, span_id, gpu, phase, begin, end]`.
  The attempt must exist. Phase is `prefill`, `decode` or `transfer`. Begin and
  end are timestamps, either (not both) possibly null. Merge all reports with
  the same (request_id, attempt_no, span_id): GPU, phase and each supplied
  normalized endpoint must agree. Replays are harmless. If still missing, use
  attempt start for begin and attempt stop for end (window hi for open). Reject
  reversed **explicit** endpoint pairs after merging. Intersect with the attempt
  lifetime and window; discard empty intersections, not entire attempts.

Names and IDs (including GPU) are nonempty strings. Booleans and floats are not
integers. Raise `ValueError` for any violation, even outside the window or in a
replay. Require the listed array shapes; ignore extra top-level fields. Empty
collections are valid. Times can be huge: don't iterate over ticks.

Return exactly these fields (durations are integers):

* `winners`: every request ID mapped to winning number or null.
* `partial`: count merged spans missing an endpoint before filling, even if discarded.
* `load`: list indexed by number of simultaneously busy **distinct GPUs**, giving
  wall time at each load, from 0 through peak inclusive (include zero buckets).
* `gpu`: object keyed by GPU, only those with positive busy time. Each value has
  `busy` (union duration), `overlap` (time with at least two merged spans, counted
  once), and `charge` with all four keys `decode`, `prefill`, `transfer`, `waste`.
  At each busy instant assign exactly one charge on that GPU: among active winning
  spans prefer decode, then prefill, then transfer. If none are winners, charge waste.

Run the visible tests and use `check` for independent verification.
