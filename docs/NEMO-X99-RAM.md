# X99 native RAM cache experiment

This branch is a text-only adaptation of parts of [GCNStrata D9](https://github.com/0FL01/GCNStrata/tree/4a228342/src/nemo) on top of the local RX 6700 port. Use the same HIP build as the Wave32 prefill experiment. This executable is intended for a single trusted owner using the native pipe. No HTTP adapter, credential namespaces, file snapshots, images or OpenCode integration are included. Keep a separate process per trust boundary. The runtime depends on the system `libxxhash.so.0`.

- Select `NEMO_RAM_MIB=2048` with the usual X99 profile including three-token speculation, automatic vocabulary, continuous MTP, six boards and `NEMO_PIPE_TAIL=0`. Zero or unset disables parking. This budget covers cache payloads. Pinned recurrent staging, driver mappings, active state and metadata are additional.
- D9's compressed prefix tree, host-side slabs, verification, eviction and pressure checks remain. Layouts cover the actual device count. Parking issues at most three device transfers concurrently. Restoring is serial. Per-device rows include MTP with its one-position shift on device zero. Recurrent state uses the existing checkpoint positions plus the parked tip.
- The process is ephemeral. Pages are anonymous and may swap. There is no on-disk snapshot API. A new `P` can retrieve the deepest matching prefix from RAM. `R` clears the active state and the RAM cache. `Q` exits. Maintenance occurs on requests.
- After completing `P` and any `C`, send `M` before sampling. The response is `RAM source lcp reused computed save_us restore_us used_bytes evicted expired pressure allocation_failures`. Source is 0 for cold, 1 for active, 2 for RAM. The format is local. Use the client clock for end-to-end time to first token.
- Set `NEMO_STATE_TEST=1` only for lab state comparisons. `D` checks committed model history and KV. `J` checks MTP KV. They incur extra host copies after timing ends.

The existing local protocol and the production D9 service are different. Do not select this build on a shared endpoint. This experiment does not implement batching or simultaneous generation.

One X99 A → B → A → B → A run with a 2048 MiB payload budget reused 16400 and 8208 positions when extending sessions by 16 tokens, then 16416 for an unchanged prompt. Restoring took 100.2, 65.7 and 100.7 ms. Native TTFT including outgoing parking measured 434.8, 265.1 and 193.6 ms. Single-process local timings exclude model loading and external tools. All tested 64-token continuations, per-token MTP counts and both state digests matched active and cold controls.
