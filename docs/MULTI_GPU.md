# Four-gfx906 ownership

The selected Qwen4 profile uses four Vega20 GPUs with 16 GiB each, PP4 and all 10,240 experts resident. Configuration, physical owner assignment, tensor formats and actual allocations determine the execution graph; GPU count alone does not.

Native `--layer-split` partitions layer ranges. The supported DFlash text path uses PW0 and the retained MICRO grouping; the old native MTP multi-window scheduler is retired. Pipeline-window count never identified the number of GPU owners. Read the selected configuration rather than copying older Qwen3.8 split boundaries.

Each stage owns its weights, workspaces and recurrent state. Preserve stream/event dependencies and drain outstanding work on success, STOP and exceptional unwind. Nonowning aliases must not free storage or outlive their owners. A speculative window must commit the same accepted token frontier across owners.

All experts resident and actual 350K continuation are product requirements. Allocating context capacity without processing it is not a filled-context test. New placements need their own correctness and measured complete-model evidence.

EP4 GDN/QSA research is preserved in [archive refs and historical evidence](EVIDENCE.md). It has not demonstrated superiority to selected PP4. [Inkling's TP2/DualTP](INKLING.md) is independent.

Use [operations](OPERATIONS.md) for the current hardware lifecycle and [validation](TEST_REQUESTS.md) for relevant checks.
