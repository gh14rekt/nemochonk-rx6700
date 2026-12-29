# Serial and concurrent Nano on X99 · 2026-12-29

[Overview and HTTP latency](NANO-PERFORMANCE.md) · [Scheduling and cached prompts](LANES.md)

## Reading the comparison

Each arrow gives `780ba17` → `3e29d2c`. PP is aggregate processing of new prompt tokens. TD is aggregate generation. Both are in tokens per second. Input and output lengths are per request. The last column times the group from its active input and output phases at 4,096 output tokens.

| Input | Jobs | New groups | PP | TD 128 | TD 512 | TD 1,024 | TD 4,096 | Time for 4,096 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 1 | 1,636 → 1,631 | 86.2 → 86.0 | 82.2 → 82.1 | 81.5 → 81.3 | 78.8 → 78.7 | 52.6 → 52.7 |
| 1,024 | 2 | 2 | 1,633 → 1,646 | 82.4 → 98.2 | 80.1 → 98.1 | 79.6 → 98.1 | 75.8 → 95.9 | 109.4 → 86.7 |
| 1,024 | 4 | 4 | 1,634 → 1,654 | 80.5 → 180.4 | 78.3 → 180.1 | 78.6 → 179.7 | 74.9 → 176.0 | 221.1 → 95.6 |
| 1,024 | 6 | 6 | 1,632 → 1,656 | 81.8 → 251.1 | 79.0 → 250.2 | 79.5 → 249.5 | 75.1 → 242.5 | 331.0 → 105.0 |
| 4,096 | 1 | 1 | 1,891 → 1,889 | 79.1 → 78.9 | 82.0 → 81.8 | 66.2 → 83.1 | 73.0 → 76.4 | 58.3 → 55.8 |
| 4,096 | 2 | 2 | 1,881 → 1,879 | 80.8 → 86.7 | 80.8 → 93.0 | 71.0 → 94.1 | 74.1 → 94.2 | 114.9 → 91.3 |
| 4,096 | 4 | 4 | 1,877 → 1,215 | 77.8 → 174.7 | 80.7 → 174.7 | 74.3 → 174.7 | 74.3 → 173.2 | 229.3 → 108.1 |
| 4,096 | 6 | 6 | 1,876 → 1,881 | 79.7 → 240.0 | 79.9 → 240.1 | 75.1 → 240.1 | 75.2 → 239.2 | 339.9 → 115.8 |
| 16,384 | 1 | 1 | 2,193 → 2,191 | 83.8 → 83.6 | 78.3 → 78.1 | 76.6 → 76.4 | 79.9 → 79.7 | 58.7 → 58.8 |
| 16,384 | 2 | 2 | 2,193 → 2,019 | 80.2 → 93.4 | 77.3 → 93.5 | 75.8 → 93.5 | 77.3 → 91.4 | 120.9 → 105.9 |
| 16,384 | 4 | 4 | 2,193 → 2,020 | 79.7 → 171.5 | 76.7 → 171.6 | 75.7 → 171.6 | 76.1 → 171.4 | 245.2 → 128.1 |
| 16,384 | 6 | 6 | 2,193 → 2,020 | 79.8 → 234.4 | 76.7 → 234.7 | 76.3 → 234.7 | 76.5 → 234.5 | 366.1 → 153.5 |
| 32,768 | 1 | 1 | 2,154 → 2,157 | 78.6 → 78.5 | 78.9 → 79.2 | 76.9 → 77.2 | 77.6 → 77.7 | 68.0 → 67.9 |
| 32,768 | 2 | 2 | 2,157 → 1,988 | 75.5 → 92.9 | 76.6 → 92.9 | 75.6 → 93.0 | 78.2 → 93.0 | 135.2 → 121.0 |
| 32,768 | 4 | 4 | 2,159 → 1,988 | 78.2 → 170.3 | 77.5 → 170.2 | 75.5 → 170.1 | 77.4 → 170.1 | 272.5 → 162.3 |
| 32,768 | 6 | 6 / 5+1 | 2,159 → 1,986 / 2,159 → 2,013 | 78.2 → 232.2 | 77.7 → 232.3 | 76.0 → 161.0 | 77.3 → 162.6 | 409.1 → 248.8 |

For six inputs of 32,768, the first PP figure applies through 512 output tokens. The second applies at 1,024 and 4,096. Six short jobs fit together. The long budgets use five jobs and then one. Time includes the sixth prompt and its whole answer. The server may admit fewer jobs at once when requests arrive at different times.

## Hardware and method

- The six RX 6700 cards use the same Nano UD-Q4_K_XL weights and the same Q8_0 draft model. Both processes use NUMA interleave, a 16 GiB RAM cache and the same numeric settings except for the lane count. No graft. The serial build ran first in the main trial.
- All prompts contain synthetic code. The first 1, 2, 4 or 6 tasks in a set are paired across builds. Sampling uses temperature 0.7, top-p 0.95, min-p 0.005 and seeds 144–149. One lane uses the draft model. Multiple lanes use joint rounds of 16 tokens, with independent seeds. Input state resets before each group. Fresh token counters and input hashes are checked on both builds.
- The old build runs the six tasks serially for each input length. A group of size C uses the sum of serial times for the first C tasks. The new build receives an explicit layout of one or more lanes, reads each input and then generates. A lone read has a 16,384-token step and shared reads use 4,096. The native test bypasses HTTP request placement, network and tokenization. Live HTTP can interleave reads and output, reduce the read step to 1,024 or queue a job.
- Read time sums prompt commands. Decode time counts each group interval once. A counter read waits for the last speculative step. Pauses within active phases stay in the results. Setup, warm-up, region allocation, verification and state hashing are excluded. The four output lengths are checkpoints in one continuous answer. Each short checkpoint reuses the same prefill. The 32K case with six short jobs uses a separate run.
- Six jobs of 32,768 + 128 require 198,144 rows with guards and 128-row alignment. At 512 the requirement is 200,448. At 1,024 and 4,096 the six requests would use 203,520 and 221,952 rows, above the 200,704 available.
- Each joint segment must have positive overlap between the first and last sample times of every lane. The test compares token ID digests, stop positions, single-lane draft counts and two state digests where both runs end together. A second calculation also checks the twelve short checkpoints from processing the long six-client case in two waves.

No differences in 208 prefix comparisons. Matching final state pairs at 4,096 tokens reached 52 of 52. There were 0 prefix observations with an early stop.

## Spread across the six serial tasks

The range shows changes across distinct tasks and pauses. The same task at each length supplies the first row in the comparison above. The ranges do not estimate repeated-run uncertainty.

| Input | Pooled PP | PP min–max | Pooled TD | TD min–max | Largest gap (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,632.2 | 1,629.1–1,636.1 | 75.1 | 72.9–78.8 | 615.3 |
| 4,096 | 1,875.5 | 1,870.6–1,891.1 | 75.2 | 73.0–81.8 | 2,694.3 |
| 16,384 | 2,193.5 | 2,192.2–2,195.0 | 76.5 | 73.4–81.5 | 26.0 |
| 32,768 | 2,158.9 | 2,154.2–2,161.0 | 77.3 | 75.7–78.8 | 328.7 |

## Pauses and total times for 4,096-token answers

The gap is the largest interval between adjacent tokens in one lane within a checkpoint segment. This excludes the interval across checkpoint boundaries. The last column divides output tokens by read plus decode time. This is different from the throughput seen by an HTTP client.

| Input | Jobs | Max gap (ms) | Read (s) | Decode (s) | Both (s) | Output per active second |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 21.6 → 21.4 | 0.63 → 0.63 | 51.95 → 52.03 | 52.58 → 52.65 | 77.9 → 77.8 |
| 1,024 | 2 | 21.6 → 27.6 | 1.25 → 1.24 | 108.14 → 85.44 | 109.39 → 86.68 | 74.9 → 94.5 |
| 1,024 | 4 | 23.9 → 42.9 | 2.51 → 2.48 | 218.62 → 93.09 | 221.13 → 95.57 | 74.1 → 171.4 |
| 1,024 | 6 | 615.3 → 48.3 | 3.76 → 3.71 | 327.24 → 101.33 | 331.00 → 105.04 | 74.2 → 234.0 |
| 4,096 | 1 | 2,694.3 → 627.4 | 2.17 → 2.17 | 56.13 → 53.62 | 58.29 → 55.78 | 70.3 → 73.4 |
| 4,096 | 2 | 2,694.3 → 625.5 | 4.36 → 4.36 | 110.57 → 86.93 | 114.93 → 91.29 | 71.3 → 89.7 |
| 4,096 | 4 | 2,694.3 → 737.0 | 8.73 → 13.48 | 220.55 → 94.57 | 229.28 → 108.05 | 71.5 → 151.6 |
| 4,096 | 6 | 2,694.3 → 339.3 | 13.10 → 13.06 | 326.77 → 102.72 | 339.88 → 115.79 | 72.3 → 212.3 |
| 16,384 | 1 | 23.3 → 23.3 | 7.47 → 7.48 | 51.27 → 51.37 | 58.74 → 58.85 | 69.7 → 69.6 |
| 16,384 | 2 | 23.9 → 1,561.2 | 14.94 → 16.23 | 105.98 → 89.65 | 120.93 → 105.89 | 67.7 → 77.4 |
| 16,384 | 4 | 26.0 → 68.2 | 29.88 → 32.45 | 215.28 → 95.61 | 245.16 → 128.06 | 66.8 → 127.9 |
| 16,384 | 6 | 26.0 → 47.8 | 44.82 → 48.67 | 321.30 → 104.82 | 366.12 → 153.50 | 67.1 → 160.1 |
| 32,768 | 1 | 31.0 → 24.2 | 15.21 → 15.19 | 52.78 → 52.72 | 67.99 → 67.91 | 60.2 → 60.3 |
| 32,768 | 2 | 31.0 → 47.5 | 30.39 → 32.97 | 104.76 → 88.04 | 135.15 → 121.01 | 60.6 → 67.7 |
| 32,768 | 4 | 328.7 → 38.1 | 60.72 → 65.92 | 211.79 → 96.35 | 272.51 → 162.27 | 60.1 → 101.0 |
| 32,768 | 6 | 328.7 → 624.1 | 91.07 → 97.65 | 318.07 → 151.10 | 409.14 → 248.75 | 60.1 → 98.8 |

## Reverse-order check at 4,096 input tokens

Trial two ran the new build first. Arrows always go from old to new. Both trials used the same input IDs and seeds. Each gap is the largest within a measured segment, in milliseconds. The main table retains the original trial.

| Output | Jobs | PP 1 | PP 2 | TD 1 | TD 2 | Gap 1 | Gap 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 1,891 → 1,889 | 1,887 → 1,887 | 79.1 → 78.9 | 78.5 → 78.8 | 21.5 → 20.8 | 27.6 → 22.1 |
| 128 | 2 | 1,881 → 1,879 | 1,880 → 1,879 | 80.8 → 86.7 | 81.4 → 95.3 | 60.1 → 282.0 | 27.6 → 27.4 |
| 128 | 4 | 1,877 → 1,215 | 1,876 → 1,880 | 77.8 → 174.7 | 78.1 → 174.4 | 60.1 → 36.6 | 27.6 → 36.8 |
| 128 | 6 | 1,876 → 1,881 | 1,876 → 1,881 | 79.7 → 240.0 | 79.5 → 240.2 | 60.1 → 46.2 | 63.7 → 46.4 |
| 512 | 1 | 1,891 → 1,889 | 1,887 → 1,887 | 82.0 → 81.8 | 81.6 → 81.8 | 25.3 → 30.4 | 29.1 → 27.7 |
| 512 | 2 | 1,881 → 1,879 | 1,880 → 1,879 | 80.8 → 93.0 | 80.8 → 95.2 | 60.1 → 282.0 | 29.1 → 27.4 |
| 512 | 4 | 1,877 → 1,215 | 1,876 → 1,880 | 80.7 → 174.7 | 81.0 → 171.6 | 92.0 → 36.7 | 29.1 → 221.7 |
| 512 | 6 | 1,876 → 1,881 | 1,876 → 1,881 | 79.9 → 240.1 | 80.0 → 240.1 | 92.0 → 46.3 | 63.7 → 47.0 |
| 1024 | 1 | 1,891 → 1,889 | 1,887 → 1,887 | 66.2 → 83.1 | 70.0 → 83.0 | 2,694.3 → 30.4 | 1,700.4 → 27.7 |
| 1024 | 2 | 1,881 → 1,879 | 1,880 → 1,879 | 71.0 → 94.1 | 73.1 → 94.9 | 2,694.3 → 282.0 | 1,700.4 → 42.2 |
| 1024 | 4 | 1,877 → 1,215 | 1,876 → 1,880 | 74.3 → 174.7 | 73.4 → 173.1 | 2,694.3 → 36.9 | 1,700.4 → 221.7 |
| 1024 | 6 | 1,876 → 1,881 | 1,876 → 1,881 | 75.1 → 240.1 | 74.5 → 239.3 | 2,694.3 → 46.3 | 1,700.4 → 106.2 |

## All paired cells from trial one

Six GPUs, each with a power cap of 138 W and 10,224 MiB reported VRAM. Binary prefixes are `c195ec4ddb55` (serial) and `8c72c493da96` (lanes).

### Fixed work in the native engine

64 of 64 paired cells. 208 prefix comparisons, 52 matching final state pairs. 0 discrepancies. Output checkpoints include nested prefixes, and the same serial controls are reused across widths.

PP and TD are aggregate tokens per second. Old runs the selected tasks serially. New runs one group or two consecutive waves as shown. PP completes before TD. The last two columns include both phases. They exclude HTTP and queuing. EOS counts lanes reaching a stop token at or before the checkpoint. The workload continues after it to keep the length fixed.

| Input | Output | Sent | New waves | Pairs | Match | EOS | PP old | PP new | ΔPP | TD old | TD new | ΔTD | Total old | Total new |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 128 | 1 | 1 | 1 | yes | 0 | 1,636.1 | 1,630.7 | -0.3% | 86.2 | 86.0 | -0.2% | 60.6 | 60.5 |
| 1,024 | 128 | 2 | 2 | 1 | yes | 0 | 1,633.1 | 1,645.7 | +0.8% | 82.4 | 98.2 | +19.2% | 58.7 | 66.5 |
| 1,024 | 128 | 4 | 4 | 1 | yes | 0 | 1,633.5 | 1,653.6 | +1.2% | 80.5 | 180.4 | +124.2% | 57.7 | 96.3 |
| 1,024 | 128 | 6 | 6 | 1 | yes | 0 | 1,632.2 | 1,656.1 | +1.5% | 81.8 | 251.1 | +207.1% | 58.4 | 113.5 |
| 1,024 | 512 | 1 | 1 | 1 | yes | 0 | 1,636.1 | 1,630.7 | -0.3% | 82.2 | 82.1 | -0.2% | 74.7 | 74.6 |
| 1,024 | 512 | 2 | 2 | 1 | yes | 0 | 1,633.1 | 1,645.7 | +0.8% | 80.1 | 98.1 | +22.5% | 73.0 | 87.7 |
| 1,024 | 512 | 4 | 4 | 1 | yes | 0 | 1,633.5 | 1,653.6 | +1.2% | 78.3 | 180.1 | +129.9% | 71.5 | 147.9 |
| 1,024 | 512 | 6 | 6 | 1 | yes | 0 | 1,632.2 | 1,656.1 | +1.5% | 79.0 | 250.2 | +216.5% | 72.1 | 192.1 |
| 1,024 | 1,024 | 1 | 1 | 1 | yes | 0 | 1,636.1 | 1,630.7 | -0.3% | 81.5 | 81.3 | -0.3% | 77.6 | 77.4 |
| 1,024 | 1,024 | 2 | 2 | 1 | yes | 0 | 1,633.1 | 1,645.7 | +0.8% | 79.6 | 98.1 | +23.3% | 75.9 | 92.6 |
| 1,024 | 1,024 | 4 | 4 | 1 | yes | 0 | 1,633.5 | 1,653.6 | +1.2% | 78.6 | 179.7 | +128.7% | 75.0 | 162.1 |
| 1,024 | 1,024 | 6 | 6 | 1 | yes | 0 | 1,632.2 | 1,656.1 | +1.5% | 79.5 | 249.5 | +213.9% | 75.8 | 216.9 |
| 1,024 | 4,096 | 1 | 1 | 1 | yes | 0 | 1,636.1 | 1,630.7 | -0.3% | 78.8 | 78.7 | -0.1% | 77.9 | 77.8 |
| 1,024 | 4,096 | 2 | 2 | 1 | yes | 0 | 1,633.1 | 1,645.7 | +0.8% | 75.8 | 95.9 | +26.6% | 74.9 | 94.5 |
| 1,024 | 4,096 | 4 | 4 | 1 | yes | 0 | 1,633.5 | 1,653.6 | +1.2% | 74.9 | 176.0 | +134.8% | 74.1 | 171.4 |
| 1,024 | 4,096 | 6 | 6 | 1 | yes | 0 | 1,632.2 | 1,656.1 | +1.5% | 75.1 | 242.5 | +223.0% | 74.2 | 234.0 |
| 4,096 | 128 | 1 | 1 | 1 | yes | 0 | 1,891.1 | 1,888.6 | -0.1% | 79.1 | 78.9 | -0.3% | 33.8 | 33.8 |
| 4,096 | 128 | 2 | 2 | 1 | yes | 0 | 1,881.0 | 1,878.7 | -0.1% | 80.8 | 86.7 | +7.3% | 34.0 | 35.0 |
| 4,096 | 128 | 4 | 4 | 1 | yes | 0 | 1,877.2 | 1,215.3 | -35.3% | 77.8 | 174.7 | +124.5% | 33.4 | 31.2 |
| 4,096 | 128 | 6 | 6 | 1 | yes | 0 | 1,875.5 | 1,881.4 | +0.3% | 79.7 | 240.0 | +201.2% | 33.8 | 47.2 |
| 4,096 | 512 | 1 | 1 | 1 | yes | 0 | 1,891.1 | 1,888.6 | -0.1% | 82.0 | 81.8 | -0.2% | 60.9 | 60.7 |
| 4,096 | 512 | 2 | 2 | 1 | yes | 0 | 1,881.0 | 1,878.7 | -0.1% | 80.8 | 93.0 | +15.2% | 60.1 | 66.6 |
| 4,096 | 512 | 4 | 4 | 1 | yes | 0 | 1,877.2 | 1,215.3 | -35.3% | 80.7 | 174.7 | +116.5% | 60.0 | 81.3 |
| 4,096 | 512 | 6 | 6 | 1 | yes | 0 | 1,875.5 | 1,881.4 | +0.3% | 79.9 | 240.1 | +200.6% | 59.6 | 118.8 |
| 4,096 | 1,024 | 1 | 1 | 1 | yes | 0 | 1,891.1 | 1,888.6 | -0.1% | 66.2 | 83.1 | +25.4% | 58.1 | 70.6 |
| 4,096 | 1,024 | 2 | 2 | 1 | yes | 0 | 1,881.0 | 1,878.7 | -0.1% | 71.0 | 94.1 | +32.7% | 61.6 | 78.4 |
| 4,096 | 1,024 | 4 | 4 | 1 | yes | 0 | 1,877.2 | 1,215.3 | -35.3% | 74.3 | 174.7 | +135.0% | 64.2 | 110.9 |
| 4,096 | 1,024 | 6 | 6 | 1 | yes | 0 | 1,875.5 | 1,881.4 | +0.3% | 75.1 | 240.1 | +219.8% | 64.7 | 159.0 |
| 4,096 | 4,096 | 1 | 1 | 1 | yes | 0 | 1,891.1 | 1,888.6 | -0.1% | 73.0 | 76.4 | +4.7% | 70.3 | 73.4 |
| 4,096 | 4,096 | 2 | 2 | 1 | yes | 0 | 1,881.0 | 1,878.7 | -0.1% | 74.1 | 94.2 | +27.2% | 71.3 | 89.7 |
| 4,096 | 4,096 | 4 | 4 | 1 | yes | 0 | 1,877.2 | 1,215.3 | -35.3% | 74.3 | 173.2 | +133.2% | 71.5 | 151.6 |
| 4,096 | 4,096 | 6 | 6 | 1 | yes | 0 | 1,875.5 | 1,881.4 | +0.3% | 75.2 | 239.2 | +218.1% | 72.3 | 212.3 |
| 16,384 | 128 | 1 | 1 | 1 | yes | 0 | 2,193.5 | 2,191.3 | -0.1% | 83.8 | 83.6 | -0.1% | 14.2 | 14.2 |
| 16,384 | 128 | 2 | 2 | 1 | yes | 0 | 2,192.9 | 2,018.5 | -8.0% | 80.2 | 93.4 | +16.4% | 14.1 | 13.5 |
| 16,384 | 128 | 4 | 4 | 1 | yes | 0 | 2,193.4 | 2,019.5 | -7.9% | 79.7 | 171.5 | +115.1% | 14.1 | 14.4 |
| 16,384 | 128 | 6 | 6 | 1 | yes | 0 | 2,193.5 | 2,019.7 | -7.9% | 79.8 | 234.4 | +193.8% | 14.1 | 14.8 |
| 16,384 | 512 | 1 | 1 | 1 | yes | 0 | 2,193.5 | 2,191.3 | -0.1% | 78.3 | 78.1 | -0.2% | 36.5 | 36.5 |
| 16,384 | 512 | 2 | 2 | 1 | yes | 0 | 2,192.9 | 2,018.5 | -8.0% | 77.3 | 93.5 | +20.9% | 36.3 | 37.7 |
| 16,384 | 512 | 4 | 4 | 1 | yes | 0 | 2,193.4 | 2,019.5 | -7.9% | 76.7 | 171.6 | +123.9% | 36.2 | 46.1 |
| 16,384 | 512 | 6 | 6 | 1 | yes | 0 | 2,193.5 | 2,019.7 | -7.9% | 76.7 | 234.7 | +206.0% | 36.2 | 49.7 |
| 16,384 | 1,024 | 1 | 1 | 1 | yes | 0 | 2,193.5 | 2,191.3 | -0.1% | 76.6 | 76.4 | -0.2% | 49.1 | 49.0 |
| 16,384 | 1,024 | 2 | 2 | 1 | yes | 0 | 2,192.9 | 2,018.5 | -8.0% | 75.8 | 93.5 | +23.3% | 48.8 | 53.7 |
| 16,384 | 1,024 | 4 | 4 | 1 | yes | 0 | 2,193.4 | 2,019.5 | -7.9% | 75.7 | 171.6 | +126.8% | 48.8 | 72.7 |
| 16,384 | 1,024 | 6 | 6 | 1 | yes | 0 | 2,193.5 | 2,019.7 | -7.9% | 76.3 | 234.7 | +207.6% | 49.0 | 82.1 |
| 16,384 | 4,096 | 1 | 1 | 1 | yes | 0 | 2,193.5 | 2,191.3 | -0.1% | 79.9 | 79.7 | -0.2% | 69.7 | 69.6 |
| 16,384 | 4,096 | 2 | 2 | 1 | yes | 0 | 2,192.9 | 2,018.5 | -8.0% | 77.3 | 91.4 | +18.2% | 67.7 | 77.4 |
| 16,384 | 4,096 | 4 | 4 | 1 | yes | 0 | 2,193.4 | 2,019.5 | -7.9% | 76.1 | 171.4 | +125.2% | 66.8 | 127.9 |
| 16,384 | 4,096 | 6 | 6 | 1 | yes | 0 | 2,193.5 | 2,019.7 | -7.9% | 76.5 | 234.5 | +206.5% | 67.1 | 160.1 |
| 32,768 | 128 | 1 | 1 | 1 | yes | 0 | 2,154.2 | 2,156.8 | +0.1% | 78.6 | 78.5 | -0.1% | 7.6 | 7.6 |
| 32,768 | 128 | 2 | 2 | 1 | yes | 0 | 2,156.5 | 1,987.8 | -7.8% | 75.5 | 92.9 | +23.1% | 7.6 | 7.2 |
| 32,768 | 128 | 4 | 4 | 1 | yes | 0 | 2,158.5 | 1,988.3 | -7.9% | 78.2 | 170.3 | +117.9% | 7.6 | 7.4 |
| 32,768 | 128 | 6 | 6 | 1 | yes | 0 | 2,158.9 | 1,985.9 | -8.0% | 78.2 | 232.2 | +197.0% | 7.6 | 7.5 |
| 32,768 | 512 | 1 | 1 | 1 | yes | 0 | 2,154.2 | 2,156.8 | +0.1% | 78.9 | 79.2 | +0.4% | 23.6 | 23.6 |
| 32,768 | 512 | 2 | 2 | 1 | yes | 0 | 2,156.5 | 1,987.8 | -7.8% | 76.6 | 92.9 | +21.3% | 23.4 | 23.3 |
| 32,768 | 512 | 4 | 4 | 1 | yes | 0 | 2,158.5 | 1,988.3 | -7.9% | 77.5 | 170.2 | +119.6% | 23.5 | 26.3 |
| 32,768 | 512 | 6 | 6 | 1 | yes | 0 | 2,158.9 | 1,985.9 | -8.0% | 77.7 | 232.3 | +198.9% | 23.5 | 27.4 |
| 32,768 | 1,024 | 1 | 1 | 1 | yes | 0 | 2,154.2 | 2,156.8 | +0.1% | 76.9 | 77.2 | +0.4% | 35.9 | 36.0 |
| 32,768 | 1,024 | 2 | 2 | 1 | yes | 0 | 2,156.5 | 1,987.8 | -7.8% | 75.6 | 93.0 | +23.0% | 35.6 | 37.2 |
| 32,768 | 1,024 | 4 | 4 | 1 | yes | 0 | 2,158.5 | 1,988.3 | -7.9% | 75.5 | 170.1 | +125.2% | 35.6 | 45.5 |
| 32,768 | 1,024 | 6 | 5+1 | 1 | yes | 0 | 2,158.9 | 2,013.5 | -6.7% | 76.0 | 161.0 | +111.8% | 35.7 | 45.2 |
| 32,768 | 4,096 | 1 | 1 | 1 | yes | 0 | 2,154.2 | 2,156.8 | +0.1% | 77.6 | 77.7 | +0.1% | 60.2 | 60.3 |
| 32,768 | 4,096 | 2 | 2 | 1 | yes | 0 | 2,156.5 | 1,987.8 | -7.8% | 78.2 | 93.0 | +19.0% | 60.6 | 67.7 |
| 32,768 | 4,096 | 4 | 4 | 1 | yes | 0 | 2,158.5 | 1,988.3 | -7.9% | 77.4 | 170.1 | +119.8% | 60.1 | 101.0 |
| 32,768 | 4,096 | 6 | 5+1 | 1 | yes | 0 | 2,158.9 | 2,013.5 | -6.7% | 77.3 | 162.6 | +110.5% | 60.1 | 98.8 |

One primary trial per cell. Any repeats are reported separately.


## Interleaving two reads of 32,768 tokens each

In this separate experiment the new engine alternates read commands between two fresh inputs. Only the step limit changes. Times start at the first read and include switching lanes. The last column is the longest single command, during which the other lane must wait. It does not measure HTTP latency or writing beside a reader. Rows follow execution order.

| Step | Commands | PP | First input ready (s) | Both ready (s) | Median step (s) | Max step (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 16 | 1,891.6 | 32.526 | 34.646 | 2.078 | 3.623 |
| 8192 | 8 | 2,092.4 | 27.319 | 31.321 | 3.923 | 4.005 |
| 16384 | 4 | 2,154.5 | 22.700 | 30.418 | 7.603 | 7.724 |
| 1024 | 64 | 1,512.6 | 42.631 | 43.327 | 0.678 | 0.699 |
| 4096 | 16 | 1,984.6 | 30.904 | 33.022 | 2.071 | 2.120 |

All 10 sequences of 128 output IDs matched the serial control. Both state digests of each lane were identical across step sizes before and after generation. The service keeps its shared step of 4,096, its busy step of 1,024 and a lone step of 16,384.

For these two reads, moving from 8,192 to 16,384 increased PP by 3.0%. The longest single command went from 4.01 to 7.72 s. A larger read-only step warrants a time-to-first-token test with staggered arrivals before deployment. An active writer would also need a streaming gap check.

## Hardware counters during the main trial

| Build | Samples | Peak on one card (MiB) | Peak total VRAM (GiB) | Minimum available RAM (GiB) | OOM kills |
| --- | ---: | ---: | ---: | ---: | ---: |
| 780ba17 | 158 | 10085.3 | 57.69 | 87.04 | 0 |
| 3e29d2c | 390 | 10110.4 | 57.88 | 81.46 | 0 |

Sampling started partway through the serial trial and continued through the lanes trial. Samples approximately five seconds apart can miss short spikes. The counters cover the whole machine.

Kernel log counts for the two full time windows were 5819 and 7569 corrected PCIe reports, respectively, and 0 and 0 reports in other classes. The windows have different durations. These observations do not establish the cause of the pauses.


## Live HTTP checks after restoring the service

The check received 13 direct streams and 14 through a local forwarding port. All checks use loopback. In the 4,096-token replay, 19/19 streams matched the earlier HTTP control on text deltas, finish reason and output count.

| Jobs | Input | Limit | Fresh | Reused | Outputs | Peak active | Median first text (s) | Wall (s) | Output per s | Max gap (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | – | 64 | 68 | 0 | 128 | 2 | 0.48 | 1.72 | 74.5 | 40.6 |
| 6 | 4096 | 128 | 24576 | 0 | 768 | 6 | 13.14 | 17.89 | 42.9 | 732.5 |
| 6 | 4096 | 128 | 0 | 24576 | 768 | 6 | 1.55 | 5.45 | 141.0 | 173.7 |
| 1 | 4096 | 128 | 0 | 4096 | 128 | 1 | 0.05 | 1.83 | 70.1 | 29.0 |
| 2 | 4096 | 128 | 0 | 8192 | 256 | 2 | 0.19 | 2.84 | 90.2 | 41.5 |
| 4 | 4096 | 128 | 0 | 16384 | 512 | 4 | 0.59 | 3.84 | 133.4 | 61.1 |
| 6 | 32768 | 128 | 196608 | 0 | 768 | 4 | 77.71 | 118.17 | 6.5 | 981.0 |

Input and limit are per request. Other token counts are group totals. Peak active samples include both reading and writing. Wall time runs from the first request until the last stream ends. Its output rate includes queueing and prompt reads. It cannot be equated with native TD. Rows follow execution order.

| Jobs | Input | Fresh | To last start (s) | Fresh per s to start | Shared stream time (s) | P95 gap (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | – | 68 | 0.566 | 120.1 | 0.922 | 28.7 |
| 6 | 4096 | 24576 | 15.079 | 1629.8 | 1.146 | 41.8 |
| 6 | 4096 | 0 | 2.654 | – | 1.113 | 42.3 |
| 1 | 4096 | 0 | 0.052 | – | 1.774 | 20.0 |
| 2 | 4096 | 0 | 0.295 | – | 2.302 | 26.8 |
| 4 | 4096 | 0 | 1.121 | – | 1.793 | 33.2 |
| 6 | 32768 | 196608 | 116.599 | 1686.2 | 0.000 | 42.3 |

Time to last start runs from the first request to the last stream’s first content delta. Fresh tokens divided by it include queueing and concurrent writing. A dash denotes full prompt reuse. Shared time is the intersection of first-to-last content intervals across all streams. For one client this is the stream duration. P95 pools all successive within-stream content gaps in the group.

Six requests of 32,768 + 128 fit under a compact native layout. Live HTTP peaked at four active jobs with no interval of six overlapping output streams. During an in-flight prefill, separate free regions can be too small to hold the next request even with sufficient total space.
