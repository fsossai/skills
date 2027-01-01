# Find the limiting resource

## Inventory before tuning

On Linux start with the following probes, using available equivalents on other systems.

```sh
uname -m
lscpu
lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
numactl --hardware
grep -E 'MemAvailable|Huge|SwapFree' /proc/meminfo
perf list
```

Check the actual job's cgroup CPU quota, CPU and memory masks, memory limit and node headroom. Inspect `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` and cache `index*/{level,type,size,coherency_line_size,shared_cpu_list}`. Map physical cores, SMT siblings, shared caches, NUMA distances and memory controllers separately. Adjacent CPU numbers can alternate sockets. A shared last-level cache need not imply one memory controller. On heterogeneous systems measure each core class before putting slow cores on a synchronous path.

Check runtime ISA support and OS vector state as well as compiler support. On x86 look for AVX2, F16C, VNNI variants, AVX-512VL/BW and BMI2. On Arm look for NEON, dot product, i8mm and SVE/SVE2 including actual vector length. Inspect disassembly, clock under all-core load and cache behavior. Dispatch only to paths valid on every assigned core. Keep a portable widening integer path.

## Build a byte budget

For each matrix use `row_bytes = input_width / block_elements × block_bytes`, then multiply by output rows and **active** slices. Count 10/512 of each routed tensor at B=1, one embedding row, one complete output projection and no MTP. Exclude unused index projections at short context. Approximate decimal GB per short step with the original weights are

| Component | GB |
|---|---:|
| GDP projections and convolutions | 8.02 |
| Shared FFNs | 3.09 |
| Routed IQ2_XXS up and Q2_K down | 1.02 + 1.30 |
| Vocabulary | 1.57 |
| MQA projections | 1.21 |
| Four dense FFNs | 1.08 |
| Routers and latent projections | 1.08 |

The huge expert pool accounts for only about 13% of active reads. Start with the dense Q8_0 stream. For a pass with B rows, count shared matrices once ideally, plus each **distinct** active expert per layer. Track extra reads from tiling, draft calls, checkpoints, KV scans and repair separately. Count rejected work.

## Measure three ceilings and choose a direction

1. Sweep pinned physical cores per domain and across domains. Read disjoint cache-line-aligned slices of resident memory well beyond aggregate LLC. Warm pages first, consume every line into a live checksum and time multiple passes. Measure sustainable reads per domain and together. Record a STREAM result separately if available. A mixed read/write triad and theoretical channel rate are different baselines.
2. Replay the actual matrix sizes, placements, routed slices, job order and barriers with bare reads. Use representative route traces. Also time empty dispatch and barriers and compare contiguous versus scattered access. A single giant sequential read hides synchronization, short stripes and NUMA imbalance.
3. Measure each quantized kernel at actual shapes, one core and full team, B=1 and grouped widths. Rotate through more than LLC worth of weights. Report compressed GB/s, cycles/block and rows/s with packing cost. Separate cache-hot arithmetic from cold streaming.

With 180 GB/s matched reads, 18.37 GB takes about 102 ms, or 9.8 greedy tokens/s under this traffic model. Compute `useful GB/s = logical GB per step / step seconds`. If within roughly 5–10% of matched reads, check bytes/token and speculation first. A 27% standalone IQ2 improvement once raised greedy throughput only 1.2% because the kernel touched about 1 GB and already overlapped dense work.

**Repeat the comparison per phase at the verification width.** Once speculation works, take the mean number of target rows per pass. At that width compare each phase with matched reads of its distinct active weights and with its kernel timed alone on weights in memory. Greedy can sit near the ceiling and hide waste in wider passes. On one quad-socket Xeon greedy was within 10% of matched reads, yet at three positions expert up took 18 ms per core against about 6 ms for the reads and 8 ms for the kernel. Workers were writing outputs to large shared arrays. Keeping them in worker-local tiles, together with a faster kernel, cut the phase to 8 ms and the pass from 69 to 61 ms. Speculative decoding gained about 9% and greedy did not change. Either change alone saved only 2–3 ms, so test such fixes together as well as separately.

**Measure prefill on its own.** A wide chunk reads each shared weight once for many positions, so arithmetic limits it sooner than memory does. In single runs on one quad-socket Xeon, using 11 instead of 22 cores per socket cost 40% of prefill speed, 33% of speculative and 22% of greedy decoding, although 12 cores per socket already read memory at 99% of the full rate. Tune kernels at the chunk width, then sweep the chunk size. Report prompt length and prefill tokens/s next to the decode rates.

| Observation | Next experiment |
|---|---|
| Matched reads lag streaming | Check page placement, active channels, tile lengths, queue contention and barrier time |
| Kernels lag matched reads | Inspect assembly for spills, scalarization, gathers and clock drops. Benchmark the offending format and width |
| Kernels look fast but the model lags | Profile phase times, head imbalance, stolen bytes, activation cache-line ownership and synchronization |
| Greedy saturates, verification slows steeply with width | Check accumulator pressure, activation working set and distinct experts. Shorten drafts or block widths |
| Long context alone is slow | Profile all-key index scoring, selection, KV gathers and per-query scratch before changing weight kernels |

Use memory-controller counters when available. Check idle and streaming controls, event units, multiplexing, counter scope and traffic per node. Cache refills include transfers from other caches. Label them explicitly. If counters are unavailable, use matched reads and, on a dedicated host, a temporary competing sequential reader on spare cores. Displacement of comparable bandwidth and recovery after removal support a bandwidth diagnosis.

## Guess where to start from earlier gains

**These figures may not reflect the target machine.** They come from two hosts, a 128-core single-domain Arm server and a dual-socket x86 server, mostly from single runs on a few prompts. Each gain was measured on top of earlier changes, and some fixed problems your engine may not have. Use them only to guess which experiments to run first. Re-measure every item on the target before relying on it. All entries are exact (lossless). For changes that lost speed, see [Failed experiments and diagnostics](traps.md).

| Change | Observed effect | When it applies and what to check |
|---|---|---|
| MTP chain speculation | 1.4–2.2× on chat, up to ~3× on code, lists, counting | Always. Tune the confidence cutoff: 0.2 versus 0.6 alone moved one chat from 8.6 to 12.0 tok/s |
| Tree verification with better draft retrieval | About +14% over a tuned chain on chats; one prompt slightly slower | After the chain is tuned |
| Copying repeats, extrapolating record fields | About 1.6–2× on repetitive text | Repetitive workloads only. Report separately |
| One quantizing worker per short activation | +43% greedy | Several memory domains. Check for a small projection far below its byte rate |
| Skip columns of exactly-zero FFN-down inputs | About 2.2 of 18.4 GB read per greedy step | Check fetched versus used lines first |
| Overlap IQ2 expert up with Q8 projections in two queues | +4–5.5% greedy | IQ2 is compute-bound on the target |
| Cache-line-isolated barriers and queues, 256-bit kernels, fused glue | About +5% combined | Multi-socket. Check the 512-bit clock under all-core load |
| Place hot dense weights first in each domain | About +1.5% | Several memory domains |

## Compare complete runs

- Keep weights resident, reset sequence state and use the same IDs, stopping policy, context and output budget. Warm the selected paths. Interleave repeated paired runs on the same host, one variant at a time. Report median and spread or paired intervals, sample size, and any contention. Disable dumps, counters and profiling for final timings. Profiling barriers can serialize work that normally overlaps.
- Separate cold loading, prefill, time to first token, decode and overall latency. Start decode after the first prediction from prefill. Divide **total subsequent committed outputs by total elapsed decode seconds**. Include drafting, rejected rows, target, synchronization, rollback, repair and output handling consistently. State EOS accounting. A first-token-only request has no decode rate.
- Report passes, target rows/pass, emitted tokens/pass, proposed and matched IDs, selected alternatives, unique experts versus total routes, shortlist fallbacks, draft/verify/repair times and GB per committed token. Aggregate rates as total tokens over total time. Compare with speculation off and the best earlier exact mode.
- Separate tuning from held-out prompts. Include low-acceptance prose, code, structured output, copy/counting, short answers through EOS and contexts crossing 2,048 and reaching tens of thousands where feasible. Report repetition separately. Keep only reproducible end-to-end gains exceeding run noise. Save the tested machine profile and chosen parameters so a different CPU can retune.
