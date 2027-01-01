# Optional GPU split

Read this only after the user has agreed to use the GPU and the CPU engine is correct. The figures come from one host with four Xeon sockets (88 cores, about 445 GB/s of reads), a 24 GB GPU reading at about 1,000 GB/s and a PCIe link moving about 6 GB/s. Measure all three rates on the target first. If other people use the GPU, check its free memory and leave their processes alone.

| Tokens/s | CPU | CPU and GPU |
|---|---:|---:|
| Greedy | 20.0 | 54.7 |
| Speculative | 34.2 | 83.4 |
| Prefill | 94 | 204 |

## Split by memory, not by layer count

- **GPU:** all dense weights, about 16.4 GB, which are read in full on every pass. These are the projections, shared and dense FFNs, routers and vocabulary. Keep GDP state and KV there too. This took about 18 GB at a context of 4,096 and 23 GB at 131,072. Smaller GPUs were not tried.
- **CPU:** the routed experts, about 122 GB, from RAM. Do not stream them to the GPU. The ten experts of one layer would take about 10 ms over that link, while a whole greedy pass takes 18 ms.

## Run both sides of a layer together

1. The GPU computes the router and the latent projection first and writes both to pinned host memory.
2. The CPU selects and runs the experts while the GPU runs the mixer and the shared FFN.
3. The GPU takes the quantized expert sum, expands it and adds it. About 10 KB crosses the link per position and layer.

This overlap is what makes the split pay. Starting the experts only after the mixer cost 27% of prefill speed, 22% of speculative and 13% of greedy decoding. Synchronize with flags in pinned memory. Queue GPU work from its own thread, because a full command queue can block the thread that has to release it.

## Then follow the critical path

- Trace both sides at width one and at the mean verification width. Speeding up the side that is not limiting changes nothing.
- Let the CPU compute a fixed share of dense rows whenever it would wait, such as 30% of the vocabulary and 25% of the GDP projections in layers without experts. Copy the activation codes once per socket, then once per core. Tune the shares again for another core count.
- Read dense matrices in full. Skipping zero inputs was slower on the GPU than reading everything.
- For long contexts spread index scoring over the whole GPU and pack the selected KV entries without changing their reduction lanes.
- Tune the draft stopping rule again, since the cost of each extra row changes.

## Keep the result exact

- Reproduce the CPU oracle's integer sums, rounding, elementary functions and order of additions. Compare with the oracle fixtures, then with the CPU engine over thousands of positions in mixed widths, including all state. Divide rows between CPU and GPU at random in one test.
- Stop on every failed kernel launch. Ignored launch errors once gave wrong results at widths six to eight only.
- Allocate and touch all buffers before decoding starts. Otherwise the first pass can take over ten times longer.
