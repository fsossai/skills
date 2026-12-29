# Failed experiments and diagnostics

Treat these as reasons to change the order of experiments. Revisit a hardware-specific loss when there is evidence the limiting resource changed. The figures below describe separate measurements on individual hosts and workloads.

## Memory and kernels

| Tempting experiment or symptom | Observed failure and what to try first |
|---|---|
| Tune the largest file section first | Only ten of 512 expert slices run per MoE layer. GDP projections alone stream about 8 GB. Rank phases by active bytes and exposed time |
| Entropy-code Q8_0 | Measured entropy was about 7.93 of 8.5 bits per weight. The remaining savings barely paid for decoding. Reuse the compressed blocks across positions |
| Combine IQ signs and magnitudes | A 256 KiB joint table displaced useful L1 data. Tabulating each input under all 128 signs also lost. Keep the 3 KiB split tables or synthesize parity |
| Assume a gather beats scalar loads | On one Cascade Lake setup gathers managed only 28–51 GB/s. Direct small loads, inserts, register parity and narrower integer scale folds helped. Check disassembly for store-forwarding stalls |
| Always use the widest available SIMD | A 512-bit path dropped sustained clocks on one Xeon. Another benefited from 512-bit paired inputs on selected matrices. Compare 256-bit VNNI with wide kernels under all-core load |
| Add the same prefetch to every stream | On Neoverse N1, a streaming hint around 1–1.5 KiB ahead helped IQ2 and hurt Q8. Another Arm sweep from 256 B to 8 KiB found no gain. On Xeon, IQ2 at 16–32 blocks helped, while non-temporal hints on a dense stream halved throughput versus cacheable hints. Sweep off, distance and cache level per format |
| Pack every width and projection | Pair interleaving at width four raised one projection/up phase from 118 to 131 ms but cut FFN down from 27 to 17 ms. Reuse a pack across many rows. Limit pairing to profitable shapes |
| Unroll until the microbenchmark peaks | Twelve-way IQ2 improved an isolated test and lost in the model. Wide batches exceeded L1 and unused generic tail paths caused stack spills. Specialize actual shapes and block the common widths |
| Predict dead FFN neurons from sketches or partial rows | Most outputs are near the cutoff. Even expensive sketches could not safely exclude rows. Router screening had under 1% potential. Scan for proven zero rows and exploit exact zero down inputs |
| Store sparse columns in natural order | Prefetch filled the holes. Small-window shuffles still overfetched. Measure physical traffic and try a coprime permutation over a whole tile |
| Skip nearly closed recurrent gates | Only about 0.2% were below 0.001 in one sample and a small gate still changes state. Keep all updates |

## Scheduling

| Trap | Evidence and response |
|---|---|
| Use every logical CPU | A dual-socket sweep lost about 16% greedy throughput at full SMT. On Arm, adding cores improved prompt processing and slowed decode. Sweep both modes independently |
| Divide every small vector across the pool | Dirty scale and correction lines migrated between sockets. Use one owner per token or aligned private metadata |
| Assign whole experts to sockets | Route skew idles memory channels. Split each expert's rows and confirm balanced local reads |
| Smaller jobs always balance better | Four-row tiles raised one Xeon run's L2 fills from about 21 to 26 GB/token versus 24 rows. Arm workers prefetched 5–12% duplicate bytes. Increase contiguous runs |
| Give expert jobs the same fixed shares as dense rows | Irregular grouping left stragglers. Dynamic expert queues worked better. Finer expert splits, splitting heads, guided tiny chunks, prefetch by waiting workers and a fully barrier-free schedule gave little or no benefit |
| Reserve workers for every overlap phase | Overlapping down with output and residuals improved batched throughput and slowed greedy. Tune width one independently. Do not overlap the shared expert with its producer |
| Believe high cache refill counts prove peak DRAM | One controller event counted even at idle. Use controls, local matched reads and independent timing |

## Speculation and correctness

- **Expensive second drafter.** A separately quantized whole-model drafter agreed around 91% at four bits and was still too slow. A learned linear correction moved first-token hits from 71.0% to 71.1%. Alternative hidden normalizations failed to improve later guesses. Start with native MTP.
- **Fixed maximum depth.** Seven guesses produced 10 matches out of 127 on one short stretch, versus 11 out of 33 adaptively. A short chat fell to 0.93× greedy. Charge rejected work and retain a zero-draft path.
- **Overfit stopping.** A cost-calibrated policy can adapt across prose and code. Extra features such as recent hits, runner-up logits and n-grams failed to improve unseen text in another trial. Retain the simple threshold when tied.
- **Always branch or never branch.** A second guess alone had an estimated gain of at most 2% in one workload. A tree configuration with improved draft retrieval gained about 14% on six chats combined on another machine. One chat saved no passes and slowed down. Ablate retrieval, copying and branches separately.
- **Trust short repeats or a hard ID cutoff.** Copying without MTP agreement slowed one prompt by 9%. IDs beyond 65,535 accounted for 5–15% of ordinary tokens in some samples. Add recent and rare candidates. Keep the target exhaustive.
- **Validate only short text or final IDs.** A drafted EOS bug survived 100-token truncation tests. Shared wrong token IDs hid the numeric splitting bug. Matching greedy text missed differences in losing logits. Check complete answers, independent text fixtures, state after rejection and the sparse transition.
- **Trust real-number identities in FP32.** Moving a norm scale past activation quantization, replacing ordered GDP updates by a Gram-matrix expansion, or changing reduction lanes can alter rounding. Treat every such rewrite as unproven. Preserve the baseline order when exact equivalence cannot be established.
