# Compressed kernels for one sequence

## Design around a row and a small set of positions

Keep compressed weights resident. For each distinct input, quantize once per required activation format and share across all consumers. Avoid a dequantized matrix or scratch copy of each unpacked row. Keep a simple scalar block decoder for tests. Use real ggml grids from the pinned oracle and preserve applicable license notices when incorporating code or tables.

| Weight | GGUF type | Bytes / values | Activation |
|---|---:|---:|---|
| Q8_0 | 8 | 34 / 32 | Q8_0 |
| IQ2_XXS | 16 | 66 / 256 | Q8_K |
| Q2_K | 10 | 84 / 256 | Q8_K |
| F32 | 0 | 4 / 1 | F32 |

Assert structure sizes and read packed fields safely at unaligned addresses. Match ggml's per-ISA quantizer, scale rounding and integer-to-FP reduction, including zero blocks and the treatment of ties. Test against its CPU functions directly. Preserve the same operation order for each position across all width specializations.

```text
for local output row:
    initialize independent accumulator lanes for each participating position
    for weight block in row order:
        load codes and scales once
        decode one register-sized group at a time
        update all participating positions before discarding that group
        finish integer corrections and scale at the prescribed block boundary
    reduce each position in its fixed lane order and scatter to its own output
```

Specialize B=1 first, then 2–8 including tails. Use the number of positions selecting this expert for routed kernels. Benchmark larger widths only for prefill, copying or trees. Count live scales, pointers, sums and unpack temporaries. Inspect generated code for stack traffic, spills, code size and redundant loads. Block wider batches to fit the actual L1/L2, keeping each token's reductions unchanged.

## Q8_0 dominates active bytes

A block holds a half scale and 32 signed bytes. For activations start from max absolute value divided by 127. Match the oracle's reciprocal, nearest rounding and FP16 scale storage before widening for accumulation. Computing `127/max` versus `1/(max/127)` or rounding the scale before deriving codes can change ties. Use FP32 accumulation with the oracle's lane order.

- With signed dot product use the bytes directly (e.g. Arm SDOT). On unsigned×signed VNNI, use `dot(w xor 0x80, x) − 128 sum(x)` with the correction precomputed once per activation block. Alternatively offset x and subtract `128 sum(w)` shared across positions. Apply correction in integer arithmetic before scaling, preserving per-lane contributions when the oracle scales by lane.
- Use non-saturating 32-bit sums. Without native dot products, widen safely. A naive unsigned×signed saturating pair multiply-add can overflow before widening. Check adversarial inputs and signed minima.
- For B around 4–5 and up, try packing by block as `[block][position][32 bytes]` with nearby arrays of widened scales and corrections. Pack a shared layer input once before distributing rows. This removes many live pointers and scale gathers. Smaller widths can favor direct pointers. On wide VNNI, try interleaving two positions by 32-bit lanes for vocabulary and FFN down, retaining each token's independent reduction.

## IQ2_XXS expert up

Each 1,536-input row has six blocks. One block holds an FP16 scale and eight little-endian 64-bit groups. Each group describes 32 values.

1. Bits 0–31 hold four magnitude indices, eight bits each. Fetch four 8-byte vectors from the 256-entry ggml IQ2_XXS grid. Bits 32–59 contain four 7-bit sign indices. For each index append its parity as bit 7 for even parity. A set bit negates the corresponding magnitude.
2. Keep a 2 KiB aligned magnitude table and a 1 KiB table of 128 eight-byte ±1 sign vectors in L1. Interleave the next group's indices and loads with the current dot. On Arm combine 64-bit loads into NEON vectors, multiply signs and issue SDOT. Try extracting all eight scale nibbles in parallel.
3. On x86 compare scalar 64-bit loads plus vector inserts to gathers. If BMI2 is fast, try PDEP into `0x7f7f7f7f`, compute parity per byte by XOR folds and expand sign masks in registers. Use safe unaligned loads that compile to direct loads. Check for temporary store-to-load forwarding stalls.
4. Apply odd multiplier `2 × high_nibble + 1` to each group's integer dot. Sum groups in int32, then apply the block scales and 1/8 according to the oracle. A four-value dot is bounded by `4 × 43 × 127 = 21,844` for these grid magnitudes and Q8_K codes. Packing those **four-value partials** into signed 16 bits before a paired widening multiply-add can replace slow 32-bit multiplies. Larger partials and scaled results need fresh bounds.

**With AVX-512BW, try unpacking a whole block by table permutes.** Magnitudes take only three values (8, 25, 43), so a grid entry fits 16 bits as eight two-bit codes and all 256 entries fit eight registers.

- Four `vpermi2w` lookups, blended on index bits 6 and 7, expand the 32 indices of a block together. Shifts by 0, 2, 4 and 6 bits split the result into four registers of codes, and a byte shuffle turns codes into magnitudes.
- Repack each row so that every 128-bit lane holds eight indices followed by their eight sign bytes with parity already expanded. This takes 420 bytes per row instead of 396. Reorder each position's activation codes once to match. Apply signs with bit-test masks.
- On one Cascade Lake host without VBMI this beat loading grid entries one by one by 15–24% for one to three positions, with weights streaming from memory. Results stayed bit-identical to ggml. Compare both on the target.

## Q8_K activations and Q2_K expert down

For Q8_K find the first signed extremum of maximum magnitude in 256 entries. For a nonzero block the reference uses `s = −127 / extremum`, rounded codes from `x × s` and FP32 scale `dx = 1/s`. Check the exact rounding operation including any fused bias. Zero the scale, codes and sums for zero blocks. Store signed sums per 16 codes. A nonnegative fast path after the clamped activation can omit the signed-extremum search if it reproduces these values.

A Q2_K block contains 16 scale/min bytes, 64 packed bytes and FP16 `d,dmin`. For group j of 16 values, the low nibble is `a[j]`, the high nibble `m[j]`. The two 128-value panels each contain 32 bytes. For element i within group j use

```text
byte  = packed[32*(j//8) + 16*(j%2) + i]
code  = (byte >> (2*((j%8)//2))) & 3
main  = sum over j,i of a[j] * code * x[16*j+i]
minus = sum over j of m[j] * bsum[j]
block contribution = dx * (d * main - dmin * minus)
```

This specifies the algebra. Reproduce the reference's FP evaluation order. Fold `a × code` into a byte (maximum 45) with a broadcast multiply or shuffle of `[0,a,2a,3a]`. Reuse each bit plane across positions. Reduce the minimum correction early and stream one or two vectors at a time to free registers. Pair corresponding halves of the two panels for wide SIMD. Try block-major packing for grouped widths ≥3 with enough rows to amortize it, e.g. ≥128 rows and 192-row tiles. A 7,168-wide eight-position pack may occupy about 65 KiB. Check L2 and packing costs.

## Remove provably useless reads

After observing bandwidth saturation, measure exact zeros at the FFN down inputs. In short runs 61–68% of dense/shared inputs and about 91% of routed inputs were zero. The following lossless layout saved about 2.2 GB per greedy step on one system.

- Repack down matrices into output-row tiles where a column of codes fills one actual memory transaction. For 64-byte lines use 64 rows for Q8 and 256 for Q2. Preserve all block scales, minima and group identities. Skip code columns only for **exact zero** contributions. Keep affine corrections and the original FP partial-sum order. A stored Q2 code of zero can still have a minimum offset.
- At multiple positions fetch a shared column once for the union of active inputs. Measure that union by group width. For Q8 the row path won above five positions on one CPU. Budget storage before keeping two layouts.
- Measure physical lines fetched per useful line. If hardware prefetch fills the gaps, permute whole lines within the work unit by `physical = (logical × M) mod N`, with M coprime to the line count N. One machine fell from 2.1 to 1.1 fetched lines per used line. Compare against natural order and check TLB and random-read cost.
- Identify provably all-zero up rows at load time using decoded semantics. Retain a live-row bitmap or index map and fill omitted outputs with exact zeros in their original quantization blocks. Test column and row paths bit for bit, including nonzero minimum terms, zero blocks and switches in batch width.
