# Model and state

## Read the preview schema

Parse the little-endian GGUF v3 header, typed key/value entries, vocabulary and tensor directory separately from bulk loading. Use the declared alignment (default 32) to round up the end of the directory. Tensor offsets are relative to that base. Check dimensions, row block divisibility, type, overflow, offsets, bounds, overlap and required names with 64-bit arithmetic. Use the declared tensor extents, since storage length alone can include trailing bytes. The preview has 1,454 tensors and identifies itself as `mistral5`, variant `flash`. Treat these values as cross-checks.

Parse **all** of `mistral5.hybrid_layer_pattern`. Matching `[M*]E?|-` gives the 56 raw blocks. `M` means gated delta product (GDP), `*` means sparse multi-query attention (MQA), and a suffix `E` attaches a mixture of experts (MoE) to that mixer. Attach each standalone `-` dense FFN to the preceding mixer. Keep separate raw indices for mixer and FFN weights.

| Check | Expected layout, zero-based |
|---|---|
| Dense-only raw blocks | 1, 3, 53, 55 → effective layers 0, 1, 50, 51 |
| Trunk | 52 mixers, 40 GDP and 12 MQA. 36 have MoE, 4 dense FFN, 12 no FFN |
| Extra prediction layer | Separate `mtp.*` attention plus MoE, sharing embedding and vocabulary projection with the trunk |
| Dimensions | Width 5,632, three residual streams, vocabulary 262,144, maximum context 1,048,576 |

Cross-check against tensor presence. The mixer pattern is irregular. Deriving it by taking every fourth layer eventually picks the wrong mixer.

## Tokenization is an independent correctness problem

The preview has an empty merge array, GPT-2 byte alphabet and 1,000 reserved IDs. Invert the byte alphabet for regular entries, preserve arbitrary bytes and use token IDs from 1000 onward as BPE ranks. Split with the model's Unicode-aware Tekken rules, merge the lowest-ranked adjacent pair first, and break ties leftmost. Keep explicit control IDs separate from ordinary user text. BOS is 1, EOS is 2, and instruction delimiters are 3 and 4.

Check numeric runs carefully. This preview declares `tekken` but the vocabulary and copy tests favor `tekken-num3` with groups of three from the **right** (`1234567 → 1 | 234 | 567`). Check the intended tokenizer against Mistral's reference and align the oracle's pre-tokenizer explicitly where supported. Preserve a user-specified tokenization contract. Document which rule the comparison uses. Encoding and decoding the same string can round-trip under either split.

There is no embedded chat template here. Distinguish raw continuation, a minimal instruction-delimited fixture and a complete chat protocol. Verify settings, reasoning controls and whitespace against the requested template. For example, a settings block such as `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]` changes the input. Never silently insert one into a fixed-ID benchmark.

## One trunk position

Seed all three FP32 streams with the same dequantized embedding row. For every wide connection, transform the stored logits once. With sigmoid σ, use `r = σ(read)`, `w = 2σ(write)`, `a = 1 − 0.1σ(−retain)`. Read `RMSNorm(Σ r_i S_i, gain)`. Write `S_i ← a_i S_i + w_i update`. RMS epsilon is 1e−5. Match the oracle's accumulation order and contraction at each operation.

1. Read the mixer input. On MoE layers also read the shortcut with its own `moe_sc_read` and `moe_sc_norm` from the **same incoming streams**. Finish or capture both reads before writing any stream.
2. Run GDP or MQA, output-project to width 5,632 and write through the attention connection.
3. If present, read the FFN input from the updated streams. Dense FFN expands to 22,528 and projects back. On MoE layers add shared and routed outputs before a single FFN wide write. Use `A(x) = (16 tanh(max(x, 0)/16))²` between up and down throughout. A hard clamp or SwiGLU changes the model.
4. After the final layer use `output_wide_read` with sigmoid coefficients and `output_norm`. Save this normalized hidden vector for MTP. Apply the separate Q8_0 output matrix. For greedy ties choose the lowest ID.

### GDP

Project Q, K, V, gate, decay and beta. Each of 40 heads has Q[128], three K[128], three V[64], gate[64], one decay, three betas and a 64×128 FP32 state. In the source, K/V/beta updates are contiguous within each head.

Apply causal four-tap depthwise convolution to Q/K/V, then SiLU. Save the last three **raw projected inputs**, initially zero. L2-normalize Q and each K with sum-of-squares epsilon 1e−6, using the oracle's scaling sequence. For each head, with `t = decay_projection + dt_bias`, execute the following operations in order.

```text
g = exp(max(-20, -exp(a_log) * softplus(t)))
for each value channel c:
    row = g * previous_state[c]
    for j in 0, 1, 2:
        delta = sigmoid(beta[j]) * (v[j,c] - dot(row, k[j]))
        row += delta * k[j]
    state[c] = row
    y[c] = (dot(row, q) / sqrt(128)) * SiLU(gate[c])
head_out = RMSNorm(y, head_slice_of_gdp_o_norm)
```

Concatenate 40 heads into 2,560 channels for the output projection. Keep the three updates sequential, each seeing the previous correction. Apply gating **before** per-head RMSNorm.

### MQA and sparse selection

Project 32 queries and one shared K/V pair of width 256. Use causal attention including self, scaled by 1/16, stable softmax and the oracle's V reduction order. Follow this graph directly without adding rotary transforms by analogy to another model.

Count visible positions per query. At 2,048 or fewer, every key qualifies. Skip all indexer work only when the **whole request** fits. Otherwise cache index keys starting at position zero, including during prefill and MTP repair. Defer index queries, scoring and selection until the 2,049th visible key. A batch may straddle the boundary.

- From normalized mixer input `x`, store `LayerNorm(idx_wk(x))` of width 128. Compute eight 128-wide queries with `idx_wq_b(LayerNorm(x))` and eight weights with `idx_weights(x)`. Use the appropriate affine gains and biases. Match the pinned reference's LayerNorm epsilon explicitly.
- Score each past or current index key `k` by `Σ_h weight[h] max(0, dot(query[h], k)) / 32`. Select the top 2,048 using a bounded heap or partial selection. **Resolve equal scores at the cutoff as the oracle does, not by earlier position.** At b13465 ggml's `top_k` calls `std::partial_sort` without a tie rule, so the heap order of the C++ library decides which one stays. Detect such a tie and only then repeat that exact sort. Restore logical chronological order before attention and preserve reduction lanes if the oracle reduces over a masked sequence.
- Scan keys in contiguous chunks, reuse a key across heads and eligible queries, and parallelize long scans. The selected attention length is capped but index scoring grows with context.

### Latent MoE

The shortcut supplies both a 512-way FP32 router and a 5,632 → 1,536 latent projection. Select ten experts by descending `router_logit + ffn_exp_probs_b` with deterministic ID ties. Weight the selected experts with **unbiased** sigmoid logits, divide by their sum using the oracle's denominator guard and multiply by 3.16. Preserve rounding of that sum.

Each expert maps 1,536 → 7,168 (IQ2_XXS), applies A, then 7,168 → **1,536** (Q2_K). Reduce weighted results in original selection order, RMS-normalize with `moe_up_norm`, then expand once to 5,632. The single shared Q8_0 expert maps 5,632 → 7,168 → 5,632 from the post-mixer FFN input. MTP has its own weights and uses the post-attention input for both branches.
