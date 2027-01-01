# Independent oracle and regression tests

## Pin a CPU reference

Use llama.cpp b13465 or newer. Record the exact revision, compiler, ISA, math flags, CPU backend, KV types and batching. For example, with a fresh destination in `$LLAMA` and a suitable parallel build count in `$JOBS`, run

```sh
git clone --depth 1 --branch b13465 https://github.com/ggml-org/llama.cpp.git "$LLAMA"
cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$LLAMA/build" --target llama -j "$JOBS"
git -C "$LLAMA" rev-parse HEAD
```

Use the selected revision's headers, model loader and ggml CPU quantization code. Resolve semantic questions against [Mistral's model code at 16916ca](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia). If required network access is unavailable, inform the user and stop.

## Adapt the schema only when needed

b13465 expects `nemochonk`. Merely renaming `mistral5` misinterprets the layer map, residual logits and GDP rows. Keep the adapter test-only and independent of engine math. Prefer a read-only source mapping, a no-allocation GGUF descriptor and `llama_model_init_from_user` with a tensor callback. Point unchanged tensors at their source ranges and provide stable storage for transforms. Keep all backing storage alive. A separate temporary converted GGUF is simpler if scratch space permits. Never overwrite the original or re-quantize tensors.

Build a manifest of destination names, shapes, types and actions. Verify against the chosen loader. For the combined graph use `general.architecture=nemochonk`, the `nemochonk.` metadata prefix, 53 blocks and `nextn_predict_layers=1`. Use the 52 effective layers from [the model map](model.md) followed by a single `*E` MTP block. For a trunk-only fixture omit that block and its next-token metadata.

| Metadata | Value or rule |
|---|---|
| `attention.head_count_kv`, `feed_forward_length`, `expert_feed_forward_length` | Arrays per effective block. Respectively 1 on MQA, 22528 on dense FFN, 7168 on MoE, otherwise 0 |
| `attention.head_count`, key and value lengths | 32, 256, 256. Copy embedding size, context and RMS epsilon. Set the separate indexer LayerNorm epsilon to match the reference configuration |
| `attention.indexer.{head_count,key_length,top_k}` | 8, 128, 2048 |
| `ssm.{conv_kernel,inner_size,state_size,time_step_rank,group_count,decay_min}` | 4, 2560, 128, 40, 40, −20 |
| `hyper_connection.count`, `moe_latent_size` | 3, 1536 |
| `expert_count`, `expert_used_count`, `expert_shared_count` | 512, 10, 1 |
| `expert_weights_scale`, `expert_weights_norm`, `expert_gating_func`, `router_bias_space` | 3.16, true, sigmoid (2 at b13465), logit |

Use effective `blk.i.` prefixes. Preserve suffixes unless stated. Copy unchanged embeddings, output, norms, router, attention and expert matrices. Apply the following transforms once.

| Preview stems | Oracle stems and actions |
|---|---|
| `{attn,ffn}_{read,write,retain}` | `hc_{attn,ffn}_{read,write,mix}`. Apply read and write transforms from the model guide and expand retention to a diagonal 3×3 matrix |
| `output_wide_read`, `moe_sc_read` | `hc_head_read`, `hc_moe_read`, both sigmoid |
| `gdp_{q,k,v,gate,out}` | `attn_{q,k,v,gate,output}`. Permute K and V rows as below |
| `gdp_{decay,beta,a_log,dt_bias,o_norm}` | `ssm_{alpha,beta,a,dt,norm}`. Permute beta, convert a_log to −exp(a_log), use `ssm_dt.bias` |
| `gdp_{q,k,v}_conv` | Concatenate Q, permuted K, permuted V into `ssm_conv1d.weight` with GGUF dimensions [4,28160] |
| `idx_{q_norm,k_norm,wq_b,wk,weights}` | `indexer.{q_norm,k_norm,attn_q_b,attn_k,proj}`, including norm biases |
| `moe_{sc_norm,down_proj,up_proj,up_norm}` | `ffn_{pre_exp_norm,latent_down,latent_up,routed_norm}` |
| `ffn_exp_probs_b` | `exp_probs_b.bias` |
| `mtp.*` | `blk.52.*`, adding `nextn.` to `enorm`, `hnorm`, `eh_proj`, `shared_head_norm`. Apply indexer and MoE renames. No wide shortcut here |

Permute whole encoded rows from [40 heads, 3 updates, channels] to [3 updates, 40 heads, channels]. Channels are 128 for K, 64 for V, 1 for beta. Keep the same permutation for corresponding convolution filters. Copy token metadata. If a loader requires a nonempty merge list, a placeholder may be used **only** in a numeric-ID fixture. Keep it out of all tokenizer checks.

## Capture reproducible evidence

- Force CPU-only execution (`n_gpu_layers=0`), disable extra repacking and flash attention, set matching K/V precision explicitly and submit one position at a time. At b13465 use `load_mtp`, `use_extra_bufts=false`, `LLAMA_FLASH_ATTN_TYPE_DISABLED` and a separate `LLAMA_CONTEXT_TYPE_MTP` context. Check API changes for newer versions.
- **Batching the oracle can change its rounding.** At b13465 a tiled kernel, on by default, takes over K-quant and IQ matrices once eight rows share a matrix or expert. A batch of 40 then no longer matched 40 single positions. If long fixtures need batches, set `GGML_CPU_TILED_MM=0` before the first computation and build with `-DGGML_LLAMAFILE=OFF`, since that option's Q8_0 path starts at two rows (its effect was not measured). With both off, the same batch matched bit for bit on one AVX-512 host. Repeat this check on a short fixture before capturing a long one.
- A minimal `[INST]What is the capital of France?[/INST]` fixture with BOS uses `[1,3,14603,1460,1327,9056,1398,10188,1063,4]`. **Correctness only, not for benchmarking.** Teacher-force the same IDs. Use `cb_eval` for `attn_norm-i`, `l_out-i` and final norm. Account for tensor strides and interleaved stream order. Save every FP32 logit via `llama_get_logits_ith`.
- Enable `llama_set_embeddings_nextn` and copy `llama_get_embeddings_nextn_ith` before buffers are reused. For each adjacent pair, supply the **reference** normalized state at p and ID at p+1 to draft position p using the extended batch state input. Request output logits. The fixture gives ten target rows and nine MTP rows. Compare both hidden vectors and both full heads before enabling draft shortcuts.
- Check finiteness and aim for bit equality on a matched build. Localize the first divergence by position, layer, tensor, then block. Check scale rounding, FMA contraction, reduction trees, order of stream dimensions, K/V precision and GDP transposition. For differing CPU backends report max absolute error, relative L2, cosine, top IDs and margins, and compare oracle variation with batch size. These diagnostics cannot certify exactness. Resolve discrepancies before claiming parity.

## Regression gates for the engine

1. Test both activation quantizers and all dots against the corresponding ggml CPU functions on random data and actual rows. Exercise zeros, opposing equal extrema, rounding boundaries, maximum codes and all 256×128 IQ grid/sign pairs in every code position. Check grouped widths against B=1, including odd tails.
2. Compare token IDs and decoded bytes independently on code, Unicode, whitespace, punctuation, long numbers, control tokens and random alphanumeric keys. Include a prompt asking for an exact copy. Same-ID logits cannot detect a bad tokenizer.
3. Require bit-identical engine results for every supported width, layout, worker count and grouping versus sequential evaluation under the same numerical contract. Compare full logits and state, including all three convolution slots. Force repeated experts across positions and ties. Exercise profiling off as well as on.
4. Construct 2,047/2,048/2,049 visible positions with a known eviction and tied scores. Compare selection with ggml's `top_k` on the same scores. A stable sort can keep other positions when ties straddle the cutoff. Force the skip path versus fully indexed execution below the limit, then cross it with real generation, rejection and a non-contiguous tree path. **Compare at least 4,000 consecutive positions of real text with the oracle.** One engine matched 2,056 positions and still had the wrong tie rule. Its first difference came at position 3,287.
5. Compare greedy and speculative complete answers on held-out prompts. Force all-rejected, partial and full acceptance, zero drafts, first-token EOS, accepted EOS mid-batch, correction EOS, one-token budgets and budget exhaustion. Replace a rejected input after a wide batch and check subsequent logits. Compare repaired MTP KV to teacher-forced replay. Test fresh requests after idle and resumed prefixes. For sampling use identical target RNG state and verify the requested distribution.
