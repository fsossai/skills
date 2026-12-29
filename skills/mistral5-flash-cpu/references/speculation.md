# Lossless multi-token prediction

## Establish one position convention

Let p be the number of inputs already consumed by the target. Tokens `x[0..p-1]` and their states are committed. The last target prediction `x[p]` has already been emitted and is waiting to be consumed. Call it the root. Prefill creates this situation. Stop immediately if the first prediction ends the request.

The MTP cache entry at i uses **normalized target hidden h[i] and embedding of x[i+1]**. At round start the exact draft cache holds entries in `[0,p-1)`. Entry p−1 can now use the root. This one-position lag prevents many off-by-one errors.

- Prefill in causal chunks using verification kernels, committing every prompt input. Retain hidden states for adjacent pairs across chunk boundaries. Compute vocabulary logits only at the final prompt position unless collecting traces or scoring the prompt.
- Run the MTP head with `eh_proj(concat(enorm(embedding), hnorm(hidden)))`, embedding first. Normalize and project into its own MQA, add the attention residual, then use the FFN norm for both routed and shared branches. Add their result to the single residual, apply `shared_head_norm` and use the shared output matrix. Feed the resulting normalized draft hidden and proposed ID into the next call. Keep MTP and target caches separate.
- Start with full draft logits and verify teacher-forced MTP against the oracle. Add cheaper proposals only after this works. Keep the pool active across sequential drafts.

## Verify and commit a chain

For d proposals use B = d+1 target rows. Keep the in-place B=1 path when speculation is disabled or uneconomic. Limit depth by remaining output and context capacity, including the final prediction. Stop proposing at EOS. A final EOS can be decided by the preceding target row without evaluating a continuation after it.

```text
inputs = [root, guess1, ..., guessD]
rows = target_pass(inputs, prefix_state)   # full target logits per row
for j in 0..d:
    y = ordinary_target_decision(rows[j], committed_output_history)
    emit y exactly once
    keep = j + 1                          # inputs consumed through row j
    if EOS(y) or budget exhausted: stop generation
    if j == d or y != inputs[j+1]: break
commit target checkpoint after keep inputs
if continuing: repair draft prefix and use y as the next root
```

Advance only along matching predictions. On mismatch the last emission is the correction. When all guesses match it is the bonus. Never emit a bonus after EOS. Ensure cleanup and state commitment still run on terminal exits. For example, for inputs [R,A,B,C] and predictions [A,X,…] with X ≠ B, emit A,X and keep state after R,A. X remains unconsumed. No state derived from B or C is visible.

Use shared-weight projections across positions. Run each GDP head in logical order. Target attention and sparse selection include the committed prefix, ancestors and self only. Fully score the **262,144-ID target vocabulary for each row**, independent of any draft filter. Compute target decisions with normal tie, constraint and stop rules.

For sampling, consume the ordinary full-target sampler in logical output order, accepting only equality with that draw. Advance penalties, grammar and RNG only for committed emissions. Keep draft randomness separate. If the baseline already supports counter-based Gumbel-max, sharing per-(seed, logical draw, ID) bonuses between proposal and target may improve agreement. Apply target filters and temperature exactly. Changing a user's seeded sampling sequence or discarding a probability tail is outside the exact contract.

## Make rollback cheap

- Begin with one base checkpoint and one per input row. Each must include all 40 GDP layers, all three raw convolution histories and the ring position. The FP32 state alone is `40 × 40 × 64 × 128 × 4` bytes (50 MiB), plus `40 × 3 × 28160 × 4` bytes of history, about 63 MiB total per checkpoint. Reserve memory before setting width.
- Write directly into the child slot and swap the selected slot into the base. For linear KV, rewind the logical length to p+keep and overwrite tentative entries before reuse. Include index keys. Keep the corresponding verified hidden state. For cold checkpoints, benchmark aligned non-temporal stores with the required fence before publication or dependent access. Avoid bypassing cache for data about to be read again.
- If checkpoint writes dominate on chains, persist the always-kept state after the root. Advance a local working state and log exact decay, three key vectors and three delta vectors per head for later rows. Replay only the accepted updates in order while hot before the next use, including before snapshots. Keep enough raw convolution history to restore any prefix. Verify identical floating-point replay before adopting it.
- For a normal round the first MTP entry at p−1 already has exact inputs. After keeping k inputs, rebuild only entries p through p+k−2 from verified hidden states and their actual following IDs. Batch `enorm, hnorm → eh_proj → attn_norm → K,V` plus index-key projection and normalization if needed. Skip query, attention, MoE and vocabulary. Discard later draft entries. The new target length is p+k and draft length p+k−1. If no initial MTP call ran, also build any missing pair before resuming. Dropping the first guess after running that call still leaves its correct KV entry.

## Reduce proposal cost

1. Score draft IDs 0–16,383 plus deduplicated uncommon IDs in the last 256 positions. Compute per-worker max, ID and exponential sum. Merge by rescaling each sum to the global maximum. A top probability below about 0.25 is a starting trigger to score the remaining vocabulary. Merge the pure prefix summary with the disjoint rest to avoid double-counting recent IDs.
2. Shortlist confidence can be high while missing rare tokens. Compare full draft scans. A one-bit sign index over uncommon rows can rank candidates cheaply. Rescore one winner per 64-ID group using original weights and deduplicate. Try a subset of dimensions for draft retrieval. Ignore stale unscored logits. Measure recall, cost and committed output across languages and code.
3. When a suffix of roughly eight tokens repeats and the first MTP guess agrees with the continuation, try copying further IDs directly. For repeated records, test three consistent examples with literal fields and constant-stride single-token integers, preserving padding and checking vocabulary membership. Every copied or extrapolated proposal goes through ordinary target verification.

## Price depth by additional emissions

Measure fixed depths 0, 1, 2, 3, 5, 7 and fill in gaps around crossovers. Measure marginal draft, verification and repair cost at each width. Count distinct experts. First extra rows can incur checkpoint overhead, later ones may share experts, and large widths can spill. Start with a cap of seven guesses and sweep cumulative confidence cutoffs around 0.3–0.7.

Let R be recent committed tokens/second and q the estimated probability that the **whole proposed prefix** will match. Away from termination, expected emissions are approximately `1 + Σ q_j`. Keep an extra row when its expected incremental emissions exceed `R × extra seconds`. At 10 tokens/s an extra 20 ms must buy more than 0.2 token on average.

- Start with the product of conditional confidences. Calibrate on actual prefix matches, including misses caused by earlier rejection. Try a discounted ratio of observed prefix hits to summed predicted probabilities, with smoothing and bounds. Track R as discounted total emissions divided by discounted total time.
- Before another draft, estimate next q and charge its full incremental time. After a draft has already been made, compare its q with the remaining verification and repair cost alone. Drop a losing tail before verification. With zero guesses left, use B=1.
- Count a dropped tail as a prefix hit only if every kept guess matched and the final target prediction equals that tail. This gives feedback even after dropping the first guess. Avoid learning from unreachable later logits. Compare this policy to a simple threshold on unseen prompts.

## Add branches only when they pay

Rank alternatives from already computed draft logits by parent path probability times conditional probability. Start with a main chain plus cheap side leaves. Try a total cap of 8–12 rows including root and a side threshold near 0.18. Extra leaves require no new draft call but cost verification, checkpoint space and possibly new experts. If expanding another parent, restore its draft KV path and normalized state first.

Store token, parent, depth and logical path for every node in parent-first order. Physical row number is independent of logical position. Read GDP and convolution state from the parent and write a private child checkpoint. Map the suffix of each attention query, including index scoring, through its path. Reserve KV scratch for siblings even near the context limit. Verify all rows. Follow the unique child matching each target choice until a miss, leaf, EOS or budget stop. Swap in the selected checkpoint, compact just that path's KV and index keys in logical order without clobbering later sources, then repair MTP from that path's verified pairs. Measure against the best chain on the same inputs.
