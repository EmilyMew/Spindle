# Streaming expert weights

The optional `expert-cache` feature adds a per-layer slot map and checked
parallel reads to `apxinf-loader`. The model still chooses experts, owns the
weight and scale buffers, and schedules device work. Enabling the feature alone
does not change model selection or inference.

For the DeepSeek V4.1 Flash oQ4e layout, create one
`ExpertSlots::new(384, 40, 24)?` per layer. A six-row verification step can
contain 36 routed IDs. If 12 of 36 distinct experts are resident, one fill
loads the remaining 24. With 25 misses, two fills load 24 and 1. Repeated
IDs share a slot and keep their positions in the returned vector.

## Integration

1. Bind one cache to one immutable checkpoint, layer and set of slot buffers.
   Pass already routed IDs to `ensure`. Use `Phase::Decode` for speculative
   verification, including wide steps. Use `Phase::Prefill` for prompt loading.
2. In the callback, wait for previous device consumers before overwriting
   any slot. Give one component exclusive ownership of writes. Drain any
   outstanding prefetch before transferring that ownership.
3. For each `Fill`, look up the expert's weight and scale extents in the
   validated index. For this layout each expert has three projections with
   two slices each. Build one `ExpertSlice` per extent with the exact target
   length, read-only `MappedFile` shard, offset and expected CRC32. Call `read_checked`
   and propagate its result. It validates the byte ranges before writing,
   then checks and copies slices in the current Rayon pool. CRC32 detects accidental corruption.
4. Submit the returned slot indices in route order. Keep them only until
   the next call on this layer. On error discard all attempted writes.
   Hits stay resident, evicted entries stay invalid, and a retry reloads
   every missing slice. Recreate the cache on buffer replacement or resize.

The eviction score combines recent and sustained use with half-lives of
8 and 64 calls. Each distinct expert receives one observation per call.
A prefill touching more distinct experts than the batch limit contributes
one eighth of an observation. Decode always contributes a full observation.
Ties evict the least recently used unprotected expert. Failed fills count
as access attempts but never publish partial weights.

## Verification

Run the portable tests with

```sh
cargo test --locked -p apxinf-loader --features expert-cache
```

The [integration tests](tests/experts.rs) cover bounded fills, route order,
failure recovery and checked reads from multiple mapped shards. A model runtime
must separately validate its checkpoint layout, device synchronization and
generation outputs.

### Optional GH ranking

`ExpertSlots::with_gh` takes one prefill count per expert, the number of
token positions across passes, and a layer period p of 1 or 3. At local
decode visit t, start with the ordinary score. For the last m (up to 3)
completed use intervals g and current age a, sum p+1−(g−a) where
1 ≤ g−a ≤ p. Add 1.5 times this sum divided by p(m+1), then add
8 times the prefill inclusion frequency times 2^(−t/(8p)).
The first use closes no gap. Keep history across evictions, discard it with
the bank on request reset. Use `prime` separately for preloaded rows.

### CPU replay and optional reuse queries

`ensure_report` uses the same fill callback as `ensure`. For CPU-only
diagnostics, `replay` consumes a fresh primed map and a slice of per-visit
ID vectors. Run each physical layer separately, in visit order. It returns
slot IDs, logical fills and counters without touching weights. Multiply
misses by that layer's packed row size to compute requested bytes.

`with_reuse` installs an optional per-bank predictor. During decode, ask
eligible residents in ascending eviction order whether they are likely to
return in the next d visits of this layer. For n victims, stop at n negative
answers, candidate exhaustion or n + extra queries, whichever comes first.
`None` removes the last bound. Prefer negative answers for eviction, then
unasked candidates, then positive answers, preserving rank within each
group. Do not ask when n is zero. No predictor is installed in the Mini
backend. Only synthetic test code knows future routes. Neither offline
success nor a small query count demonstrates online speed or accuracy.
