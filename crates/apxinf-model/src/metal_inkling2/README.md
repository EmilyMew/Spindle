# Inkling-2 on Apple Metal

## Mini Base with cached experts

**Experimental.** A single Mini Base request completed prefill and greedy
decode on Apple Metal. Independent numerical parity and performance
validation remain open. Select `mini-cached` explicitly.
The default Mini path remains resident. This variant targets the original
`thinkingmachines/Inkling-2-Mini-Base` single shard
`model-00001-of-00001.safetensors` on Metal device 0. Keep the file immutable
while open. Header inspection checks geometry, packed projections, global scales,
fixed tensor schema and contiguous byte coverage. It does not verify payloads.

Use one text request at a time, prefill up to 2,048 tokens and decode one
token at a time. The example defaults to 128 input tokens and emits up to
25 greedy tokens. Leave dense, head and KV quantization overrides unset.
Batching, compiled blocks, vision and speculative decode are outside this path.

[Mini disk prefix reuse](MINI_PREFIX.md) is experimental and disabled by
default. It saves full KV pages and convolution histories across requests
and resumes from the longest compatible page chain. Its directory and
capacity are independent of the resident prefix cache and expert banks.

### Model and cache

* The 24 physical layers own 24 independent banks. The 48 visits keep separate
  KV and convolution state. Middle layers 6 through 17 reuse the same expert
  bank across all three passes. There are 20 NVFP4 and four MXFP8 layers.
* `APXINF_INKLING2_SLOTS=48,16,16` sets per-layer capacities for the loop,
  remaining NVFP4 layers and MXFP8 tail respectively. Each accepts 8 through
  128 slots. The default reserves 3,678,732,288 logical bytes for expert planes.
  The fixed text tensors occupy 3,218,914,464 file bytes. Their sum is about
  6.42 GiB. The loader skips 636,512,256 file bytes of vision tensors.
* Set `APXINF_INKLING2_LAYER_SLOTS=open` for the experimental 518-slot layout
  (2,544,058,368 bytes), or provide 24 comma-separated counts in physical
  order, each 8 through 128. This overrides the three groups.
  `APXINF_INKLING2_BUDGET_BYTES` optionally bounds the expert planes plus
  the larger of a 3,897,893,888-byte research reserve and fixed tensor bytes
  after sanitization. The named layout caps this at 6 GiB even if unset.
  Header inspection uses the reserve. Loading checks again before allocating
  planes. This logical charge is neither checkpoint size nor process memory.
* For a single load-time limit, set `APXINF_INKLING2_MAX_RESIDENT=8g`.
  Leave `APXINF_INKLING2_SLOTS`, `APXINF_INKLING2_LAYER_SLOTS` and
  `APXINF_INKLING2_BUDGET_BYTES` unset. Conflicting settings fail at inspection
  and load. With no new limit, existing grouped, explicit and open plans
  retain their behavior. The seed, ranking and kernel choices are independent.
  Supply positive integer bytes or a binary K/M/G or KiB/MiB/GiB suffix,
  case insensitive. For example, 8192m and 8g give the same plan.
  Ambiguous decimal units (GB), fractions and overflow are rejected.
  Use `--inspect` on the cached example to see the plan before loading.

  The limit covers fixed logical weights and expert planes. It does not cap
  KV, temporary buffers, MLX allocations, file cache or process RSS. The
  minimum is 4,877,296,640 bytes (eight slots per layer). Grow each layer
  from eight toward the open profile, then from open toward 128. Within
  each stage sort the j-th added slot by j / slots to add in its layer,
  breaking ties by increasing layer index. Charge 4,478,976 bytes per slot
  in layers 0–19 and 8,211,456 in layers 20–23. Stop at the first slot
  that does not fit. At 6g this reproduces open, at 8g it provides 936
  slots (8,586,635,264 total logical bytes). Larger limits saturate at
  3,072 slots. Loading rechecks the charge against prepared fixed weights
  before creating the banks. Capacity stays fixed until the next load.
* Prefill reads distinct rows per visit into compact arrays. The route sort
  and inverse stay paired. A separate GatherQMM hint guards the middle-layer
  dispatch threshold when compaction changes the rows per expert.
* `APXINF_INKLING2_SEED=cold` starts decode empty by default. `freq8` and
  `freq_cap` copy up to eight or capacity rows from the final prefill visit
  of each layer. Rank by frequency, most recent token and lower ID. A seed
  earns usage history only when requested. On misses, discard low-ranked
  unused seeds before evicting confirmed residents. Protect the whole top-8.
* `APXINF_INKLING2_POLICY=304` keeps the original decayed score.
  Opt in to `gh` for a closed-gap bonus and a fading prompt prior. GH counts
  every prefill pass, even with cold slots. Seeding still uses the last pass
  only. A new request clears all history. No future routes are consulted.
* Each decode visit reads only missing rows, then materializes updates for
  all four planes before publishing owners. `APXINF_INKLING2_FILL=slice`
  (default) applies one functional MLX update per contiguous destination run
  per plane. The experimental `splice` mode concatenates resident and incoming
  slices once per plane when the destinations are fragmented. It keeps the
  original path for a single run. Slot selection and file reads are unchanged.
  Experimental `APXINF_INKLING2_FILL=rows` requires `SEED=cold`. Each
  occupied slot owns four independent immutable arrays. One synchronous
  read batches all missing fields. Validate the complete batch before
  publishing any replacement. Empty slots allocate no weight arrays.
  Decode concatenates exactly eight active rows per field in route order,
  including on all-hit visits. Global scales follow the same order.
  This trades per-visit packing and more allocations for removing updates
  of capacity-sized planes. No in-place writes or precision changes.
  `slot_bytes` reports the logical capacity even when slots are empty.
  Temporary copies, compact prefill buffers, prepared
  tensors, KV, activations and allocator caches can raise the actual peak.
  Seed bytes measure logical copies from prefill, separate from requested file
  bytes. Neither counter measures physical disk traffic. Allocator peak covers
  load and generation. Request timing excludes load and includes seeding.

Set `APXINF_INKLING2_TRACE=1` to collect request-local visit counters.
`mini_cache_visits()` returns execution order, with prefill at step zero.
The example prints visits after generation. Each record measures host gather
time (including route download and waits), not complete GPU execution.
Tracing grows with request length and affects timing. Keep it off for benchmarks.
Hits exclude first seed redemptions. Unused seeds can remain at request end.

### Attention output convolution during decode

Set `APXINF_INKLING2_ATTN_START` before loading `mini-cached`. The default
is `eager`. Inspection and loading reject values outside this table.

| Value | Residual start | History update |
|---|---|---|
| `eager` | Separate convolution and residual | Copy the last three rows of the window |
| `window` (W) | Fused | Return four rows and copy the last three |
| `next` (N) | Fused | Write the three retained rows directly |

Both fused modes consume the same four taps. Given history `[s0, s1, s2]`
and attention output projection `x`, the next FP32 history is `[s1, s2, x]`.
Both preserve BF16 rounding, the FP32 residual and the block boundary
rule. RMS normalization follows the residual in all three modes.

Only single-token decode with batch size one uses these fusions. A
one-token prompt or the last token after a prefix hit still uses prefill.
The choice is independent of `APXINF_INKLING2_MLP_TAIL=fused` and
[`APXINF_INKLING2_SLIDING_KV=split`](SLIDING_KV.md). To compare W and N
with both enabled, change only `APXINF_INKLING2_ATTN_START` between loads.

### Build and check

Run the portable policy and layout tests without an MLX SDK.

```sh
cargo test --locked -p apxinf-loader --features expert-cache
cargo test --locked -p apxinf-model --test inkling2_layout --test inkling2_prefix
```

For device checks use the pinned MLX 0.32.4 C++ SDK and original checkpoint.
Inspection only needs the config and shard. Generation also needs tokenizer.json.

```sh
export MLX_ROOT=/path/to/mlx-0.32.4
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export INKLING2_BASE_DIR=/path/to/Inkling-2-Mini-Base
export CARGO_TARGET_DIR=devlocal/mini-cached/cargo
export APXINF_INKLING2_SLOTS=48,16,16
cargo test --locked -p apxinf-model --test inkling2_layout -- --include-ignored
cargo build --locked --release -p apxinf-model --features mlx --example inkling2_cached
example="$CARGO_TARGET_DIR/release/examples/inkling2_cached"
"$example" --inspect "$INKLING2_BASE_DIR"
for policy in cold freq8 freq_cap
do
  APXINF_INKLING2_SEED="$policy" cargo test --locked --release -p apxinf-model \
    --features mlx --lib mini_cached_matches_eager -- --ignored --test-threads=1 || exit 1
  APXINF_INKLING2_SEED="$policy" "$example" --run "$INKLING2_BASE_DIR" "The first step is" || exit 1
done
```

For the per-layer GH diagnostic, use the same setup and run:

```sh
APXINF_INKLING2_LAYER_SLOTS=open APXINF_INKLING2_SEED=freq_cap \
APXINF_INKLING2_POLICY=gh APXINF_INKLING2_TRACE=1 \
cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_cached_matches_eager -- --ignored --test-threads=1
```

The ignored device test loads resident and cached models sequentially. Allow
memory for the full resident reference. Both run eager with the same synthetic
32- and 64-token inputs and 24 decode steps each. It checks original route IDs,
logit bytes and greedy IDs on all 50 frames. Diagnostic route downloads affect
timing. Use separate example runs for TTFT, first decode interval, decode time
and end-to-end time with identical inputs and output lengths.

The following ignored device checks cover the attention modes. The first
uses synthetic arrays and checks two full history rollovers against eager
convolution. The second needs the original checkpoint and compares all
three modes on the same saved prefixes with one and nine tokens left.
See [sliding K/V checks](SLIDING_KV.md#checks) for the streaming combinations.

```sh
cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_attention_window_matches_eager_and_next -- --ignored --test-threads=1
APXINF_INKLING2_SEED=cold APXINF_INKLING2_POLICY=304 \
APXINF_INKLING2_MLP_TAIL=fused APXINF_INKLING2_SLIDING_KV=split \
  cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_cached_archive_parity -- --ignored --test-threads=1
```

### Timing cached decode

Use the release example above with tracing disabled. Hold the prompt,
checkpoint, policy and capacity fixed. Change one setting at a time.

```sh
for seed in cold freq_cap
do
  APXINF_INKLING2_LAYER_SLOTS=open APXINF_INKLING2_SEED="$seed" \
  APXINF_INKLING2_POLICY=304 APXINF_INKLING2_TRACE=0 \
  "$example" --run "$INKLING2_BASE_DIR" "${PROMPT:?set a short text prompt}" || exit 1
done
```

Compare output token IDs before comparing times. For `N` generated tokens,
the first token belongs to TTFT. Divide `N - 1` by `decode` in seconds for
decode tokens/s when `N > 1`. To isolate later intervals, divide `N - 2` by
`decode - first_decode` when `N > 2`. Keep TTFT and total request time
alongside both rates to expose work shifted into prefill. Alternate run
order across repetitions. Cold describes expert slots, not the OS file cache.

### Comparing decode fills

The smoke test predates `splice`. Check both update methods with synthetic
Metal arrays first. This test needs the MLX SDK but no checkpoint.

```sh
cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_splice_matches_slice_on_metal -- --ignored --test-threads=1
```

Check `mini_cached_matches_eager` with `APXINF_INKLING2_FILL=splice` before
timing. Compare `slice` and `splice` on the same build with tracing off and
the same seed mode. Check output IDs, misses, evictions and logical bytes
for equality. Record peak memory as well as latency. Fewer chained updates
can trade off against extra views and concatenation overhead.

## Inkling-2-Small with disk streaming

**Experimental, pending device validation.** `oq4e-stream` is an explicit
text-only variant for the converted `Inkling-2-Small-oQ4e` layout. With
`model_type=inkling2`, omitting the variant or choosing `auto` fails before
weight loading. Mini keeps its resident path and its own defaults.
For Small, leave `APXINF_INKLING2_DENSE_QUANT`, `APXINF_INKLING2_HEAD_QUANT`
and `APXINF_INKLING2_KV_QUANT` unset. Requests to requantize these weights
or use Q8 KV fail before the first weight read.

### Inspect a local checkpoint

On Apple Silicon, use the pinned MLX 0.32.4 C++ SDK. Set `MODEL` to a
local directory containing `config.json`, the tokenizer and chat template,
`model.safetensors.index.json` and the unmodified main shards. Keep the files
unchanged while a model is open. The example uses the checkpoint template
with reasoning effort set to `none` and requests a direct text answer.

```sh
export MLX_ROOT=/path/to/mlx-0.32.4
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export MODEL=/path/to/Inkling-2-Small-oQ4e
export CARGO_TARGET_DIR=devlocal/inkling2-small-storage/cargo
cargo build --locked --release -p apxinf-model --features mlx --example inkling2_stream_run
example="$CARGO_TARGET_DIR/release/examples/inkling2_stream_run"
"$example" --inspect "$MODEL"
```

`--inspect` checks configuration, tensor names, shapes, data types, byte
ranges and tokenization. It reads the index and shard headers without
creating a Metal stream or reading tensor payloads. The 49-shard layout
contains 7,178,004,480 bytes of resident text tensors and 330,225,942,528
bytes of routed expert rows. These counts exclude vision and draft weights.
They do not predict peak process memory.

### Run a short example

Run only on a monitored machine with memory and storage headroom. A long
prefill can select every expert in a layer. The runtime does not enforce a
system memory or swap limit. Stop if memory pressure or swap grows.

```sh
"$example" --run "$MODEL" 'Write a detailed essay about the history of the Roman Empire.'
```

This runs one greedy request with at most 128 input tokens and 32 output
tokens. The example prints the answer, token IDs and time to first token
after loading. Decode rate uses the intervals between successive token
callbacks. There is no rate for fewer than two tokens. In Rust, use
`AutoModel::load_model` on `Device::Metal(0)` with
`LoadOptions.model_variant = Some("oq4e-stream".into())`. The example uses
the shared `LoadedModel::generate_streaming` entry.

### What runs on the device

* The non-looped text backbone has 48 layers. Attention, routing, global
  scales, embeddings and the output head remain resident. The first 40
  layers use NVFP4 expert rows with group size 16. The last eight use affine
  Q4 rows with group size 64 and per-group biases.
* Each layer routes eight of 384 experts per token. The host downloads the
  selected indices, sorts and deduplicates them across the current input
  rows, and reads only those rows from both projections. Metal I/O fills
  fresh MLX arrays in groups of at most eight commands and 64 loads per
  command. A failed read aborts the step. There is no resident fallback.
* The engine gathers global scales in the same order as the selected experts
  and remaps the indices to preserve token order and routing probabilities.
  The existing Metal operations run both projections. The output and final
  convolution state are evaluated before moving on to the next selection.
* One full decode step selects about 6.41 GiB of logical expert data. Actual
  physical reads depend on the system cache. No application expert cache is
  retained across steps.

Host routing is a synchronization point. This variant reports runtime-managed
preparation with no compiled block or decode-step profile. It skips MTP,
prefix reuse and batched decoding. Images, long contexts, repeated requests,
sampling and serving are outside this example's validation scope. Before
promotion, compare real answers and logits against a trusted reference and
check time to first token, decode intervals, process and allocator peaks,
swap and repeated requests on the intended Mac.

## Inkling-2-Mini with resident weights

Native Rust/MLX implementation of `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`),
following [Adding a New Model](../../../../doc/adding-a-new-model.md) and
[MLX Backend](../../../../doc/mlx-backend.md).

## Architecture Summary (`inkling2_loop_text`)
- Hidden size `2304`, `24` physical layers expanded to `48` layer visits via
  `loop_config` (`core_start: 6`, `core_end: 18`, `num_passes: 3`, `gate_rank: 64`).
- Attention: GQA (`24` Q heads, `8` KV heads, `head_dim: 128`) with sliding-window
  local layers (`sliding_window_size: 1024`, `sconv_kernel_size: 4`, fixed `O(1)`
  Ring-KV buffer), relative attention (`d_rel: 16`, `rel_extent: 1024`), QK/rel L2
  clipping, and log-scaling.
- MoE: `128` routed experts, `top-8`, `intermediate_size: 1152`, `route_scale: 8.0`,
  `mlp_gate_softcap: 4.0`, `mlp_up_softcap: 25.0`.
- Attention residuals: `n_layers_per_attn_res_block: 6` with `AttnResQuery`.
- Quantization & Speculation: `modelopt` NVFP4 / MXFP8 / affine Q4/Q8 mixed precision,
  3-layer fused DSpark MTP drafter + n-gram copy drafter, hoisted-`xstats` certified
  `Q6/g64` Cauchy-Schwarz LM-head screen (zero-copy shared with the draft LM head,
  saving `-608 MB` device weights), exact Gumbel-Max speculative sampling, atomic
  `ShortConv` + KV prefix-cache snapshots, and ragged continuous batching (`B=1..8`).

## Memory Footprint & Apple Silicon Selection Guide

Measured on Apple M5 Ultra unified memory (4-prompt OpenCode coding suite, `512` new
tokens, zero swap across all tiers up to `320K`):

| Mode | Peak RSS (1K–16K) | Peak RSS (128K / 320K) | Mean Decode (M5 Ultra) | Fidelity | Recommended Mac RAM |
| --- | ---: | ---: | ---: | --- | --- |
| **Default-Lossless** (`BF16 + MTP`) | **19.57 GB** | **28.5 / 35.7 GB** | **195.8 tok/s** (`157–269 tok/s`) | 100% bit-exact | **36–48 GB+** (up to 240K on 48 GB; 320K on 64–96 GB+) |
| `APXINF_INKLING2_DENSE_QUANT=q8` | **18.93 GB** | **27.8 / 35.0 GB** | **204.3 tok/s** (up to `356 tok/s`) | Opt-in Q8 dense | **36–48 GB** or **96 GB+** for peak single-stream speed |
| `APXINF_INKLING2_DENSE_QUANT=q4` | **18.93 GB** | **27.8 / 35.0 GB** | **187.2 tok/s** (`14.4–14.7 ms` cycle) | Opt-in Q4 dense | **36–48 GB** lowest per-cycle latency |
| `+ APXINF_INKLING2_KV_QUANT=q8` | **19.57 GB** | **26.5 / 31.9 GB** | ~195 tok/s | 100% token-exact @ 128K–320K | **48 GB Mac** running full **320K** context with zero swap |
| Ragged Batching (`B=4..8`) | ~22–28 GB | — | **261 tok/s** (BF16) / **276 tok/s** (Q8) | Bit-exact per-slot | **64–96 GB+** multi-user / multi-agent serving |

## Recommended Commands by Hardware Tier

```sh
# 36–48 GB Mac (M5 / M4 Pro 48 GB) — default bit-exact lossless (195.8 tok/s):
./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 48 GB Mac @ extreme 320K context (31.9 GB peak, zero swap, 100% token-exact):
APXINF_INKLING2_KV_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Analyze this long codebase context.'

# 48 GB or 96 GB+ Mac — maximum single-stream speed (204.3 tok/s mean, up to 356 tok/s):
APXINF_INKLING2_DENSE_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 96 GB+ Mac — multi-turn coding agent server with exact ShortConv+KV prefix reuse:
APXINF_INKLING2_PREFIX_CACHE=1 ./target/release/apxinf serve \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal
```

## Mini runtime switches
- `APXINF_INKLING2_MTP=0|1` (default `1`): enable or disable the 3-layer MTP speculative draft/verify loop.
- `APXINF_INKLING2_MTP_DEPTH=<n>` (default `7`): override MTP draft depth (`APXINF_INKLING2_ADAPTIVE=1` adjusts dynamically).
- `APXINF_INKLING2_DENSE_QUANT=bf16|q8|q4` (default `bf16`): opt-in affine group-64 quantization of dense attention projections.
- `APXINF_INKLING2_KV_QUANT=bf16|q8` (default `bf16`): opt-in symmetric Q8 global KV cache (`31.89 GB` peak @ 320K, 100% token-exact).
- `APXINF_INKLING2_SCREEN_MODE=q6|q8` (default `q6`): certified LM-head argmax screen (`q6` uses hoisted-`xstats` Cauchy-Schwarz `L2·L2` and zero-copy shares weights with the draft head).
- `APXINF_INKLING2_DRAFT_HEAD_BITS=6|8|4|0` (default `6`): draft LM-head bit width (`6` shares the `q6` verify screen weights with zero extra allocation).
- `APXINF_INKLING2_TREE_VERIFY=0|1` (default `0`): opt-in star-extended top-2 tree verification for low-acceptance prompts.
- `APXINF_INKLING2_PREFIX_CACHE=0|1` (default `0`): opt-in cross-request atomic KV + `ShortConv` prefix reuse (`8.79×–1395×` warm TTFT).
- `APXINF_INKLING2_DECODE_TRACE=0|1` (default `0`): log per-request decode path and MTP verifier statistics to `stderr`.
