# Separate sliding K/V convolutions in Mini cached decode

Set `APXINF_INKLING2_SLIDING_KV=split` before loading `mini-cached`.
Unset the variable or choose `eager` to use the default implementation.
Both inspection and loading reject other values.

For single-token decode, each sliding layer runs one fused four-tap
convolution for K and one for V. Each uses its own weights and FP32
history, returns a BF16 output and keeps its four-row window for the
usual history update. Prefill (including a one-token prompt) and global
attention retain their original paths. The switch works independently of
the [attention output mode](README.md#attention-output-convolution-during-decode)
(`eager`, `window` or `next`) and `APXINF_INKLING2_MLP_TAIL=fused`.

## Checks

The portable test covers configuration, batch size and decode boundaries.

```sh
cargo test --locked -p apxinf-model --test inkling2_layout sliding_kv_is_opt_in_and_decode_only
```

On Apple Silicon, use the [Mini Base device setup](README.md#build-and-check).
The synthetic test compares packed and interleaved K/V inputs against
eager convolution. The streaming test uses the original Mini Base checkpoint
and checks all twelve combinations of the three switches on two prompt lengths.
It compares tokens, expert routing and cache counters, all four convolution
histories and the used K/V cache positions. Run it with each feedback driver.

```sh
cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_sliding_kv_matches_eager -- --ignored --test-threads=1
for sync in 0 1
do
  APXINF_MLX_SYNC_DECODE="$sync" cargo test --locked --release -p apxinf-model \
    --features mlx --lib mini_cached_streaming_sliding_kv_parity -- --ignored --test-threads=1 || exit 1
done
```
