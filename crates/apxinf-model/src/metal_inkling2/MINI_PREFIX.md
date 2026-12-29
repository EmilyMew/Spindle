# Mini Base disk prefix reuse

This experimental option belongs to the Metal `mini-cached` text variant.
It is off by default. It uses the normal `LlmTrait::prefill` and streaming
generation entry points. Direct `forward` calls still compute all rows.
The resident prefix cache, expert bank settings and decode switches are independent.

## Use

Start with the [Mini Base build and device setup](README.md#build-and-check).
Use a Rust toolchain with `File::try_lock` (Rust 1.89 or later). Choose an
absolute path under a trusted local parent directory for one user and trust
domain. The cache contains unencrypted model states derived from private text.
Keep it outside shared directories and backups.

```bash
export APXINF_INKLING2_SEED=cold
export APXINF_INKLING2_POLICY=304
export APXINF_INKLING2_MINI_PREFIX_DIR="$HOME/.spindle-mini-prefix"
export APXINF_INKLING2_MINI_PREFIX_BYTES=1073741824
prompt="$(printf 'A sequence of numbers. %.0s' {1..50})"
"$example" --run "$INKLING2_BASE_DIR" "$prompt"
"$example" --run "$INKLING2_BASE_DIR" "$prompt"
```

Use the same executable for both requests. Check the reported token count
and `prefix` output. A first miss with a cacheable prompt should show
`stored_pages > 0`. A subsequent hit should show `reused_tokens > 0`.
Applications can read `mini_prefix_status()` and
`last_reused_prompt_tokens()`. The example accepts up to 2,048 input tokens
when the directory is set. Unset `APXINF_INKLING2_MINI_PREFIX_DIR` before
loading to disable reuse and writes. No Python, extra service or tokenizer
change is required.

## Request behavior

- Only cold expert banks with policy 304 can skip prompt work. Other
  seeding or ranking policies depend on the missing expert visits. They
  bypass the archive. Prompts outside 129 through 1,024 tokens also use
  ordinary prefill. This keeps the cuts within the first sliding window.
- On a miss, one whole-prompt pass supplies the output and the page cuts.
  For each of the 48 visits, take the last three real inputs to all four
  short convolutions at each cut. Store these states alongside that page's
  valid K and V. The first request pays for copies and synchronous writes
  before the first token. No extra prefill is needed for construction.
- Read the longest matching chain of complete 128-token pages, leaving at
  least one prompt position for the first output distribution. A 256-token
  prompt can reuse 128. A 257-token prompt can reuse 256. On a branch the
  existing parent remains available to both suffixes.
- Validate all selected records before updating device state. Restore each KV
  page in order and only the final convolution snapshot. Precompute the
  remaining suffix in one pass and capture any new cuts. Expert selection,
  position updates and cache writes see only real tokens.
- Prefill arithmetic can depend on matrix shape. After two pages, suffixes
  of 1 through 32 tokens use 128 work rows and 256 output and router
  projection rows. This length group shares one namespace. Other lengths
  key by exact prompt length and use the original row count for arithmetic.
  Only local expert arithmetic is padded after routing, with zero weights.
  Even one remaining position uses prefill attention. Decode is unchanged.

## Storage and failures

The private `spindle-mini-v1` subdirectory is exclusively managed by
Spindle. Directories are created with mode 0700 and files with mode 0600.
Use an existing parent. Inspection validates the path and budget syntax
without touching the archive. A relative path or a budget below one record
is a configuration error. Incompatible permissions, a busy writer or unreadable
records cause ordinary prefill with `bypassed=true`. A failed disk write
sets `write_failed=true` and leaves the model result usable. Device or
inference errors propagate to the caller.

The [HorizonKV](https://github.com/ashhart/HKV) HKVR v1 registry uses
SHA-256 page keys chained from the parent and little-endian u32 token IDs.
The model fingerprint binds the numeric shape namespace, Metal device,
MLX version, attention capability and local file identities for the shard,
config, tokenizer, executable and MLX library. File identities use device,
inode, size, modification time and change time. Keep the checkpoint and
runtime immutable. The payload digest detects accidental corruption.
It provides no authentication against a writer with access to the directory.
Use a fresh directory when changing trust domains or runtime policy.

| Record component | Bytes |
|---|---:|
| HKVR v1 header, recurrent flag, no index | 160 |
| 48 visits of K then V in BF16, each shaped [1, 8, 128, 128] | 25,165,824 |
| 48 visits of four FP32 histories, each three rows, widths 1024, 1024, 2304, 2304 | 3,833,856 |
| Total per stored page | 28,999,840 |

The byte budget defaults to 1 GiB (37 records). It covers complete records
across namespaces with a ceiling of 4,096 records. Registry, directories,
temporary files and memory used for validation are separate. Eviction
chooses the least recently accessed unpinned leaf. A nonblocking process
lock serializes registry changes. Each file is published by rename. A crash
can leave a registered but missing record. The next affected lookup rejects
that branch before restore. To clear the cache, stop users of the directory
and remove its dedicated `spindle-mini-v1` subtree. Resetting a model
clears request state and preserves disk records.

## Verification

```sh
cargo test --locked -p apxinf-model --test inkling2_prefix
APXINF_INKLING2_SEED=cold APXINF_INKLING2_POLICY=304 \
  cargo test --locked --release -p apxinf-model --features mlx --lib \
  mini_cached_archive_parity -- --ignored --test-threads=1
```

The portable tests use synthetic data and HKVR reference keys. The ignored
Apple Silicon check needs the original checkpoint. It compares whole prefill
against cold writes, a shared-page fork, returning to both branches and a
page-aligned request. It checks full logits, valid KV, convolution state
and ordered expert IDs for the computed suffix and decode. Run that check
on the target configuration before relying on numeric parity. Account for
misses, construction, lookup and restore separately when measuring latency.
An earlier first token alone does not establish a higher decode rate.
