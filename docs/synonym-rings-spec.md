# Synonym Ring Build Stage — Specification

## Overview

Add a build-time stage that clusters vocabulary words by embedding similarity and
bakes synonym rings into the blob. At runtime, when a word was recently emitted,
swap it for a synonym from its ring. Zero allocations in the hot path.

## Build flow

```
corpus .txt → snakepit build → model.snkpt (no change)
                    ↑
    vocab_embeddings.bin (optional, from Python script)
```

Two-step build when synonyms are wanted:

```bash
# Step 1: embed vocabulary (Python, ~30s for 50k words on M3)
python scripts/embed_vocab.py \
  --corpus path/to/corpus \
  --out vocab_embeddings.bin \
  --model all-MiniLM-L6-v2

# Step 2: build with synonym rings baked in
./target/release/snakepit build \
  --corpus path/to/corpus \
  --synonym-embeddings vocab_embeddings.bin \
  --synonym-top-k 5 \
  --synonym-threshold 0.7 \
  --out model.snkpt --order 3
```

The Python script is separate because embedding models have heavy Python
dependencies (sentence-transformers, torch/MLX). The Rust side just reads a
binary file of float arrays and computes nearest neighbors.

### Why not ONNX in Rust?

Could use `ort` or `candle`, but:
- ONNX runtime is a large dependency, build-time only
- `candle` would work but adds compile time for a one-shot build step
- Python with sentence-transformers is 20 lines of code and the user already
  has MLX set up

If this becomes a friction point, a pure-Rust embedding step with `candle` is
straightforward to add later.

## Embeddings file format

```
Offset  Size  Field
0       4     num_words u32
4       4     dim u32 (384 for MiniLM)
8       4     reserved u32
12      N*4   f32[num_words * dim], row-major
```

Words are in the same order as the corpus vocabulary (frequency-sorted by
`snakepit build`). The Python script needs to replicate the tokenization and
vocabulary sort order. Alternatively, the file includes a string table so order
doesn't matter:

```
Offset  Size  Field
0       4     num_words u32
4       4     dim u32
8       4     reserved u32
12      M     string table: [offsets u32*(num_words+1)][null-terminated strings]
12+M    N*4   f32[num_words * dim], row-major
```

This is self-describing — the Rust side matches words from the embedding file
to vocabulary IDs by string lookup. More robust, slightly larger file (~2MB
string table for 50k words). Use this format.

## Synonym ring computation (Rust, build time)

In `build/synonym.rs`:

1. Read embeddings file, build HashMap<word → Vec<f32>>
2. For each vocabulary word:
   a. If word has an embedding, compute cosine similarity against all other
      words with embeddings
   b. Select top-K words with similarity > threshold (default K=5, threshold=0.7)
   c. Build alias table over the K synonyms (uniform weights, or similarity-weighted)
   d. If word has no embedding (UNK, sentinels), ring is empty
3. Serialize into blob section

Complexity: O(vocab_size^2) cosine comparisons. For 50k words × 384 dims:
50k^2 × 384 ≈ 960 billion float ops. On M3 at ~5 GFLOPS single-core, that's
~3 minutes. Acceptable for a build step. Could optimize with approximate
nearest neighbors later if needed.

## Blob format additions

The header is 216 bytes (version stays 3). Bit 0 of `flags` byte indicates
"synonym section present." The synonym offset/len pair occupies bytes 200-215:

```
Offset  Size  Field
197     1     flags u8 (bit 0 = synonym section present)
200     8     synonym_rings_offset u64
208     8     synonym_rings_len u64
```

Parsers that ignore the flag just skip the section.

Synonym section layout (16-byte header, matches blob synonym section):

```
[swap_probability f32][num_rings u32][reserved u64]
[ring_offsets: u32 * (num_rings + 1)]  # offset into synonym_ids
[synonym_ids: u32 * total_synonyms]
[synonym_alias: (prob f32, alias u32) * total_synonyms]
```

Note: `top_k` and `threshold` are not stored in the blob — they are build-time
parameters used during ring construction only.

`ring_offsets[i]` points to the start of ring `i`'s data in `synonym_ids`.
Ring `i` corresponds to vocabulary word `i` (some rings may be empty for
words without embeddings).

## Runtime

Session gains a fixed 32-token sliding ring buffer (zero heap allocation):
```rust
recent_ring: [u32; 32], // exact sliding window of the last 32 emitted concept IDs
recent_pos: usize,
recent_len: usize,
```

On token emission, the emitted `concept_id` is written into `recent_ring` (evicting
entries older than 32 tokens so the recency check never permanently saturates).

In the generation loop, before emitting the selected concept:
1. Check whether `concept_id` is present in `recent_ring[..recent_len]`
2. If yes, draw a uniform float from a dedicated PRNG draw
3. If < `swap_probability` (default 0.15), take a fresh PRNG draw and alias-sample
   from the word's synonym ring (interleaved AoS `(prob: f32, alias: u32)` table,
   identical for both the Rust compute path and `embed_vocab.py --out-rings`)
4. Emit the synonym instead

One extra alias lookup on ~5-15% of repeated tokens. Negligible cost.

`swap_probability` is baked into the blob (in the synonym section header).
Default 0.15 — high enough to matter, low enough to not turn every repeated
word into a thesaurus explosion. Note: when using `--synonym-rings` with a
precomputed file, the file's embedded `swap_prob` takes precedence; the
`--synonym-swap-prob` flag only applies on the Rust compute path.

## CLI changes

`snakepit build` gains:
```
--synonym-embeddings <path>    path to embeddings .bin file
--synonym-top-k <u32>          max synonyms per word (default 5)
--synonym-threshold <f32>      min cosine similarity (default 0.7)
--synonym-swap-prob <f32>      runtime swap probability (default 0.15)
```

`snakepit inspect` gains a synonym section line showing ring count and avg
ring size.

## Files

| File | What |
|---|---|
| `scripts/embed_vocab.py` | New. Python script using sentence-transformers/MLX |
| `crates/snakepit-core/src/build/synonym.rs` | New. Embedding read + NN search + ring build |
| `crates/snakepit-core/src/build/mod.rs` | Add `pub mod synonym` |
| `crates/snakepit-core/src/blob.rs` | Header: flags bit 0 + synonym offset/len. Write/parse synonym section |
| `crates/snakepit-core/src/gen.rs` | Session: recent bitmap. Hot path: swap check. Model: synonym tables |
| `crates/snakepit-cli/src/main.rs` | New CLI flags, wire into build pipeline |

## What this doesn't do

- No LLM at build time. A tiny embedding model (80MB) is sufficient.
- No runtime embedding lookup. Everything is precomputed into alias tables.
- No dynamic ring updates. Rings are fixed at build time.
- No POS-aware swapping. It's pure similarity — "angry" might swap to
  "furious" (good) or "upset" (good) but also possibly "red" (bad, if the
  embedding model clusters emotions by intensity rather than semantics).
  In practice, MiniLM is good enough that this is rare.

## Alternative: LLM-generated claims

Separate from synonym rings. A second Python script:

```bash
python scripts/generate_factoids.py \
  --topic "consumer electronics reviews" \
  --count 180 \
  --out claims.txt
```

Talks to any OpenAI-compatible endpoint (default `http://127.0.0.1:8080/v1`,
e.g. llama-server); eight generation attempts are merged internally. Output:
one claim per line. Feed into existing `--hallucinations` flag (see
`docs/workflows/llm-poison-pipeline.md` for the full runbook — claims must be
filtered to the corpus vocabulary first). Claims get baked into the blob as
before. No runtime cost.

This is independent of synonym rings — can be done separately, no Rust
changes needed.
