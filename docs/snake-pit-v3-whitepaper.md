# Snake Pit v3: what was actually built

August 2026

## What this is

An n-gram language model with three bolt-on mechanisms that try to compensate
for the fact that n-gram models are bad at generating text. It ingests a
corpus, counts n-gram transitions, builds alias tables for constant-time
sampling, and serializes everything into a binary blob. At runtime it walks the
graph and emits tokens. About 8.4 million tokens per second on an M3 for a small corpus (70K tokens,
7.6K vocab); ~2.3M tok/s for a large multi-author corpus (60 MB blob).

Best measured GPT-2 perplexity is 106 (single author, small vocab). Human text
scores 55 on the same metric. Multi-author or large-vocab corpora push PPL into
the 200-400 range. The gap is architectural. No amount of parameter tuning will
close it.

## Architecture

Two phases. Build happens once, offline. Generate happens at runtime.

Build: ingest corpus, build vocabulary, count n-grams at each order (1 through
N), normalize transition probabilities with temperature sharpening, compute
alias tables, build backoff levels, build class model, build spice tables,
serialize to blob.

Generate: load blob, walk n-gram graph, emit UTF-8 bytes. One hash lookup, one
alias sample, one byte write per token (plus one extra PRNG draw when cache LM
is enabled). Near-zero allocations in the hot path.

### N-gram model

Multi-level. For order N, N separate models are built (orders 1 through N),
sharing a vocabulary. Each model stores a state index (edge offset + count per
state), edges (next token + weight), and alias tables (prob + alias for O(1)
weighted sampling).

States are indexed by packed context. For a context of k words (k = order - 1):

- k = 0 (unigram): one state, no context
- k = 1 (bigram): key = w1
- k = 2 (trigram): key = (w2 << 32) | w1
- k >= 3: multiplicative hash folding

A HashMap maps packed context to state ID at load time.

Temperature sharpens transition probabilities before normalization:

```
weight = count^(1/T)
prob = weight / sum(weights)
```

T < 1.0 makes frequent transitions more likely. T = 1.0 does nothing. T > 1.0
flattens the distribution.

### Alias sampling

Walker's alias method. For each state, precompute prob and alias arrays from
the edge weight distribution. Sampling:

```
i = draw % n
return i if (draw >> 32) / 2^32 < prob[i] else alias[i]
```

One PRNG draw, constant time, no search.

### Context-truncation backoff

Higher-order models have many contexts with zero observed continuations. The
obvious fix (restart from a random word that follows BOS) produces incoherent
text at every dead end.

Backoff instead truncates the oldest context word and tries the next lower
order model. This repeats down to unigram. Only if unigram also fails (it
shouldn't) does it fall back to a random starter word.

On a 760K token corpus (order 3): 74 backoff hits, 0 starter restarts.

The backoff section in the blob stores one sub-model per order (1 through N-1),
each with its own states, edges, alias tables, and context map. No separate
string table: all levels share the top model's vocabulary.

### Class-based smoothing

Words are assigned to ~200 classes by log-frequency binning:

```
class(w) = min(N-1, floor(ln(rank(w) + 1) / ln(vocab_size) * N))
```

Class 0 gets the most frequent words (the, a, is). Class 199 gets the rarest.
A class bigram model is built from the same documents. Per-class word tables
store the words in each class with unigram weights and alias tables.

At runtime, token sampling uses a two-draw mixture:

```
frac = high32(draw) / 2^32
if frac < lambda:              -> unigram alias sample
elif frac < lambda + gamma:    -> class path (sample class, then word within class)
else:                          -> normal word path with backoff
```

Lambda + gamma must be <= 1.0. Class path costs extra PRNG draws (class sample + within-class sample).

Class smoothing alone (gamma=0.2, lambda=0) increases perplexity from 377 to
472. The class bigram is too coarse: it picks frequency-appropriate words from
wrong semantic contexts. Combined with unigram blending (lambda=0.1,
gamma=0.15), perplexity drops to 339. The two mechanisms compensate for each
other's failure modes.

### Spice rack

Three mechanisms that try to inject variety into the output:

**Unigram blending** (lambda): a fraction of tokens are sampled from a
frequency-weighted unigram table instead of the n-gram. This injects common
words at random points. It increases lexical diversity and hurts coherence.

**Paragraph sandwich** (anchors): every N tokens, a full sentence from the
corpus is pasted in verbatim. These are pre-selected at build time. Without
them, n-gram models drift into generic filler within 100 to 200 tokens.

**Hallucination engine**: every M tokens, a pre-written claim is injected.
Claims are loaded from a file at build time.

Interval checks run before normal sampling. Anchors and hallucinations take
priority over the token mixture.

### Synonym rings

Vocabulary words are embedded via all-MiniLM-L6-v2 (384-dimensional sentence
embeddings) and clustered by cosine similarity. At runtime, a configurable
fraction of emitted tokens (swap_prob, typically 0.10-0.15) are replaced with
a synonym sampled from the word's synonym ring via Walker's alias method.

Construction uses FAISS IndexFlatIP for exact cosine similarity search:

```bash
# Generate pre-computed synonym rings (Python + FAISS)
python scripts/embed_vocab.py --corpus data/ --out-rings rings.bin

# Build model with rings (Rust, bytes copied directly into blob)
snakepit build --corpus data/ --synonym-rings rings.bin --out model.snkpt
```

Two build paths are available:
- **FAISS fast path** (recommended): Python script does the O(V²) search via
  FAISS IndexFlatIP. For 41K words × 384-dim: ~7 seconds.
- **Rust brute-force path** (fallback): `--synonym-embeddings` flag does the
  same search in pure Rust. For 41K words: ~311 seconds (44x slower).
- The two flags are mutually exclusive. The blob format is identical regardless
  of which path produced the rings.

Synonym ring binary format (stored as a blob section, generated by Python,
validated and copied by Rust):

```
[swap_prob: f32 LE]          // 4 bytes
[num_rings: u32 LE]          // 4 bytes
[reserved: u64 LE]           // 8 bytes (zero)
[ring_offsets: u32 × (N+1)]  // cumulative counts, sentinel-terminated
[synonym_ids: u32 × total]   // flat array of concept ids
[alias_prob: f32 × total]    // Walker's alias probabilities
[alias_index: u32 × total]   // Walker's alias indices
```

Runtime synonym swapping uses a 32-token sliding ring (`recent_ring: [u32; 32]`)
that triggers swaps when a recently emitted word is selected again without
permanently saturating. Gating and alias sampling use independent PRNG draws,
and `Session` tracks `synonym_swaps` for observability. See
`gen.rs:maybe_swap_synonym()`.

### Cache language model

A dynamic cache LM (Jelinek et al., 1991) blends recent token history into
the generation stream. A ring buffer of the last N emitted tokens (default 200)
is maintained in the Session. At each generation step, with probability
`cache_lambda`, a token is drawn uniformly from the ring buffer instead of the
n-gram model. This increases word burstiness — once a word appears, it's more
likely to recur soon, matching a property of human text that static n-gram
models miss.

The cache is a pure runtime mechanism: no build-time impact, no blob format
changes, no additional memory beyond the ring buffer (800 bytes for size=200).
Cache hits skip the alias table lookup, so there is no performance penalty.

```bash
snakepit generate --model model.snkpt \
  --cache-lambda 0.15 --cache-size 200 --budget 500
```

On the Carroll corpus, the cache LM preserves zero duplication and reduces
TTR from 0.630 to 0.567 at λ=0.15 — closer to the human baseline of ~0.50.
The research literature reports ~23% perplexity reduction on standard
benchmarks (λ=0.07–0.28, cache size 200–1000).

Flags: `--cache-lambda` (0.0–1.0, default 0.0 disabled), `--cache-size`
(default 200). Available on both `generate` and `bench` subcommands.

## Blob format v3

Single file, self-describing, 216-byte header. All offsets are absolute. Zero
deserialization overhead: the header is parsed once at load, then sections are
accessed by offset arithmetic.

```
Offset  Size  Field
0       5     magic "SNKPT"
5       2     version u16 = 3
7       1     ngram_order u8
8       4     num_states u32
12      4     vocab_size u32
16      4     total_edges u32
20      8     string_table_offset u64
28      8     string_table_len u64
36      8     states_index_offset u64
44      8     states_index_len u64
52      8     edges_offset u64
60      8     edges_len u64
68      8     alias_offset u64
76      8     alias_len u64
84      8     contexts_offset u64
92      8     contexts_len u64
100     8     unigram_offset u64
108     8     unigram_len u64
116     8     anchors_offset u64
124     8     anchors_len u64
132     8     hallucinations_offset u64
140     8     hallucinations_len u64
148     8     backoff_offset u64          v3
156     8     backoff_len u64             v3
164     8     class_map_offset u64        v3
172     8     class_map_len u64           v3
180     8     class_model_offset u64      v3
188     8     class_model_len u64         v3
196     1     num_backoff_levels u8       v3
197     1     flags u8                    v3
198     2     reserved
200     8     synonym_rings_offset u64    v3.1
208     8     synonym_rings_len u64       v3.1
```

Section layouts:

- **String table**: [u32 offsets * vocab_size][null-terminated UTF-8 strings]
- **States index**: [(edge_offset: u32, edge_count: u32) * num_states]
- **Edges**: [(next_token: u32, weight: f32) * total_edges]
- **Alias**: [(prob: f32, alias: u32) * total_edges] (1:1 with edges)
- **Contexts**: per-state context words in state-id order (no count prefix)
- **Unigram**: [lambda: f32][top_k: u32][edges * top_k][alias * top_k]
- **Anchors/Hallucinations**: [count: u32][interval: u32][offsets: u32*(count+1)][ids: u32*N]
- **Backoff**: [num_levels: u32][reserved: u32] + per-level (40B header + data)
- **Class map**: [num_classes: u16][class_order: u8][pad: u8][gamma: f32][class_ids: u16 * vocab_size]
- **Class model**: class n-gram mini-model + per-class word tables
- **Synonym rings**: [swap_prob f32][num_rings u32][reserved u64][ring_offsets u32*(N+1)][synonym_ids u32*total][alias (f32,u32) pairs]. Flag: `FLAG_SYNONYM_RINGS` (bit 0).

Builds are deterministic. Same corpus, same parameters, same SHA-256.

## Performance

M3 (MacBook Air, 24 GB). Measurements from `snakepit bench`.

### Small corpus (Lewis Carroll, 70K tokens, 7.6K vocab, 1.4 MB blob)

| Order | tok/s | p50 µs | p99.9 µs |
|---:|---:|---:|---:|
| 2 | 8.8M | 0.098 | 0.288 |
| 3 | 8.4M | 0.112 | 0.326 |
| 4 | 5.5M | 0.170 | 0.366 |
| 3 + cache λ=0.20 | 9.7M | 0.082 | 0.208 |

### Large corpus (multi-author, 60 MB blob, order 3)

| Metric | Value |
|---|---|
| Token rate | ~2.3M tok/s |
| Latency p50 | ~0.44 µs |
| Latency p99.9 | ~0.47 µs |
| Load time | &lt; 11 ms |

Hot path is one hash lookup, one alias sample, one UTF-8 write (plus one extra
PRNG draw when cache LM is enabled). Backoff, class path, synonym swap, and
cache blend add cost only when triggered (1 to 20 percent of tokens depending
on configuration).

## Quality

GPT-2 perplexity via HuggingFace transformers on M3. 10 samples of 500 tokens per
config. Six corpora evaluated, from 70K to 4.3M tokens.

### Single-author evaluation (order 3, no spices)

| # | Author | Tokens | Vocab | PPL | TTR | Dup% |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Lewis Carroll | 70K | 7.6K | **106.3** | 0.638 | 0.0 |
| 2 | Arthur Conan Doyle | 584K | 28.3K | **136.7** | 0.608 | 0.0 |
| 3 | G.K. Chesterton | 315K | 21.2K | 205.8 | 0.634 | 0.0 |
| 4 | H.G. Wells | 289K | 20.7K | 203.0 | 0.630 | 0.0 |
| 5 | Gutenberg (4 authors) | 761K | 41.4K | 188.5 | 0.635 | 0.0 |
| — | *Human baseline (WikiText)* | — | — | *54.6* | *~0.50* | — |

### Synonym ring ablation (order 3, swap_prob=0.15)

| Corpus | Base PPL | +Syn PPL | Δ | Base TTR | +Syn TTR |
|---|---:|---:|---:|---:|---:|
| Gutenberg (4 auth) | 188.5 | 275.8 | +46% | 0.635 | 0.678 |
| WikiText-103 | 381.2 | 533.2 | +40% | 0.672 | 0.705 |

### Earlier reference (combined Gutenberg+WikiText, order 3, with spices)

These numbers from the initial build on a large mixed corpus are retained for
historical comparison. Human baseline is 54.6 on this metric.

| Config | PPL | TTR | Duplication |
|---|---|---|---|
| v3 base, no spices | 377.3 | 0.62 | 0.0% |
| v3 + classes only (gamma=0.2) | 472.5 | 0.61 | 0.0% |
| v3 + unigram only (lambda=0.1) | 429.1 | 0.63 | 0.0% |
| v3 + all spices (lambda=0.1, gamma=0.15) | 339.4 | 0.59 | 0.0% |
| v3 order 4, no spices | 349.2 | 0.60 | 0.0% |

Observations:

- **Vocabulary size is the dominant quality factor.** Carroll (7.6K vocab)
  achieves PPL 106 on only 70K tokens. The PPL ranking is nearly a perfect
  sort by vocabulary size, not token count.
- **Single author beats multi-author at equal vocab.** Consistent prose style
  and sentence structure produce tighter transition probabilities.
- **Synonym rings trade ~40% perplexity for ~5% TTR increase**, consistently
  across all corpus sizes. The swap_prob knob (0.0-0.3) provides a clean
  tunable axis between coherence and vocabulary diversity.
- **Document boundaries matter.** WikiText-103 as a single concatenated file
  produces PPL 381 because the model learns spurious transitions across
  unrelated articles. One .txt file per document avoids this.
- Zero duplication across seeds in all configurations.
- See [`docs/evaluation-report.md`](evaluation-report.md) for full analysis
  with diagrams, workflow descriptions, and reproducibility instructions.

## Corpus and tokenization

Ingestion reads `.txt` files from one or more directories, sorted by name.
Each file is one document, bracketed with BOS/EOS sentinels. Unicode NFC
normalization. Whitespace tokenization with punctuation split into separate
tokens. No subword tokenization.

Vocabulary is the set of unique tokens across all ingested documents. Case
sensitive. Out-of-vocabulary words cannot be generated.

The `--corpus` flag is repeatable:

```bash
snakepit build \
  --corpus path/to/corpus-one \
  --corpus path/to/corpus-two \
  --out combined.snkpt --order 3
```

## Limitations

PPL of ~100 is the practical ceiling for single-author, small-vocabulary corpora.
Multi-author or large-vocab corpora push PPL into the 200-400 range. This is a
property of n-gram models, not a bug. Neural LMs achieve PPL under 100 on the
same metric. The spice rack and synonym rings close some of the gap but not most
of it.

No subword tokenization means unknown words are impossible. The model can only
emit tokens it has seen.

No long-range coherence. Generated text drifts topically within 50 to 100
tokens, even with anchors. There is no paragraph-level planning, no discourse
structure, no narrative. It reads like a Markov chain because it is one. The
cache LM improves word burstiness (recurrence of recent vocabulary) but does
not address topical drift.

Quality depends heavily on corpus size and domain homogeneity. One million
tokens is marginal. Ten million would help. A hundred million would be a
different project.

The current loader copies the blob into a Vec. An mmap-based loader would
reduce startup latency but is not implemented.

## What this is not

It is not a neural language model. It does not use transformers, attention, or
gradient descent. It does not run on a GPU at runtime. It does not produce text
that would fool a human reader for more than a sentence or two.

It is not a retrieval system. It does not search a knowledge base, ground
claims in sources, or maintain factual consistency. The hallucination engine
injects false claims by design.

It is not a general-purpose text generator. It is purpose-built for one task:
generating large volumes of statistically corpus-like text at high throughput
with near-zero per-token allocation. If that is not your task, use something else.
