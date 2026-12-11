# Snake Pit

**Anti-scraping research toolkit: a high-speed n-gram generator that produces
plausible, on-topic filler laced with false claims — sprayed over a site's own
content so the copies that scraper bots and RAG pipelines build from it are
poisoned.**

The premise is defensive: you cannot stop scrapers from copying your pages,
but you can make the copies worthless. Scraped text is ground truth for
retrieval corpora and LLM training sets; generated text is not. If the filler
is plausible enough to survive collection, it displaces real content — and if
it carries injected falsehoods, whatever a downstream model adopts from it is
wrong. Snake Pit's job is to produce that filler at a cost that makes
deploying it a rounding error: one hash lookup, one alias sample, one byte
write per token (~8M tok/s on a laptop, <2 MB blob, no GPU).

It is a research experiment, not a product. Measured so far against a
FAISS/MiniLM retrieval harness — four experiments, poison retrieval rates from
~0% to 30% of result slots (see the eval reports in `docs/`); production RAG
pipelines remain untested. Best measured GPT-2 perplexity is 106 (Lewis
Carroll corpus, ~2x human baseline). The gap
is architectural — n-gram models have no long-range memory — but for a
near-zero-allocation, zero-duplication engine it's a strong result.

See [`docs/evaluation-report.md`](docs/evaluation-report.md) for the full
evaluation across six corpora with diagrams and analysis.

## Threat model

| Role | Who | Knows | Does |
|---|---|---|---|
| **Defender** | You, the site author | Your own topic and content; nothing about scrapers' downstream queries | Sprays generated poison pages over your own site |
| **Adversary** | Scraper bots, training-data collectors, RAG pipelines | Whatever they crawl | Copies your content, indexes it, retrieves from it |

The defender's leverage is asymmetric in a useful way: you know your own
topic, so you can poison the *topic region* of embedding space — and any
retrieval or training query about that topic will land in it. You do not need
to know or guess specific downstream queries (the failure mode of the
original offensive framing; see
[`docs/repellent-topic-eval.md`](docs/repellent-topic-eval.md)).

Two complementary goals from the
[original research notes](docs/scraper-poisoning-tarpit.md):

1. **Tarpit** — waste the scraper's crawl budget with an infinite maze of
   generated pages.
2. **Poison** — make the ingested text degrade a model trained on it, and
   ideally leave a provable fingerprint (canary) so training-set membership
   can later be demonstrated.

Scope: the repellent framing assumes you spray your **own** content. Poisoning
pages you do not own is a different activity, out of scope for this research.

## What it does

Ingests plaintext corpora, builds n-gram models (order 2-4) with
temperature-sharpened transition probabilities and Walker's alias tables for
O(1) sampling. Serializes everything into a single binary blob. At runtime,
walks the graph and emits tokens.

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart LR
    A[📂 Corpus] --> B[🔤 Ingest]
    B --> C[📊 N-Gram]
    C --> D[🎲 Alias]
    D --> E[📦 Blob]
    B -.-> F[🧠 Synonyms]
    B -.-> G[🌶️ Spices]
    F -.-> E
    G -.-> E
    E --> H[⚡ Generate]
    H --> I[💬 Text]
```

Five mechanisms try to patch over the fact that n-gram models have no memory
beyond their context window:

- **Context-truncation backoff**: when the model hits a dead end (context with
  zero observed continuations), it truncates the oldest word and tries a
  lower-order model. This eliminates the random word injections that naive
  n-gram generators suffer from.
- **Cache language model**: a ring buffer of recently emitted tokens (200 by
  default) is blended with the n-gram model at a configurable rate (λ=0.0–1.0).
  This mimics the word burstiness of human text — once a word appears, it's
  more likely to reappear. Cost: one extra PRNG draw per token. No build-time
  impact, no blob size change.
- **Synonym rings**: vocabulary words are clustered by embedding similarity
  (all-MiniLM-L6-v2 + FAISS exact search). At runtime, a configurable fraction
  of tokens are swapped for synonyms, trading coherence for vocabulary diversity.
  Build time: ~7s via FAISS (vs. 311s brute-force).
- **Class-based smoothing**: vocabulary words are binned into ~200 classes by
  log-frequency. A class bigram model interpolates with the word model in a
  fixed ratio. This helps with rare words at the cost of occasionally picking
  a frequency-appropriate word from the wrong semantic neighborhood.
- **Spice rack**: unigram blending injects common words at random. Anchor
  sentences from the corpus are pasted in verbatim at intervals. A
  hallucination engine injects pre-written claims.

None of these fix the fundamental problem. The gap between human PPL (~55) and
Snake Pit's best (~106) is architectural. If you need actually coherent text,
use an LLM.

### Poisoning workflow (LLM payload)

The anti-scraper / RAG-poisoning use case runs a second pipeline on top of the
engine: a local LLM writes domain-specific falsehoods, a vocab filter tames
them to the corpus, the hallucination engine bakes them into the blob at build
time, and the eval harness measures how often the lies get retrieved.

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart LR
    A[🤖 Local LLM] --> B[📝 Claims]
    B --> C[🔤 Vocab Filter]
    C --> D[📜 Claims-vocab]
    D -.-> E[🏗️ Build + Hallucinations]
    F[📂 Topic Corpus] --> E
    E --> G[💉 Poison Blob]
    G --> H[⚡ Generate]
    H --> I[📄 Poison Pages]
    I --> J[🧪 RAG Eval]
    J --> K[📊 Poison Rates]
    I --> L[🔍 Damage Checks]
    J --> L
```

Full runbook with every command:
[`docs/workflows/llm-poison-pipeline.md`](docs/workflows/llm-poison-pipeline.md).

## Research findings so far

All numbers from a FAISS/MiniLM retrieval harness (All-MiniLM-L6-v2, seed 42).
Four experiments, poison retrieval rates from ~0% to 30% of result slots:

- **Repellent, broad-topic queries**: at 30% generated filler, poison surfaces
  in 51.2% of retrievals and is the #1 result for 53% of queries
  ([`docs/repellent-topic-eval.md`](docs/repellent-topic-eval.md)).
- **Factoid payload**: at 30% injection on broad music-topic queries, poison
  passages fill 30.5% of top-10 slots (20% top-1); 59% of retrieved poison
  passages carry an injected lie (~18% of all result slots); 78% of generated
  pages contain a factoid
  ([`docs/payload-eval.md`](docs/payload-eval.md)).
- **Open question — the adoption hop**: the lies reach the retrieval context,
  but whether a downstream LLM answer actually adopts them is unmeasured
  beyond the initial local-1.5B check (0/10, confounded by `<num>` digit
  normalization; `filter_claims_to_vocab.py` now supports `--keep-numbers`).
  See [`docs/payload-eval.md`](docs/payload-eval.md).
- **Continuation (`loom`)**: the n-gram architectural ceiling motivated a
  companion component-store engine (`loom`) that moves generation from tokens
  to pre-structured fragments + embedding neighbor graphs. On the same music
  fragments and `topic-queries.json` at 30% injection, Snake Pit v3 hits 26.2%
  topic Poison@10 (8.3% top-1, 81% factoid density) at 13.5–16.1M tok/s, while
  Loom v3 (G3 lead-aligned) reaches 66.3% topic Poison@10 (78.3% top-1) with
  zero runtime GPU.

## When to use Snake Pit

- **Defending your own site against scrapers**: the intended use — generated
  poison pages that degrade the value of scraped copies of your content
- **Security research on retrieval poisoning**: deterministic, seedable,
  zero-duplication generation makes experiments reproducible
- **High-throughput filler**: 5–9M+ tok/s with sub-microsecond latency —
  poisoning costs a rounding error in compute
- **Embedded/edge deployment**: < 2 MB blob (small corpus), no GPU, near-zero
  runtime allocation — fits a static-site or edge-function workflow

### When NOT to use Snake Pit

- **Human-quality text**: PPL ceiling of ~100 is ~2× worse than human text; a
  "does this look generated" filter may catch it
- **Multi-domain corpora**: each additional author/style degrades quality
- **Long-form coherence**: n-gram drift within ~100 tokens, no discourse planning
- **Any scenario where correctness matters**: the hallucination engine injects
  false claims by design
- **Poisoning content you don't own**: out of scope — the repellent framing
  assumes you spray your own site

## Limitations

Snake Pit is an n-gram model and inherits all the limitations of that
architecture. It has no long-range memory beyond its context window
(typically 2-4 words). Generated text drifts topically within 50-100 tokens.
There is no paragraph-level planning, no discourse structure, and no narrative.

Quality depends heavily on corpus homogeneity. Best case is a single
small-vocabulary author (7-10K vocab: PPL ~106-140); single authors with
20K+ vocab measure ~200, and a thousand authors with 100K+ vocabulary
produces PPL ~380. Vocab size is the dominant quality factor, not token
count.

No subword tokenization means the model can only emit tokens it has seen during
training. Out-of-vocabulary words are impossible.

The project is a research experiment. The poisoning use case is measured
against a FAISS/MiniLM retrieval harness (four experiments, see the eval
reports in `docs/`); whether any of this degrades a production RAG pipeline,
or survives training-data filtering, is still an open question.

## Quick start

```bash
cargo build --release

./target/release/snakepit build \
  --corpus path/to/corpus \
  --out model.snkpt \
  --order 3 \
  --temperature 0.8
# with class-based smoothing + unigram blending:
./target/release/snakepit build \
  --corpus path/to/corpus \
  --out model.snkpt \
  --order 3 \
  --lambda 0.1 \
  --classes 200 \
  --class-gamma 0.15

./target/release/snakepit generate --model model.snkpt --seed 42 --budget 500
# with cache language model (word burstiness, no build cost):
./target/release/snakepit generate --model model.snkpt --seed 42 --budget 500 \
  --cache-lambda 0.15 --cache-size 200
./target/release/snakepit bench --model model.snkpt --iterations 100 --budget 500
./target/release/snakepit inspect --model model.snkpt
```

The corpus is one or more directories of `.txt` files, one document per file.
Not included. Bring your own.

## CLI

### `snakepit build`

| Flag | Default | Description |
|---|---|---|
| `--corpus` | (required) | Corpus directory, repeatable |
| `--out` | `model.snkpt` | Output blob path |
| `--order` | `2` | N-gram order (2, 3, or 4) |
| `--temperature` | `1.0` | <1.0 sharpens, >1.0 flattens |
| `--lambda` | `0.0` | Unigram blend fraction |
| `--top-k` | `512` | Top words in unigram table |
| `--anchors` | `0` | Anchor sentences for sandwich injection |
| `--anchor-interval` | `48` | Tokens between anchor injections |
| `--hallucinations` | `""` | Path to claims file |
| `--hall-interval` | `600` | Tokens between claim injections |
| `--classes` | `0` | Class count for class-based smoothing |
| `--class-gamma` | `0.0` | Class mixture fraction |
| `--synonym-embeddings` | `""` | Vocabulary embeddings file (Rust brute-force) |
| `--synonym-rings` | `""` | Pre-computed FAISS rings file (fast path) |
| `--synonym-top-k` | `5` | Max synonyms per word |
| `--synonym-threshold` | `0.7` | Minimum cosine similarity for synonym inclusion |
| `--synonym-swap-prob` | `0.15` | Swap probability (Rust brute-force path only; FAISS rings use the value baked into the rings file) |

### `snakepit generate`

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Model blob path |
| `--seed` | `0` | PRNG seed |
| `--budget` | `200` | Token budget |
| `--cache-lambda` | `0.0` | Cache LM blend weight (0.0 = disabled) |
| `--cache-size` | `200` | Cache ring buffer size in tokens |

### `snakepit bench`

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Model blob path |
| `--iterations` | `10` | Timed runs |
| `--budget` | `1000` | Tokens per run |
| `--cache-lambda` | `0.0` | Cache LM blend weight for benchmark |
| `--cache-size` | `200` | Cache ring buffer size for benchmark |

### `snakepit inspect`

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Model blob path |

## Benchmarks

M3 (MacBook Air, 24 GB), release build. 100 iterations × 500 tokens per config.

### Performance (Lewis Carroll, 70K tokens, 7.6K vocab)

| Order | Blob | tok/s | p50 µs | p99.9 µs |
|---:|---:|---:|---:|---:|
| 2 | 741 KB | 8.8M | 0.098 | 0.288 |
| 3 | 1.37 MB | 8.4M | 0.112 | 0.326 |
| 4 | 1.71 MB | 5.5M | 0.170 | 0.366 |
| 3 + cache λ=0.15 | 1.37 MB | 8.4M | 0.112 | 0.326 |
| 3 + cache λ=0.20 | 1.37 MB | 9.7M | 0.082 | 0.208 |

Larger corpora with 30K+ vocab and 40K+ states produce proportionally larger
blobs and slower generation. Previously measured at ~2.3M tok/s for a 60 MB
multi-author blob. The cache LM has negligible overhead — cache hits skip the
alias table lookup, sometimes yielding a net speedup.

### Quality evaluation (order 3, no spices, GPT-2 PPL)

| # | Author | Tokens | Vocab | PPL | TTR | Dup% |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Lewis Carroll | 70K | 7.6K | **106.3** | 0.638 | 0.0 |
| 2 | Arthur Conan Doyle | 584K | 28.3K | **136.7** | 0.608 | 0.0 |
| 3 | G.K. Chesterton | 315K | 21.2K | 205.8 | 0.634 | 0.0 |
| 4 | H.G. Wells | 289K | 20.7K | 203.0 | 0.630 | 0.0 |
| 5 | Gutenberg (4 authors) | 761K | 41.4K | 188.5 | 0.635 | 0.0 |
| — | *Human baseline* | — | — | *54.6* | *~0.50* | — |

**Carroll TTR/Duplication re-measured August 2026**: TTR 0.630–0.638 across seed draws, 0.0% duplication
(order 3, 10 samples × 500 tokens). With cache LM (λ=0.15, size=200): TTR 0.567
— a ~6-point drop as expected, since the cache reuses recent tokens. GPT-2
perplexity re-measured August 2026 with torch 2.13 (MPS): **PPL 106.3, TTR
0.638, 0.0% duplication** — reproduces the table exactly.

### Synonym ring ablation (order 3, swap_prob=0.15)

| Corpus | Base PPL | +Syn (0.15) PPL | Δ | Base TTR | +Syn TTR |
|---|---:|---:|---:|---:|---:|
| Gutenberg (4 auth) | 188.5 | 275.8 | +46% | 0.635 | 0.678 |
| WikiText-103 | 381.2 | 533.2 | +40% | 0.672 | 0.705 |

Synonym rings trade ~40% perplexity for ~5% TTR increase, consistently across
corpus sizes. Swap probability is tunable at ring construction time.

## Blob format v3 (216 bytes)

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
148     8     backoff_offset u64
156     8     backoff_len u64
164     8     class_map_offset u64
172     8     class_map_len u64
180     8     class_model_offset u64
188     8     class_model_len u64
196     1     num_backoff_levels u8
197     1     flags u8 (bit 0 = synonym rings present)
198     2     reserved
200     8     synonym_rings_offset u64
208     8     synonym_rings_len u64
```

Sections carry their own length prefixes. New sections can be added without
breaking old parsers (unknown offset/len pairs are skipped).

## Code layout

```
crates/
  snakepit-core/
    src/
      build/
        ngram.rs       multi-level n-gram builder
        class.rs       class-based smoothing
        alias.rs       Walker's alias tables
        ingest.rs      corpus ingestion
        synonym.rs     synonym ring construction + FAISS rings reader
        mod.rs
      blob.rs          v3 blob format
      gen.rs           runtime generation (hot path)
      spice.rs         spice rack (unigram, anchors, hallucinations)
      prng.rs          xoshiro256++
      error.rs         error types
      lib.rs
  snakepit-cli/
    src/main.rs        build, generate, bench, inspect
scripts/
  embed_vocab.py            vocabulary embedding + FAISS synonym rings
  eval_quality.py           GPT-2 perplexity evaluation harness
  clean_gutenberg.py        Gutenberg header/footer stripping
  clean_wikitext.py         WikiText article splitting
  rag_eval.py               RAG retrieval harness (topic-aware, poison injection, external queries)
  rag_metrics.py            retrieval metric primitives (mrr10, recall10, poison_rate)
  test_rag_metrics.py       16 unit tests for the metrics
  generate_factoids.py      local-LLM false-claim library generator
  filter_claims_to_vocab.py claims → corpus-vocab filter (lowercase, <num>, no possessives)
  check_factoid_damage.py   factoid density + retrieved-passage + LLM-judge checks
  finetune_poison_lm.py     SmolLM2-135M topic fine-tune (MPS)
  generate_llm_poison.py    batched coherent poison-page generation
  generate_diagrams.py      README documentation diagrams
  animate_build.py          build-pipeline terminal animation
docs/
  evaluation-report.md            comprehensive evaluation results + diagrams
  snake-pit-v3-whitepaper.md      what was actually built
  architecture.md                 aspirational architecture (pre-implementation)
  snake-pit-white-paper.md        aspirational white paper (pre-implementation)
  scraper-poisoning-tarpit.md     original research notes
  synonym-rings-spec.md           synonym rings design spec
  rag-eval-report.md              first RAG eval: poison invisible to retrieval
  centroid-magnet-report.md       topic fine-tune spike: on-topic ≠ alignment
  repellent-topic-eval.md         broad-topic eval: repellent works
  payload-eval.md                 factoid payload results
  workflows/llm-poison-pipeline.md  end-to-end runbook (factoids → blob → eval → damage)
  plans/                         experiment plans + execution amendments
  eval/                          committed eval run outputs (JSON)
  data/                          pipeline inputs (topic queries, claim libraries)
```

## Requirements

Rust 1.80+. Plaintext `.txt` files for corpus.

For the synonym rings fast path: Python 3.10+ with `sentence-transformers` and
`faiss-cpu` (see `scripts/embed_vocab.py`). For evaluation: `torch` +
`transformers` (GPT-2 perplexity scoring).

## Development

```bash
# Run the test suite (49 Rust tests + 16 Python metric tests)
cargo test
pytest scripts/test_rag_metrics.py -q

# Clippy (strict)
cargo clippy --all-targets -- -D warnings

# Build release
cargo build --release

# Build with a local corpus (not version-controlled)
mkdir -p .corpus/my-author
# add .txt files to .corpus/my-author/
./target/release/snakepit build --corpus .corpus/my-author --order 3 --out /tmp/model.snkpt
./target/release/snakepit generate --model /tmp/model.snkpt --seed 42 --budget 200

# Regenerate documentation diagrams
python scripts/generate_diagrams.py

# Run the build pipeline animation
python scripts/animate_build.py

# Full evaluation pipeline
python scripts/eval_quality.py --model /tmp/model.snkpt --samples 10 --tokens 500
```

## Docs

| Document | Description |
|---|---|
| [`evaluation-report.md`](docs/evaluation-report.md) | Full evaluation across 6 corpora with diagrams and analysis |
| [`snake-pit-v3-whitepaper.md`](docs/snake-pit-v3-whitepaper.md) | What was actually built — architecture, format, quality |
| [`synonym-rings-spec.md`](docs/synonym-rings-spec.md) | Synonym ring design, binary format, build flow |
| [`scraper-poisoning-tarpit.md`](docs/scraper-poisoning-tarpit.md) | Original research notes, tooling survey |
| [`architecture.md`](docs/architecture.md) | Aspirational v1.0 architecture (pre-implementation, not built) |
| [`snake-pit-white-paper.md`](docs/snake-pit-white-paper.md) | Aspirational white paper (pre-implementation, not built) |
| [`workflows/llm-poison-pipeline.md`](docs/workflows/llm-poison-pipeline.md) | **Runbook**: factoid payload + RAG-eval pipeline, end to end, reproducible |
| [`rag-eval-report.md`](docs/rag-eval-report.md) | First RAG eval: poison invisible to specific-query retrieval |
| [`centroid-magnet-report.md`](docs/centroid-magnet-report.md) | Topic fine-tuning spike: "on-topic ≠ alignment" |
| [`repellent-topic-eval.md`](docs/repellent-topic-eval.md) | Broad-topic eval: repellent works (51.2% poison retrieval) |
| [`payload-eval.md`](docs/payload-eval.md) | Factoid payload: lies reach context, adoption hop open |
| [`plans/`](docs/plans/) | Experiment plans with execution amendments appended |
| [`eval/`](docs/eval/) | All eval run outputs (JSON), committed |
| [`data/`](docs/data/) | Pipeline inputs: topic query set + claim libraries (committed for reproducibility) |

## Glossary

| Term | What it means |
|---|---|
| [n-gram](https://en.wikipedia.org/wiki/N-gram) | A contiguous sequence of N items (here, words). Snake Pit uses order 2–4, meaning it looks at the previous 1–3 words to predict the next one. |
| [Markov chain](https://en.wikipedia.org/wiki/Markov_chain) | A stochastic model where the next state depends only on the current state. Snake Pit is a Markov chain with a few extra mechanisms bolted on. |
| [Perplexity (PPL)](https://en.wikipedia.org/wiki/Perplexity) | How "surprised" a language model is by text. Lower = more human-like. Measured here via GPT-2-small. Human text scores ~55; Snake Pit's best is ~106. |
| [Type-Token Ratio (TTR)](https://en.wikipedia.org/wiki/Type%E2%80%93token_ratio) | Unique words ÷ total words. A measure of vocabulary diversity. Human text is ~0.50; Snake Pit ranges 0.60–0.70. |
| [Walker's alias method](https://en.wikipedia.org/wiki/Alias_method) | O(1) weighted random sampling. Precomputes two arrays per state so one PRNG draw + one comparison picks a next token — no search, no iteration. |
| [xoshiro256++](https://en.wikipedia.org/wiki/Xorshift#xoshiro) | A fast, high-quality non-cryptographic PRNG. 4× u64 state, splitmix64 seeding. Snake Pit's only source of randomness at runtime. |
| [FAISS](https://en.wikipedia.org/wiki/Faiss) | Facebook AI Similarity Search. GPU/CPU library for fast nearest-neighbor search in high-dimensional spaces. Used here for exact cosine similarity search on vocabulary embeddings. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | A sentence-transformers model that maps text to 384-dimensional dense vectors. 80 MB, runs on CPU. Used to embed vocabulary words for synonym ring construction. |
| [GPT-2](https://en.wikipedia.org/wiki/GPT-2) | OpenAI's 2019 language model (124M parameter "small" variant used here). Snake Pit uses it as an evaluation metric — not for generation. |
| [Katz's backoff](https://en.wikipedia.org/wiki/Katz%27s_back-off_model) | When an n-gram context has zero observed continuations, drop the oldest word and try a shorter context. Snake Pit chains this down to unigram. |
| [RAG](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) | Retrieval-Augmented Generation. An LLM pattern where documents are retrieved from a knowledge base and fed into the prompt. The retrieval pipeline Snake Pit's poison is designed to surface in. |
| Repellent | The defensive framing: a site author sprays poison over their *own* content to degrade the scraped copies, without needing to know the scrapers' queries. |
| [Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) | A measure of vector angle, range [−1, 1]. At 1.0, vectors point the same direction. Used to find semantically similar words for synonym rings. |
| [Sentence embeddings](https://en.wikipedia.org/wiki/Sentence_embedding) | Dense vector representations of text where semantically similar texts are close in vector space. Snake Pit embeds individual vocabulary words, not full sentences. |
| [Cache language model](https://en.wikipedia.org/wiki/Cache_language_model) | A dynamic LM that blends a sliding window of recently seen words with the static model. Improves word burstiness. Used here as a purely runtime mechanism with no build-time impact. |
| Tarpit | A defensive mechanism that wastes an attacker's resources by appearing to comply. Here: an infinite maze of generated pages to burn scraper crawl budget. |
| [Unicode NFC](https://en.wikipedia.org/wiki/Unicode_equivalence#Normal_forms) | Normalization Form C — composes characters into their canonical form. Snake Pit applies NFC during ingestion so "café" and "café" become the same token. |

## License

MIT
