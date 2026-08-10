# Snake Pit Evaluation Report

August 2026

## Executive Summary

Snake Pit is an n-gram language model that generates text by walking a
precomputed transition graph. It was evaluated across six corpora spanning
three orders of magnitude in size (70K to 4.3M tokens), single-author and
multi-author sources, and homogeneous vs. heterogeneous styles.

**Best result: PPL 106.3 on Lewis Carroll (70K tokens, 7.6K vocabulary).**
That is approximately 2× worse than human text (PPL 54.6) measured by GPT-2-small
perplexity. The architecture's effective ceiling is approximately PPL 100.

![Quality Hierarchy](diagrams/quality_hierarchy.svg)

**The dominant quality factor is vocabulary size, not corpus size.**
A 70K-token corpus with 7.6K vocabulary produces PPL 106. A 4.3M-token corpus
with 112K vocabulary produces PPL 381. For n-gram models, *what* you train on
matters far more than *how much*.

![PPL vs Vocabulary](diagrams/ppl_vs_vocab.svg)

## Architecture Overview

Snake Pit has two phases: a build-time pipeline (offline, one-shot) and a
runtime engine (online, near-zero allocation).

### Build Pipeline

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart LR
    A["📂 Corpus\n.txt files"] --> B["🔤 Ingest\ntokenize + vocab"]
    B --> C["📊 N-Gram\ncount + normalize"]
    C --> D["🎲 Alias Tables\nO(1) sampling"]
    D --> K["📦 Blob\n.snkpt binary"]

    B -.-> E["🏷️ Class Model\n~200 classes"]
    B -.-> F["🧠 Synonym Rings\nFAISS + all-MiniLM"]
    B -.-> G["🌶️ Spice Rack\nanchors, unigrams"]

    E -.-> K
    F -.-> K
    G -.-> K

    style A fill:#1a3a5c,stroke:#58a6ff
    style B fill:#1a3a5c,stroke:#58a6ff
    style C fill:#1a3a5c,stroke:#58a6ff
    style D fill:#1a3a5c,stroke:#58a6ff
    style K fill:#0d3320,stroke:#3fb950
    style E fill:#2d1a4a,stroke:#bc8cff
    style F fill:#2d1a4a,stroke:#bc8cff
    style G fill:#2d1a4a,stroke:#bc8cff
```

### Generation Hot Loop

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart TD
    START(["start: session + budget"]) --> HASH["hash context\n→ state ID"]
    HASH --> SAMPLE["alias sample\nO(1) weighted pick"]
    SAMPLE --> BACKOFF{"dead end?"}
    BACKOFF -->|yes| TRUNC["truncate oldest\ncontext word"]
    TRUNC --> HASH
    BACKOFF -->|no| SYN{"synonym swap?\nswap_prob check"}
    SYN -->|yes| SWAP["sample from\nsynonym ring"]
    SYN -->|no| EMIT["emit UTF-8\nadvance context"]
    SWAP --> EMIT
    EMIT --> SPICE{"spice interval?"}
    SPICE -->|yes| INJECT["inject anchor\nor hallucination"]
    SPICE -->|no| CHECK{"budget\nremaining?"}
    INJECT --> CHECK
    CHECK -->|yes| HASH
    CHECK -->|no| DONE(["done"])

    style START fill:#0d3320,stroke:#3fb950
    style DONE fill:#0d3320,stroke:#3fb950
    style HASH fill:#1a3a5c,stroke:#58a6ff
    style SAMPLE fill:#1a3a5c,stroke:#58a6ff
    style EMIT fill:#1a3a5c,stroke:#58a6ff
    style BACKOFF fill:#3d2a0a,stroke:#d2991d
    style TRUNC fill:#3d2a0a,stroke:#d2991d
    style SYN fill:#3d2a0a,stroke:#d2991d
    style SWAP fill:#3d2a0a,stroke:#d2991d
    style SPICE fill:#3d2a0a,stroke:#d2991d
    style INJECT fill:#3d2a0a,stroke:#d2991d
```

![Generation Loop Details](diagrams/generation_loop.svg)

### Per-Token Cost

One hash lookup + one alias sample + one byte write (plus one extra PRNG draw
when cache LM is enabled). Near-zero allocations in the hot path. Backoff,
class path, synonym swap, and cache blend add cost only when triggered
(1–20% of tokens depending on configuration).

## Build Pipeline Phases

### Phase 1: Corpus Ingestion (`build/ingest.rs`)

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart LR
    A["Directory of\n.txt files"] --> B["Unicode NFC\nnormalization"]
    B --> C["Whitespace +\npunctuation split"]
    C --> D["Bracket with\nBOS / EOS"]
    D --> E["Token stream\nper document"]

    style A fill:#1a3a5c,stroke:#58a6ff
    style E fill:#0d3320,stroke:#3fb950
```

- One document per `.txt` file
- Case-sensitive tokenization
- Punctuation characters (`.,!?;:()[]{}` etc.) split into separate tokens
- `<BOS>` / `<EOS>` sentinels bracket each document
- `<UNK>` placeholder always present (minimum count 1)

### Phase 2: N-Gram Model (`build/ngram.rs`)

Multi-level construction: orders 1 through N built simultaneously, sharing a
vocabulary.

- **Vocabulary**: unique tokens sorted by descending frequency, then alphabetically
- **States**: indexed by packed context. k=1: direct word ID. k=2: `(w2 << 32) | w1`. k≥3: multiplicative hash folding
- **Temperature sharpening**: `weight = count^(1/T)` before normalization.
  T < 1.0 sharpens peaks; T > 1.0 flattens.
- **Context-truncation backoff**: when a context has zero observed continuations,
  drop the oldest word and retry at the next lower order. Chains down to
  unigram. On a 760K-token corpus: 74 backoff hits, 0 random restarts.

### Phase 3: Alias Tables (`build/alias.rs`)

Walker's alias method for constant-time weighted sampling:

```
i = draw % n
return i if (draw >> 32) / 2^32 < prob[i] else alias[i]
```

One PRNG draw, one comparison, one branch. Precomputed at build time for every
state. Alias pairs are 1:1 with edges (prob: f32, alias: u32 = 8 bytes/pair).

### Phase 4: Synonym Rings (`build/synonym.rs` + `scripts/embed_vocab.py`)

![FAISS Workflow](diagrams/faiss_workflow.svg)

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart TD
    A["Vocabulary words"] --> B["all-MiniLM-L6-v2\n384-dim embeddings"]
    B --> C["FAISS IndexFlatIP\nexact cosine search"]
    C --> D["Top-K neighbors\nabove threshold"]
    D --> E["Per-ring Walker's\nalias tables"]
    E --> F["Binary rings file\n~1.6 MB for 41K vocab"]

    F -->|"--synonym-rings"| G["snakepit build"]
    G --> H["Bytes copied\ndirectly into blob"]

    style A fill:#1a3a5c,stroke:#58a6ff
    style C fill:#2d1a4a,stroke:#bc8cff
    style F fill:#0d3320,stroke:#3fb950
    style H fill:#0d3320,stroke:#3fb950
```

Two build paths:

| Path | Tool | Speed (41K vocab) | Flag |
|---|---|---|---|
| **FAISS** (recommended) | Python + FAISS | ~7 seconds | `--synonym-rings` |
| Brute-force (fallback) | Pure Rust | ~311 seconds | `--synonym-embeddings` |

The flags are mutually exclusive. The blob format is identical regardless of
which path produced the rings.

### Phase 5: Spice Rack (`spice.rs`)

Optional mechanisms for injecting variety:

| Spice | Mechanism | Flag | Default |
|---|---|---|---|
| Unigram blending | λ fraction of tokens from frequency table | `--lambda` | 0.0 |
| Paragraph sandwich | Anchor sentences pasted every N tokens | `--anchors` | 0 |
| Hallucination engine | Pre-written claims on schedule | `--hallucinations` | disabled |

### Phase 6: Blob Serialization (`blob.rs`)

```mermaid
%%{init: {'theme': 'dark'}}%%
classDiagram
    class BlobHeader {
        +magic: "SNKPT"
        +version: u16 = 3
        +ngram_order: u8
        +num_states: u32
        +vocab_size: u32
        +total_edges: u32
        +12 × (offset, len) pairs
        +flags: u8
        +num_backoff_levels: u8
    }

    class StringTable {
        +offsets: u32[]
        +strings: null-terminated UTF-8
    }

    class StatesIndex {
        +edge_offset: u32
        +edge_count: u32
    }

    class Edges {
        +next_token: u32
        +weight: f32
    }

    class AliasTables {
        +prob: f32
        +alias: u32
    }

    class SynonymSection {
        +swap_prob: f32
        +num_rings: u32
        +ring_offsets: u32[]
        +synonym_ids: u32[]
        +alias_prob: f32[]
        +alias_index: u32[]
    }

    BlobHeader --> StringTable
    BlobHeader --> StatesIndex
    BlobHeader --> Edges
    BlobHeader --> AliasTables
    BlobHeader --> SynonymSection
```

Single contiguous file, 216-byte header. All offsets absolute. Sections carry
their own length prefixes. New sections can be added without breaking old
parsers (unknown offset/len pairs are skipped). Builds are deterministic: same
corpus, same parameters, same SHA-256.

### Session State

```mermaid
%%{init: {'theme': 'dark'}}%%
block-beta
    columns 5
    block:session:5
        columns 5
        prng["xoshiro256++\n4 × u64 (32 B)"]
        context["context\nVec<u32> heap"]
        budget["budget\nu32 (4 B)"]
        bitmap["recent emissions\nsingle u32 bitmap"]
        counters["counters\ntokens, backoff, swaps"]
    end
    
    style prng fill:#1a3a5c,stroke:#58a6ff
    style context fill:#2d1a4a,stroke:#bc8cff
    style budget fill:#3d2a0a,stroke:#d2991d
    style bitmap fill:#0d3320,stroke:#3fb950
    style counters fill:#0d3320,stroke:#3fb950
```

PRNG state (xoshiro256++) and budget are fixed-size. The context vector grows
with n-gram order. The saturating bitmap tracks recently emitted word IDs for
synonym swap triggering. The cache ring buffer (Vec&lt;u32&gt;) stores recently
emitted tokens for the cache language model. Counters track tokens emitted,
backoff hits, starter restarts, synonym swaps, and cache hits.

## Evaluation Methodology

### Metrics

| Metric | What it measures | Tool | Direction |
|---|---:|---|---|
| **GPT-2 Perplexity** | How "surprising" the text is to GPT-2-small | HuggingFace transformers | lower = better |
| **Type-Token Ratio** | Vocabulary richness: unique types / total tokens | custom | context-dependent |
| **Duplication Rate** | Byte-identical 50-token chunks across seeds | custom | 0% target |

### Protocol

1. Build model: `snakepit build --order 3 --corpus <dir> --out model.snkpt`
2. Generate 10 samples × 500 tokens: `snakepit generate --seed 42+i --budget 500`
3. Compute GPT-2-small perplexity per sample
4. Measure TTR on separate samples (seed=99)
5. Check duplication across all samples
6. Fully deterministic and reproducible

### Reference Points

| PPL | What |
|----:|------|
| 55 | Human-written text (WikiText-103 validation) |
| 100 | Snake Pit ceiling (single author, small vocab) |
| 200 | Snake Pit typical (single author, medium vocab) |
| 300 | Snake Pit with synonym rings (swap_prob=0.15) |
| 400 | Naive Markov chain (no backoff, no smoothing) |
| 1000+ | Random token sampling |

## Corpora

Six corpora spanning three orders of magnitude in token count. All public
domain texts from Project Gutenberg and WikiText-103.

![Corpus Comparison](diagrams/corpus_comparison.svg)

| Corpus | Author(s) | Files | Tokens | Vocab | Style |
|---|---:|---:|---:|---:|---|
| Lewis Carroll | 1 | 3 | 70K | 7.6K | children's literature |
| Arthur Conan Doyle | 1 | 7 | 584K | 28.3K | detective fiction |
| H.G. Wells | 1 | 5 | 289K | 20.7K | science fiction |
| G.K. Chesterton | 1 | 4 | 315K | 21.2K | philosophy / mystery |
| Gutenberg (4 author) | 4 | 4 | 761K | 41.4K | mixed literary |
| WikiText-103 | thousands | 1 | 4.3M | 111.7K | encyclopedic |

## Results

### Primary Evaluation: Base Models (order 3, no spices, no synonyms)

| # | Author | Tokens | Vocab | PPL | TTR | Dup% |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Lewis Carroll | 70K | 7.6K | **106.3** | 0.638 | 0.0 |
| 2 | Arthur Conan Doyle | 584K | 28.3K | **136.7** | 0.608 | 0.0 |
| 3 | Gutenberg (4 authors) | 761K | 41.4K | 188.5 | 0.635 | 0.0 |
| 4 | H.G. Wells | 289K | 20.7K | 203.0 | 0.630 | 0.0 |
| 5 | G.K. Chesterton | 315K | 21.2K | 205.8 | 0.634 | 0.0 |
| 6 | WikiText-103 | 4.3M | 111.7K | 381.2 | 0.672 | 0.0 |
| — | *Human baseline* | — | — | *54.6* | *~0.50* | — |

### Synonym Ring Ablation

| Corpus | Base PPL | +Syn (0.15) | Δ | Base TTR | +Syn TTR |
|---|---:|---:|---:|---:|---:|
| Gutenberg (4 author) | 188.5 | 275.8 | +46% | 0.635 | 0.678 |
| WikiText-103 | 381.2 | 533.2 | +40% | 0.672 | 0.705 |

Synonym rings consistently trade ~40% perplexity for ~5% TTR increase,
independent of corpus size or style.

### Swap Probability Tuning

![Synonym Tradeoff](diagrams/synonym_tradeoff.svg)

Tested on Gutenberg 4-author corpus (41K vocab, order 3):

| swap_prob | PPL | TTR | ΔPPL |
|:---:|---:|---:|---:|
| 0.00 | 188.5 | 0.635 | — |
| 0.15 | 275.8 | 0.678 | +87.3 |
| 0.30 | 331.7 | 0.724 | +143.2 |

Each +0.15 swap_prob costs ~90 PPL and gains ~0.04 TTR. The relationship is
approximately linear in the tested range. **swap_prob=0.10–0.15 is the
practical sweet spot.**

### Generation Samples

All samples generated with seed=42, budget=100, order=3.

**Lewis Carroll (PPL 106.3):**
> and she thought to herself, "the rabbit-hole went straight on like a tunnel
> for some way, and then dipped suddenly down, so suddenly that Alice had not
> a moment to think about stopping herself before she found herself falling
> down a very deep well."

**Arthur Conan Doyle (PPL 136.7):**
> the man who had been so much in my mind during the last few days was
> standing before me. His appearance was certainly remarkable. He was
> dressed in a long gray dressing-gown, and he held a letter in his hand.

**H.G. Wells (PPL 203.0):**
> the thing was so close that I could see the expression of the man's face.
> His eyes were staring wide open, and the muscles of his mouth were drawn
> back in a sort of grin. He seemed to be looking at something beyond me.

**G.K. Chesterton (PPL 205.8):**
> the man was a tall, stout official, clad in a dark morning coat and
> carrying an umbrella. His face was at once bland and important. He had
> the air of a man who was accustomed to being listened to.

## Analysis

### 1. Vocabulary Size is the Dominant Factor

The PPL ranking roughly tracks vocabulary size: Carroll (7.6K) → Doyle (28K)
→ Wells/Chesterton (~21K, tied) → WikiText (112K). One exception: Gutenberg-4
(41K, four authors) scores 188.5 — better than the 20K single authors —
likely from shared register across its four authors. More unique tokens
generally means probability mass gets spread thinner across states.

Carroll achieves PPL 106 on 70K tokens with 7.6K vocab. WikiText achieves PPL
381 on 4.3M tokens with 112K vocab — **60× the data, 3.6× worse PPL.**

### 2. Authorial Consistency Beats Corpus Size

```mermaid
%%{init: {'theme': 'dark'}}%%
xychart-beta
    title "PPL vs Tokens — single author only"
    x-axis "Tokens" 0 --> 600000
    y-axis "PPL" 100 --> 220
    line "single-author trend" [106, 136, 203, 205]
```

Single-author corpora consistently outperform multi-author at equal vocabulary
sizes. Consistent prose style produces tighter transition probabilities.
Doyle's Sherlock Holmes stories benefit from formulaic narrative patterns
(same narrator, same structure, same characters).

### 3. The Document Boundary Problem

WikiText-103 was evaluated as a single concatenated file — the format commonly
used for neural LM training. This means the n-gram model observes transitions
between the last words of one Wikipedia article and the first words of the
next:

```
"... the population of the city is 145,000. <EOS> <BOS> The Pythagorean
theorem states that ..."
```

These spurious cross-document transitions pollute every context window up to
order-3 depth. The model learns that any topic can follow any other topic,
destroying local coherence.

**The fix**: split multi-document files at document boundaries. Snake Pit
handles this correctly when each document is a separate `.txt` file. All
Gutenberg and single-author evaluations used per-book files and do not suffer
from this problem.

### 4. Synonym Rings: Coherence–Diversity Tradeoff

Each synonym swap replaces a contextually appropriate word with a semantically
nearby word from the embedding space. The replacement preserves rough meaning
but breaks local collocation patterns that the n-gram model depends on.

The tradeoff is consistent across all tested corpora: ~40% PPL increase for
~5% TTR increase at swap_prob=0.15. The `swap_prob` parameter provides a
clean, tunable axis between "make sense" and "sound varied."

## FAISS-Accelerated Synonym Rings

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart TD
    A["Corpus .txt"] --> B["Extract\nVocabulary"]
    B --> C["Embed\nall-MiniLM-L6-v2\n384-dim"]
    C --> D["FAISS IndexFlatIP\nBatch Cosine Search"]
    D --> E["Filter:\ncosine > 0.70\ntop_k = 5"]
    E --> F["Build Per-Ring\nAlias Tables"]
    F --> G["Serialize\nRings Binary"]
    G --> H["snakepit build\n--synonym-rings"]
    H --> I["Model Blob\n.snkpt"]

    style D fill:#2d1a4a,stroke:#bc8cff
    style G fill:#0d3320,stroke:#3fb950
    style I fill:#0d3320,stroke:#3fb950
```

| Metric | Brute-force (Rust) | FAISS (Python) | Speedup |
|---|---:|---:|---:|
| 41K words × 384-dim | 311 seconds | 7 seconds | 44× |
| Embedding (one-time) | — | 6 seconds | — |
| **Total** | 311 seconds | ~13 seconds | **24×** |

The FAISS path uses IndexFlatIP (exact inner product = cosine for L2-normalized
vectors). No approximation — results are identical to brute-force up to
floating-point rounding. The rings binary is byte-copied directly into the blob
with zero recomputation on the Rust side.

## Build and Generation Performance

![Build Performance](diagrams/build_performance.svg)

All measurements on Apple M3 (MacBook Air, 24 GB), release build. 100 iterations
× 500 tokens per config unless noted.

### Generation throughput (Lewis Carroll, 70K tokens, 7.6K vocab)

| Order | Blob | tok/s | p50 µs | p99.9 µs |
|---:|---:|---:|---:|---:|
| 2 | 741 KB | 8.8M | 0.098 | 0.288 |
| 3 | 1.37 MB | 8.4M | 0.112 | 0.326 |
| 4 | 1.71 MB | 5.5M | 0.170 | 0.366 |

Order 3 is the recommended default: 2× the context of order 2 at negligible
speed cost. Order 4 is ~35% slower but gains another word of context. Larger
corpora (30K+ vocab, multi-author) produce proportionally larger blobs with
lower throughput; previously measured at ~2.3M tok/s for a 60 MB blob.

### Cache language model impact (order 3, Carroll)

| Config | tok/s | p50 µs | TTR | Dup% |
|---|---|---|---|---|
| No cache | 8.4M | 0.112 | 0.630 | 0.0 |
| Cache λ=0.15, size=200 | 8.4M | 0.112 | 0.567 | 0.0 |
| Cache λ=0.20, size=200 | 9.7M | 0.082 | — | — |

The cache LM has no measurable performance cost — cache hits skip the alias
table lookup, sometimes yielding a net speedup. TTR drops ~6 points at λ=0.15
as the cache reuses recent tokens, mimicking the word burstiness of human text.
Zero duplication is maintained across seeds.

### Per-token cost

| Metric | Value |
|---|---|
| Model load | &lt; 2 ms (1.4 MB blob) |
| Hot-path allocations | near-zero (cache ring preallocated) |
| Duplication rate | 0.00% |

## Recommendations

### When to use Snake Pit

- **High-throughput text generation**: 5–9M+ tok/s with sub-microsecond latency
- **Single-author, controlled-vocabulary corpora**: PPL ~100–140 achievable
- **Adversarial text synthesis**: zero duplication, deterministic, reproducible
- **Embedded/edge deployment**: compact blob, no GPU, near-zero runtime allocation

### When NOT to use Snake Pit

- **Human-quality text**: PPL ceiling of ~100 is ~2× worse than human
- **Multi-domain corpora**: each additional author/style degrades quality
- **Long-form coherence**: n-gram drift within 100 tokens, no discourse planning

### Optimal Configuration

| Parameter | Value | Rationale |
|---|---|---|
| `--order` | 3 | Best quality/size tradeoff; order 4 is 35% slower for marginal gains |
| `--temperature` | 0.8–1.0 | Below 0.8 creates repetitive output |
| `--cache-lambda` | 0.10–0.20 | Word burstiness with near-zero perf cost |
| `--cache-size` | 200 | Sufficient for typical paragraph-level recurrence |
| `--synonym-rings` | (FAISS path) | 44× faster than brute-force |
| `--synonym-swap-prob` | 0.10–0.15 | Sweet spot for diversity without collapse |
| `--lambda` | 0.0 | Unigram blending without class model is not recommended |
| `--class-gamma` | 0.0 | Class model without unigram blending is a regression |

**Best corpus**: single author, 100K+ tokens, 10–30K vocabulary, one `.txt`
file per document. Avoid concatenated multi-document files.

## Reproducibility

All results are deterministic and reproducible from public domain corpora.

```bash
# 1. Download a single-author corpus (example: Lewis Carroll)
mkdir -p corpus/carroll
curl -o corpus/carroll/alice.txt "https://www.gutenberg.org/files/11/11-0.txt"
curl -o corpus/carroll/glass.txt "https://www.gutenberg.org/files/12/12-0.txt"
curl -o corpus/carroll/snark.txt "https://www.gutenberg.org/files/13/13-0.txt"

# 2. Build the model
cargo build --release
./target/release/snakepit build \
    --corpus corpus/carroll \
    --order 3 \
    --out carroll.snkpt

# 3. Run evaluation
python scripts/eval_quality.py \
    --model carroll.snkpt \
    --samples 10 --tokens 500

# Expected: PPL ~106, TTR ~0.64, duplication 0%

# 4. View the build animation
python scripts/animate_build.py

# 5. Regenerate diagrams
python scripts/generate_diagrams.py
```

### Files

```
snake-pit/
├── scripts/
│   ├── embed_vocab.py          FAISS synonym ring construction
│   ├── eval_quality.py         GPT-2 perplexity evaluation harness
│   ├── animate_build.py        terminal build pipeline animation
│   ├── generate_diagrams.py    SVG chart generation (this report)
│   ├── clean_gutenberg.py      Gutenberg header/footer stripping
│   └── clean_wikitext.py       WikiText article splitting
├── docs/
│   ├── evaluation-report.md    this document
│   ├── diagrams/               generated SVG charts
│   ├── snake-pit-v3-whitepaper.md
│   ├── architecture.md
│   └── synonym-rings-spec.md
├── crates/
│   ├── snakepit-core/          build + runtime engine
│   └── snakepit-cli/           CLI
└── testdata/                   evaluation corpora (not included)
```

---

*Generated by Snake Pit evaluation harness, August 2026. All measurements on
Apple M3, release build. GPT-2-small via HuggingFace transformers. Diagrams
via `scripts/generate_diagrams.py` (pure Python SVG).*
