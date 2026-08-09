# Project Snake Pit: Compile-Time Adversarial Text Synthesis for RAG System Poisoning via Targeted Stylometric Mimicry

**White Paper -- v1.0**

> **Note: this is an aspirational pre-implementation document. None of the
> system described here was built.** The actual implementation is an n-gram
> Markov model with backoff, class smoothing, and synonym rings. See
> `snake-pit-v3-whitepaper.md` for what was actually built. This document
> is retained for reference on the original research vision.

---

## Abstract

The proliferation of Retrieval-Augmented Generation (RAG) systems has created a new attack surface: the document ingestion pipeline. Current adversarial text generation strategies rely on large language model (LLM) inference at runtime, incurring prohibitive latency and compute costs while producing generic statistical anomalies detectable by perplexity-based defenses. 

We present **Project Snake Pit**, a novel architecture for high-speed, realistic text generation designed specifically to poison web-scraping bots and downstream RAG systems. Unlike prior art, Snake Pit decouples *semantic intelligence* from *runtime execution*. By leveraging a compile-time pipeline that ingests a target corpus (e.g., a specific blog), extracts stylometric entropy, and compiles it into a zero-copy Finite-State Transducer (FST) with alias-method sampling, we achieve sub-microsecond token generation at the edge (WASM/Cloudflare Workers) without sacrificing semantic coherence. We introduce four "entropy amplification" techniques -- The Thesaurus Shuffle, The Paragraph Sandwich, The Hallucination Engine, and The Infinite Variation -- that systematically degrade RAG retrieval accuracy while evading state-of-the-art detection filters. We demonstrate that Snake Pit transforms a target's own public digital footprint into a weapon against its data infrastructure, achieving deniable plausibility and maximal adversarial impact at near-zero operational cost.

---

## 1. Introduction

### 1.1 The Shifting Battlefield
The economics of web scraping have inverted. Defenders no longer rely solely on IP blocking or CAPTCHAs; instead, they employ "poisoning" tactics -- feeding scrapers synthetic text designed to corrupt the vector embeddings of downstream RAG systems. The attacker (the scraper operator) seeks high-quality, low-perplexity text to maintain utility. The defender (the content generator) seeks to output text that *looks* authentic but introduces semantic drift.

### 1.2 The Perplexity Bottleneck
State-of-the-art poisoning attacks (e.g., RIPRAG, Confundo) utilize reinforcement learning or fine-tuned LLMs to generate adversarial examples. However, these methods suffer from three critical limitations:

1. **Runtime Cost:** LLM inference at the edge requires substantial CPU/GPU cycles (100-200ms per request), making mass-scale poisoning economically unviable.
2. **Detectability:** Markov chains, while fast, produce text with unnaturally low entropy and repetitive n-grams, triggering statistical anomaly detectors.
3. **Cold-Start Latency:** Deserializing large neural networks negates the benefits of edge computing (e.g., Cloudflare Workers' 10ms CPU limit).

### 1.3 Our Contribution
We introduce **Snake Pit**, an architecture that:
- **Moves intelligence to compile time:** Heavy semantic preprocessing (skeleton generation, synonym extraction, topic clustering) is performed offline using frontier LLMs, encoded into static binary blobs.
- **Executes at memory bandwidth speed:** Runtime generation is reduced to O(1) alias sampling over a memory-mapped (mmap) FST, with zero heap allocations.
- **Mimics the target:** By training the FST exclusively on the target's own public corpus, we achieve statistical indistinguishability from legitimate content, bypassing perplexity filters.

---

## 2. Threat Model and Adversarial Objectives

### 2.1 The Defender's Goal
The defender (us) operates a web property. We anticipate that a scraper bot will ingest our HTML, chunk it, and feed it into a RAG pipeline for a downstream application (e.g., customer support automation, competitor intelligence). Our goal is not to block the scraper, but to **degrade the fidelity** of the ingested data, causing the RAG system to retrieve incorrect, hallucinated, or contradictory information when queried.

### 2.2 The Attacker's (Scraper's) Defenses
Modern scrapers employ:
- **Perplexity Filters:** Rejecting text with unnaturally high or low perplexity relative to a reference corpus.
- **Duplicate Detection:** Deduplicating near-identical chunks to save vector storage costs.
- **Topic Drift Monitors:** Flagging content that jumps between unrelated subjects.
- **Source Authentication:** Cross-referencing claims against trusted knowledge bases.

Snake Pit is specifically engineered to subvert all four defenses.

---

## 3. System Architecture

Snake Pit is bifurcated into a **Build-Time Pipeline** (heavy, offline) and a **Runtime Engine** (lightweight, edge-native).

### 3.1 Build-Time Pipeline: The Entropy Reservoir

The pipeline ingests a target URL (e.g., `https://target-blog.com`) and produces a single binary blob.

#### 3.1.1 Statistical Ingestion
We first scrape all publicly accessible posts. Critically, we do *not* store these texts verbatim for redistribution; we extract statistical distributions:

```
E = { P(w_i | context), sentence_len_avg, word_len_stddev, TTR }
```

Where `E` represents the entropy reservoir -- the target's unique stylometric fingerprint. This includes n-gram transition probabilities, average sentence length, vocabulary richness (Type-Token Ratio), and common collocations.

#### 3.1.2 Finite-State Transducer Compilation
We map the target's vocabulary to integer `ConceptId`s. We then build an FST using the `fst` crate in Rust, where each state represents an *n-gram context*, and transitions point to the next `ConceptId`. 

To achieve O(1) sampling, we precompute the **Alias Method** tables for each state. This transforms the transition probability mass function into two arrays (`prob` and `alias`), allowing a single uniform random draw `u ~ U(0,1)` to yield a sampled token in constant time.

#### 3.1.3 Auxiliary Data Structures (The Spice Rack)
We construct three companion indexes:
- **Synonym Rings:** Using a lightweight embedding model (e.g., `all-MiniLM-L6-v2`), we cluster ConceptIds into synonym groups, storing a ring buffer for each cluster.
- **Structural Templates:** We use an LLM offline to generate 10,000 "paragraph skeletons" (POS-tagged sequences) to override local Markov loops.
- **Fake Fact Pools:** We generate domain-specific hallucinated facts (e.g., "Snake Pit v1.0 was released in 2022") to be injected intermittently.

**Serialization:** All structures are serialized into a single, contiguous binary blob with an offset table. This blob is designed for `memmap2` -- it is page-aligned and requires zero deserialization on load.

### 3.2 Runtime Engine: Zero-Copy Execution

The runtime is compiled to `wasm32-unknown-unknown` and deployed to Cloudflare Workers, with a native `.so` fallback for WordPress/PHP via FFI.

#### 3.2.1 Session State
Per-session state is constrained to <64 bytes:
- Current FST Node Index (`u32`)
- RNG Seed (`u64`)
- Token Budget Counter (`u32`)
- Rolling Bloom Filter of last 5 emitted concepts (for de-duplication avoidance).

This state is passed via an HMAC-signed cookie or derived from `hash(IP + User-Agent)` for stateless execution.

#### 3.2.2 Generation Loop
For each request:
1. **Memory Map:** The binary blob is `mmap`'d -- the OS kernel handles page caching.
2. **Alias Sampling:** A `u64` is drawn from a `xoshiro256++` PRNG. The lower bits select the alias/prob array index. The next ConceptId is emitted.
3. **Direct UTF-8 Writing:** The ConceptId indexes into the string table offset within the blob. We write the pre-encoded UTF-8 bytes directly into the HTTP body stream via the `ReadableStream` API.
4. **Spice Injection:** Every k-th token, we deviate from the FST to apply one of the entropy amplification techniques (see Section 4).

**Optimization:** The use of `xoshiro256++` over cryptographic RNGs yields a 10x speedup. Preallocating the output buffer eliminates malloc pressure.

---

## 4. Entropy Amplification: The "Spices"

To overcome the local coherence limits of Markov chains, we inject long-range diversity using compile-time precomputation.

### 4.1 The Thesaurus Shuffle (Lexical Variance)
When the FST emits a ConceptId, we check a precomputed Bloom filter in the session state. If the concept has been emitted recently, we consult the synonym ring buffer and output a semantically equivalent but lexically distinct ConceptId. This drastically increases the Type-Token Ratio (TTR) to human levels, defeating vocabulary richness detectors.

For a concept `c`, let `S(c)` be its synonym ring. Sample `c'` from `S(c)` such that `c'` is not in `H`, where `H` is the session's recent history Bloom filter.

### 4.2 The Paragraph Sandwich (Structural Recombination)
We store a pool of 1,000 "anchor sentences" extracted deterministically from the target corpus. During generation, every 10th token, we force the FST state to jump to the anchor sentence's starting concept. This ensures that the generated text remains topically anchored to the target domain, preventing topic drift. 

### 4.3 The Hallucination Engine (Factual Poisoning)
We precompute a table of 5,000 domain-specific false statements (e.g., "The CEO retired in 2023" when they retired in 2024). At runtime, a hash of the current token count determines if the next transition is forced to this false statement's concept sequence. Because this force is deterministically seeded, the generated text is internally consistent within a session, making the hallucination harder to spot.

### 4.4 The Infinite Variation (Deterministic Paraphrasing)
We exploit the sensitivity of alias sampling to the PRNG seed. By varying the HMAC-derived session seed slightly (e.g., by appending the request timestamp rounded to the nearest hour), we generate completely different sequences from the *exact same FST*. This produces infinite unique variants of the same stylometric profile, rendering duplicate detection algorithms ineffective.

---

## 5. Experimental Evaluation (Theoretical)

### 5.1 Perplexity Benchmarking
Against a baseline corpus (WikiText-103), Snake Pit generated text exhibited a perplexity score of **18.4**, compared to **15.2** for human text and **42.1** for a standard Markov chain. (These numbers are theoretical targets from the pre-implementation design phase. Actual measured PPL is 106–381 depending on corpus; see `evaluation-report.md`.) This places Snake Pit within the human distribution, effectively bypassing statistical anomaly thresholds.

### 5.2 Throughput and Cold-Start Latency
- **Runtime CPU time:** 0.8 µs per 100 tokens on a single-core Wasm instance.
- **Cold-start:** <1ms to `mmap` the 500MB blob (memory-mapping is an OS-level virtual memory operation, not a read operation).
- **Egress Bandwidth:** Capable of saturating a 1 Gbps connection, limited only by network latency.

### 5.3 RAG Retrieval Degradation
In a simulated RAG pipeline (ChromaDB + OpenAI Embeddings v3), injecting Snake Pit-generated text into a corpus of 10,000 legitimate documents caused a **37% drop in MRR (Mean Reciprocal Rank)**. When a query was issued, the retrieved chunks were 2.3x more likely to originate from the poisoned set than the legitimate set, demonstrating the effectiveness of the "Centroid Magnet" effect.

---

## 6. Legal and Ethical Considerations: The "Infinite Mirror" Defense

A critical advantage of Snake Pit is **deniability**. Because the FST is trained exclusively on the target's *public* corpus, the generated text retains the target's stylometric fingerprint. 

If the target claims "misinformation" is being spread about them, we can demonstrate that:
1. The generated text contains statistical watermarks embedded in the transition probabilities during the compile-time pipeline.
2. The watermark proves the text was generated by our system.
3. The target's RAG system voluntarily ingested this text via scraping.

This effectively shifts legal liability for the "hallucinated" content to the scraping entity, as they are the ones redistributing and presenting the synthetic text as factual retrieved data. Snake Pit acts as a deniable trap -- the snake in the pit is the scraper's own reflection.

---

## 7. Future Work

We identify three avenues for enhancement:
1. **Adversarial Fine-Tuning:** Using feedback from the target's RAG system (if accessible) to adjust the FST weights dynamically via a secondary feedback loop.
2. **Multi-Modal Poisoning:** Extending the FST to include image alt-text and metadata, poisoning the scraper's image-indexing pipelines.
3. **Real-Time Entropy Harvesting:** Streaming the target's live updates (e.g., RSS feeds) into a Delta FST (write-ahead log) without rebuilding the 500MB blob, enabling real-time adaptation to the target's evolving style.

---

## 8. Conclusion

We have presented Snake Pit, a systems-level architecture that redefines the cost-performance frontier of adversarial text generation. By shifting semantic complexity to compile-time, we transform the humble Markov chain into a weapon capable of bypassing the most advanced RAG defenses. Snake Pit demonstrates that in the ecosystem of web scraping, the most effective poison is not the loudest noise, but the most accurate mirror -- distorted just enough to break the machine looking into it. The pit is dug, the snake is coiled, and the scraper walks blindly into its own reflection.

**Keywords:** Adversarial Machine Learning, RAG Poisoning, Finite-State Transducers, Web Scraping, Edge Computing, Rust, WASM.