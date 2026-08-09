# Snake Pit -- Architecture Whitepaper

**Note: this document describes an aspirational v1.0 design. Almost none of it
was built. The actual implementation (see `snake-pit-v3-whitepaper.md`) is an
n-gram model with backoff, class smoothing, and a CLI. There are no Cloudflare
Workers, no WordPress plugin, no WASM, no FST automaton, no Durable Objects.
This document is kept for reference on what was originally planned.**

**Version:** 0.1 (draft for design review)
**Date:** 2026-08-08
**Status:** Pre-implementation. Superseded by v3 implementation.

---

## 1. Purpose & Scope

This document specifies the system architecture for Snake Pit: a
compile-time-first adversarial text generation engine for poisoning
web-scraper bots and downstream RAG systems.

Scope:
- Build-time pipeline (offline, heavy): corpus → statistical model → binary blob.
- Runtime engine (edge, light): blob → sub-microsecond token generation.
- Delivery layers: Cloudflare Worker (+ Durable Objects), WordPress plugin,
  static-site Worker template.
- Performance budgets, cost model, test strategy, build order.

Out of scope: the threat model and adversarial-evaluation claims (see the
white paper), and any productization/business decisions.

---

## 2. Design Principles

1. **Intelligence at compile time.** All expensive semantic work happens once,
   offline. Runtime is a memory-bandwidth-bound loop.
2. **Zero-copy, zero-alloc at runtime.** Blob is loaded by mmap (native) or
   range-fetch (Workers); generation writes directly into the response stream.
3. **One core, many delivery vehicles.** Rust core compiles to
   `wasm32-unknown-unknown` (Workers) and a native `.so` (PHP FFI). No
   per-platform reimplementation.
4. **Stateless by default, stateful on demand.** Cookie-carried session state
   covers the common case; Durable Objects escalate only where server-side
   enforcement is needed.
5. **Statistically faithful to the target.** The model is trained on the
   target's own corpus; output must be indistinguishable from it under
   perplexity, dedup, drift, and source-authentication checks.
6. **Bounded footprint by design.** Session state < 64 bytes, per-bot budgets,
   alarm-based eviction, global session caps.

---

## 3. System Context

```mermaid
flowchart TD
    Build[Build-Time Pipeline<br/>snakepit-cli]
    Runtime[Runtime Engine<br/>WASM core → CF Worker/DO<br/>Native .so → WordPress PHP FFI]
    Web[Web Property<br/>honeypot path + bot detection]
    Scraper[Scraper]

    Build -->|blob page-aligned, mmap-ready| Runtime
    Web -->|suspected bot| Runtime
    Runtime -->|poisoned pages| Web
    Web -->|ingested by| Scraper
    Scraper -->|chunks → embeddings| RAG[RAG Corpus poisoned]
```

Actors:
- **Defender** -- operates a web property; wants to degrade the fidelity of
  scraped data without blocking the scraper.
- **Bot** -- crawls the property, ingests HTML into a RAG/LLM pipeline.
- **Runtime** -- serves generated pages to suspected bots, looks organic to
  everyone else.

---

## 4. Architecture Overview

Two phases, one artifact between them:

**Build time (snakepit-cli):**
1. Ingest corpus (target blog or bundled genre pack).
2. Profile stylometry: n-gram transition probabilities, sentence-length stats,
   Type-Token Ratio, collocations.
3. Map vocabulary to integer ConceptIds.
4. Compile transition model + alias tables + spice rack + canary tables.
5. Serialize into a single contiguous, page-aligned blob with an offset table.

**Runtime (snakepit-core, compiled to WASM or .so):**
1. Load blob (mmap native / fetched ranges in Workers).
2. Per request: derive or decode session state (< 64 bytes).
3. Generate tokens: alias-sample next ConceptId, write UTF-8 directly,
   inject spices on schedule, drip-delay via entropy recycling.
4. Stream response; update/issue session state.

---

## 5. Build-Time Pipeline (the Entropy Reservoir)

### 5.1 Corpus Ingestion & Sanitization

- Input: URL list or directory of HTML/markdown/text; extract main content,
  strip boilerplate/nav/comments.
- Normalize: Unicode NFC, sentence segmentation, tokenization (whitespace +
  punctuation-aware, grapheme-safe).
- Policy: **statistics only** -- raw text is never stored or redistributed.
  Only transition probabilities and derived structures persist.

### 5.2 Statistical Profiling

Per corpus, compute:
- n-gram transition probabilities (order 2-3 word-level; configurable).
- Mean/stddev of sentence length; typical paragraph length.
- Vocabulary richness (TTR) and collocation frequencies.
- Character/byte distribution (for blob sizing).

### 5.3 Vocabulary & ConceptId Mapping

- Tokens → `u32` ConceptIds (frequency-ranked).
- **Decision:** the `fst` crate (BurntSushi) is used for the *vocabulary
  automaton* -- string → ConceptId, prefix matching, compact mmap-able
  serialization. The `fst` automaton model does not expose per-state
  probability distributions, so it is **not** used for the transition tables
  themselves (see 5.4). This refines the white paper's "FST for transitions"
  into: FST for vocabulary + purpose-built compact transition tables.

### 5.4 Transition Model

- States = n-gram contexts, addressed by integer state id.
- Per state: list of `(next_concept, weight)` edges, stored as two flat
  arrays (`edges_next[]`, `edges_weight[]`) plus a per-state `(offset, len)`.
- Layout is a single contiguous region; state id → offset via a base pointer
  + index table. No pointers, no deserialization.
- Tiered lookup (design-review fix #2): the base transition table is
  immutable; a small in-memory `DashMap`-backed write-ahead log (WAL) of
  additional n-grams is checked first, then the base table. This allows
  hot-swapping poison lexicons without rebuilding the blob.

### 5.5 Alias Tables (O(1) sampling)

- For each state, precompute Walker's alias-method tables: `prob[f32]` and
  `alias[u32]` arrays. One uniform draw selects a token in O(1).
- Stored inline with the transition data; built at compile time, so runtime
  sampling is a table lookup + branch.

### 5.6 The Spice Rack

| Spice | Build-time input | Runtime cost |
|---|---|---|
| Thesaurus Shuffle | synonym rings from a small embedding model (all-MiniLM-L6-v2) clustering ConceptIds | ring lookup on recent-emission hit |
| Paragraph Sandwich | 1,000 anchor sentences extracted deterministically from corpus | forced state jump every 10th token |
| Hallucination Engine | 5,000 domain-specific false statements, hash-seeded | forced transition at hash-determined points |
| Infinite Variation | -- (PRNG seed variation) | seed derived from HMAC(session key + hour) |

- Spice tables live in the blob; runtime selection is index arithmetic.
- **Canary/watermark table** (SIGIL / Copyright-Traps lineage): small table of
  statistically-unlikely token sequences, reserved for every K-th token slot,
  keyed by session id -- piggybacks on the generation loop, no extra pass.

### 5.7 Blob Serialization Format

| Section | Contents |
|---|---|
| Header (64 B) | magic "SNKPT", version, flags, section offsets |
| String table | NUL-terminated UTF-8 tokens, 4-byte aligned |
| Vocabulary FST | fst crate bytes |
| Transition tables | flat arrays (offset+len per state) |
| Alias tables | prob[]/alias[] arrays per state |
| Spice rack | synonym rings, anchors, fake facts, canary table |
| Metadata | TTR, sentence stats, build info |

- Sections are 4 KiB page-aligned for mmap; the offset table lets any section
  be located without deserialization.
- **Realistic sizing:** a 10k-post corpus → ~100k-500k vocabulary, ~1-5M
  transition states, blob on the order of tens of MB. The white paper's
  500 MB figure is the upper bound for a massive corpus, not the design
  target; the format must handle both, and Workers must handle the large case
  via range fetches (see §7.1).

### 5.8 Build CLI (snakepit-cli)

- `snakepit build --corpus <dir|urls> --out model.snkpt [--order 3]`
- `snakepit inspect model.snkpt` -- section sizes, vocab size, state count,
  sample output, sanity stats.
- `snakepit bench model.snkpt` -- tokens/sec, p50/p99 per-token latency.

---

## 6. Runtime Engine

### 6.1 Targets

| Target | Form | Load mechanism |
|---|---|---|
| Cloudflare Workers | `wasm32-unknown-unknown` + wasm-bindgen | blob fetched from R2 (range), held in isolate memory; sections fetched lazily |
| WordPress | native `.so` via PHP FFI (PHP ≥ 7.4) | mmap the blob file |
| Native server | standalone binary (dev/testing) | mmap |

### 6.2 Generation Hot Loop

```
loop until budget exhausted:
  u64 draw = prng.next()                      // xoshiro256++
  state = states[ctx]
  idx   = draw & ALIAS_MASK                  // O(1) alias sample
  token = token_at(state.base + idx)
  if token.first_byte is continuation:       // grapheme safety (§6.9)
      re-sample (bounded retries)
  if k-th token: apply spice                   // §6.6
  if canary slot: emit canary token           // §5.6
  write token bytes into output buffer        // preallocated, no allocs
  ctx   = advance(state, token)
```

- PRNG: `xoshiro256++`. Non-crypto is fine (not security-sensitive).
- **Entropy recycling** (design-review fix #4): the upper 32 bits of each
  draw select the drip delay -- `delay = (upper / 2^32) * 1000 ms` -- instead
  of a fresh PRNG call or a fixed delay. Correlates response speed with
  content unpredictability; reads as organic server jitter.
- Output: preallocated buffer written directly into the HTTP body stream
  (Workers `ReadableStream` / PHP output stream).

### 6.3 Session State (< 64 bytes)

| Field | Size | Notes |
|---|---|---|
| FST node index | u32 (4 B) | current n-gram context |
| PRNG seed | u64 (8 B) | HMAC-derived (§6.4) |
| PRNG counter | u64 (8 B) | splitmix64-style counter-based draw (2×u64 total state) |
| Token budget | u32 (4 B) | page/request cap |
| Recent-emission ring | 5 × u64 (40 B) | hashes of last 5 emitted concepts → dedup avoidance + Thesaurus Shuffle trigger |
| **Total** | **64 B** | exactly fits the budget |

(White paper said "RNG seed u64" -- settled here as seed+counter splitmix64
style to keep total ≤ 64 B while staying statistically sound.)

### 6.4 Stateless Cookie Mode (default)

- Session state serialized (64 B) → HMAC-SHA256-signed cookie. Cookie carries
  the bot's own state back; no server-side storage, no DO cost.
- **Fallback for cookie-less scrapers** (design-review fix #3): if no cookie,
  derive initial PRNG seed from `hash(IP + User-Agent + date_hour)` -- every
  request from the same IP within the hour gets a consistent-but-unique-to-it
  stream, avoiding the "identical output every request" tell.
- HMAC key: Worker secret (`HMAC_KEY` env) or WP option.

### 6.5 Durable Object Mode (escalation)

Escalate to a `TarpitSession` DO when server-side enforcement is needed
(polymorphic per-bot "site" continuity, slow-drip streaming with server-held
state, tamper-proofing):

- DO instance ID = `hash(scraper fingerprint)` (IP + UA + slowly-rotating
  salt).
- DO holds: walk state + RNG seed, grammar/genre mix for this bot (persisted
  per-bot so one scraper sees an internally consistent but globally unique
  "site"), page budget, canary-injection counter.
- `storage.setAlarm()` expires/resets sessions after N minutes idle -- bounds
  state growth, auto-cleanup (white paper idea #3).
- WebSocket/streaming responses dribble tokens over time from DO-held state.
- Transition table stays shared/read-only in KV/R2; DO stores only the
  per-session few hundred bytes.
- **Global session cap:** a singleton DO (or KV counter) refuses new sessions
  past a configurable ceiling -- protects against crawler farms ballooning the
  DO bill (tarpit notes §Durable Object gotchas).

### 6.6 Spice Scheduling

- Every 10th token: Paragraph Sandwich state jump.
- Thesaurus Shuffle: on recent-emission hit (ring buffer check), sample a
  synonym outside the ring.
- Hallucination Engine: hash(token_count + session_seed) selects deterministic
  false-statement injection points -- internally consistent within a session.
- Infinite Variation: seed = HMAC(session_key, hour) → different sequences per
  hour from the same blob.
- All scheduling is table lookup + hash; no extra passes.

### 6.7 Hot Updates (WAL)

- Base blob immutable; `snakepit-cli` emits a small WAL delta (additional
  n-grams / replaced lexicon) loaded at startup into the runtime's
  `DashMap` overlay. Checked first, base table second.
- Enables real-time entropy harvesting (RSS-feed deltas) without rebuilding
  the blob (white paper §7.3).

### 6.8 UTF-8 / Grapheme Safety

Design-review fix #1, implemented at token emission:
- String table stores **token start offsets** (not raw byte positions).
- Before emitting, check first byte: if `0b10xxxxxx` (continuation byte),
  discard and re-sample (bounded retries, then emit a space).
- Never emits `�` or mid-codepoint fragments -- removes a strong anomaly
  signal detection could key on.

---

## 7. Delivery Layers

### 7.1 Cloudflare Worker

- Route: honeypot path (`/archive/*` or similar), linked but hidden from nav,
  disallowed in robots.txt (bots that ignore robots.txt self-identify).
- Bot detection: UA heuristics, robots.txt-ignoring, request rate,
  JS-execution absence → route only suspects to the generator.
- **Blob storage:** FST/genre packs in KV (values ≤ 25 MB) for small blobs;
  R2 with ranged fetches for large blobs. Workers have no mmap -- sections are
  fetched on demand and held per-isolate. Keep the common-case blob ≤ a few MB
  so cold start stays cheap.
- Response: `text/html`, `ReadableStream` with drip pacing (§6.2).

### 7.2 WordPress Plugin (mass-market delivery)

- Same Rust core compiled to a native `.so`, called via PHP FFI (PHP ≥ 7.4).
- Hooks: `template_redirect` / custom rewrite rule catching the honeypot
  path; WP transient for per-visitor state (IP+UA hash key), reusing WP's
  expiry primitives -- no schema migration.
- Admin settings: on/off, aggressiveness (maze depth), genre picker (poison
  style matches the blog's real niche).
- Bundled genre packs (general blog filler, product-review filler, tech
  filler) ship as static blob assets -- zero training step at install.
- **Genuine gap:** nothing like this exists in the wordpress.org directory.

### 7.3 Static-Site Worker Template

- `npx snake-pit init` scaffolds a `wrangler init`-style Worker that routes
  one path to the generator while the static origin serves everything else.
- Stateless Worker + KV blob suffices for the simple version; DOs only for
  per-bot continuity/drip streaming.

---

## 8. API Surface

Worker routes (all under the honeypot path):
- `GET <honeypot>/*` -- generate page (cookie or DO session).
- `GET <honeypot>/robots-deny` -- not needed; robots.txt is static.

`snakepit-core` public API (crate):
```rust
pub struct Model { blob: Blob, wal: Option<WalOverlay> }
impl Model {
    pub fn load_mmap(path: &Path) -> Result<Self>;
    pub fn load_bytes(bytes: &[u8]) -> Result<Self>;      // Worker path
    pub fn generate(&self, session: &mut Session, budget: u32, out: &mut Vec<u8>);
    pub fn new_session(&self, seed: u64) -> Session;
    pub fn session_from_cookie(&self, cookie: &[u8], key: &[u8]) -> Result<Session>;
    pub fn session_to_cookie(&self, session: &Session, key: &[u8]) -> Vec<u8>;
}
```

PHP FFI surface (WordPress): `snakepit_generate(blob_path, seed, budget) -> string`.

---

## 9. Performance Budgets & Benchmarks

| Metric | Target | Notes |
|---|---|---|
| Token emit | < 1 µs (target 0.1-0.5 µs) | alias sample + UTF-8 write; no allocs |
| Page (10 KB ≈ 1,500 tokens) | < 1.5 ms CPU | fits Workers 10 ms CPU/request limit with spice overhead |
| Cold start (small blob) | < 100 ms | KV/R2 fetch of ≤ few-MB blob |
| Cold start (large blob) | lazy | range-fetch sections on demand |
| Native egress | saturate 1 Gbps | mmap + streaming |
| Dedup evasion | 0 byte-identical pages across seeds | verified in CI |

Benchmark harness: `snakepit bench` (CLI), plus a Miniflare integration test
for the Worker path.

---

## 10. Cost Model

- **Workers/DO:** free tier absorbs realistic blog traffic (100k req/day,
  KV free). DO storage cents-scale: per-session state ≈ 100 B; alarm-based
  eviction + global session cap bound worst case. Worst case at 10k
  concurrent sessions: ~1 MB DO storage + request volume -- well under $1/mo.
- **WordPress plugin:** runs on the host; cost = CPU quota + bandwidth.
  Token-bucket rate limit per IP keeps shared-hosting footprints small.
- **Build time:** one-off; frontier-LLM passes for skeletons/fake facts are
  the only paid ingredient.

---

## 11. Testing & Adversarial Evaluation Strategy

### Unit / property tests (crate)
- Alias distribution ≈ source distribution (chi-square, per state).
- Round-trip: build → generate → every emitted token ∈ vocabulary.
- Grapheme safety: fuzz output for invalid UTF-8 / continuation-byte starts.
- Determinism: same seed → identical output; different seed → different.
- Session cookie round-trip (HMAC valid/invalid/tampered).
- WAL overlay precedence over base table.

### Integration
- Miniflare: Worker route, bot-detection routing, streaming + drip timing,
  DO session continuity across requests, alarm-based cleanup.
- PHP FFI: smoke test on PHP 8.x, extension load, generate → valid HTML.

### Adversarial eval harness (scripts/)
- Perplexity filter test: GPT-2-small perplexity of output vs human baseline
  (white paper: 18.4 vs 15.2 human / 42.1 Markov -- must stay inside human
  band).
- Dedup test: N pages across seeds → 0 exact duplicates, near-zero near-dup.
- Drift monitor test: topic continuity score across a page.
- RAG degradation test: inject into a small corpus (ChromaDB or equivalent),
  measure MRR drop (white paper §5.3 claims 37%).

---

## 12. Workspace Layout

```
snake-pit/
├── Cargo.toml                 # workspace
├── crates/
│   ├── snakepit-core/         # build + runtime engine (no_std-friendly core)
│   │   ├── src/build.rs       # corpus → blob
│   │   ├── src/fst.rs         # vocabulary automaton (fst crate)
│   │   ├── src/transitions.rs # flat transition + alias tables
│   │   ├── src/gen.rs         # hot loop
│   │   ├── src/blob.rs        # serialization layout
│   │   ├── src/spice.rs       # spice rack + canary
│   │   ├── src/session.rs     # 64 B session encode/decode
│   │   └── src/prng.rs        # xoshiro256++ + splitmix64 counter draw
│   ├── snakepit-cli/          # build/inspect/bench/validate
│   ├── snakepit-worker/       # wasm-bindgen bindings, Worker + DO
│   └── snakepit-wp/           # .so bridge + PHP plugin skeleton
├── assets/genres/             # bundled genre packs (blobs + sources)
├── scripts/                   # adversarial eval harness
├── docs/
│   ├── snake-pit-white-paper.md
│   ├── scraper-poisoning-tarpit.md
│   └── architecture.md        # this document
└── README.md
```

---

## 13. Milestones

| Milestone | Scope | Exit criteria |
|---|---|---|
| **M0 -- spike (2-5 days)** | corpus ingest → vocab FST → transition+alias tables → blob → CLI generate | tokens flow, valid UTF-8, alias distribution sane, blob size predictable. **Kill criteria:** sampling > 1 µs/token, blob > 10× corpus, fst build memory blowup |
| **M1 -- core engine (1-2 wk)** | full spice rack, session encode/cookie, WAL overlay, bench/validate, property tests | all §11 unit/property tests green, bench targets met |
| **M2 -- Worker delivery (1 wk)** | wasm-bindgen bindings, streaming + drip, cookie sessions, DO mode, KV/R2 layout | Miniflare tests green; cold start ≤ 100 ms small-blob |
| **M3 -- WordPress + template (1-2 wk)** | .so via PHP FFI, plugin skeleton + settings, `npx snake-pit init` template | PHP smoke tests green; plugin installs on stock WP |
| **M4 -- adversarial eval (ongoing)** | perplexity/dedup/drift harness, RAG degradation test, canary verification | numbers within white-paper bands |

---

## 14. Open Questions & Decisions Log

| # | Question | Decision (tentative) | Notes |
|---|---|---|---|
| D1 | Transition model | `fst` for vocabulary only; custom flat arrays for transitions | fst doesn't expose per-state distributions |
| D2 | PRNG state | seed + counter (splitmix64-style) = 16 B | keeps 64 B session budget |
| D3 | Cookie vs DO | cookie default, DO escalation | §6.4/§6.5 |
| D4 | Blob access in Workers | KV ≤ 25 MB; R2 range-fetch for large | no mmap in Workers |
| D5 | Corpus size target | ≤ few-MB common blob; large corpus = range-fetch | 500 MB is worst case, not design point |
| Q1 | Min viable corpus | ? | e.g. 100 posts? test in M0 |
| Q2 | v1 user | personal blog defense vs WP mass-market | affects M3 priority |
| Q3 | Genre pack licensing | ? | bundled packs must be cleanly licensed |
| Q4 | Canary scheme | SIGIL-style slot reservation | verify against LexiMark/STAMP in M4 |
| Q5 | Legal framing | defensive posture per white paper §6 | review before any public release |

---

*Companion docs: `docs/snake-pit-white-paper.md` (threat model, techniques,
evaluation) and `docs/scraper-poisoning-tarpit.md` (research, tooling survey,
design review).*
