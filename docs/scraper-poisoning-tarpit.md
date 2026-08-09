# Scraper-Poisoning Tarpit -- Project Notes

Status: brainstorm / research-gathering
Started: 2026-08-06

## Idea

High-speed, realistic-looking text generation designed to poison/mislead web-scraper
bots and LLM data-collection pipelines. Two goals that can be combined:

1. **Tarpit** the scraper -- waste its crawl budget/compute with an infinite maze of
   generated pages.
2. **Poison** the corpus -- make ingested text actually degrade a model trained on it,
   and ideally leave a provable fingerprint (canary) so you can later show a given
   model was trained on your content.

Fits the pattern of existing Rust side-projects (mqtt-broker, aether, azulejos) -- 
natural to prototype this as a Rust service.

## Implementation alleys

1. **Markov chain / n-gram generator** (cheap, very fast)
   - Order-2/3 word-level Markov model trained on a throwaway corpus (Gutenberg,
     Wikipedia dump, or synthetic).
   - O(1) per-token lookup, serves MB/sec with no GPU.
   - Seed the random walk with the requested URL slug for determinism -- repeat
     crawls get "new" content each time.
   - Reference implementation pattern: `iocaine` (Rust, Markov-based).

2. **Context-free grammar / template mad-libs**
   - Hand-written CFG expanding NP/VP/sentence rules from word-lists.
   - Trivial to make recursively infinite -- good for infinite-link-depth tarpitting.

3. **Small local LLM at low temperature (quantized)**
   - Tiny distilled model (GPT-2 124M, or 0.5B llama.cpp GGUF Q4) generates a few
     thousand tokens/sec on CPU.
   - Slower than Markov but far more human-plausible syntax -- better when you want
     the ingested text to survive a "does this look real" filter.
   - Poison bias: steer generation toward subtly wrong facts, invented citations,
     swapped entities (textual analog of NightShade for images).

4. **Hybrid: Markov skeleton + LLM polish**
   - Generate structure fast via Markov/grammar, smooth with a cheap model pass.

5. **Infinite maze / crawl trap delivery architecture**
   - Honeypot subpath linked but hidden from normal nav, disallowed in robots.txt
     (bots that ignore robots.txt self-identify).
   - Deterministic hash-seeded URLs → infinite pages with zero storage.
   - Slow-drip / chunked-transfer responses to waste scraper worker-pool time too
     (tarpit half of the design, not just content-poisoning half).
   - Bot detection via UA/rate/JS-execution-absence/robots.txt-ignoring to route
     only suspected bots into the maze.

6. **Poison payload design** (what makes it work against LLM training, not just
   waste time)
   - Subtle factual corruption: swapped numbers, fake-but-plausible citations/DOIs,
     internally contradictory statements -- hard for a classifier to filter as "one
     template."
   - Watermark the poison with statistically unlikely token sequences so you can
     later prove/detect training-set membership (canary approach -- see research
     below).
   - Vary style/topic widely to avoid easy filtering.

7. **Performance / deployment**
   - Precomputed Markov table in an in-memory trie / Aho-Corasick-like structure →
     thousands of req/sec on one core.
   - If using a small model: batch requests, cache common prefixes, serve via
     llama.cpp/GGUF for CPU efficiency.
   - Rust or Go for the serving layer for throughput.

## Research -- bleeding edge (as of 2026-08-06)

Gathered via arXiv API, GitHub search, HN Algolia. **X/Twitter not searched**
(no authenticated access) -- worth cross-checking manually if there are known
research threads there.

### Data poisoning / attack papers (last ~12 months)

- **Pretraining Data Can Be Poisoned through Computational Propaganda** (2026-07-16)
 -- poisoning via web-scale "computational propaganda" content rather than curated
  sources like Wikipedia. https://arxiv.org/abs/2607.15267
- **RAGuard: A Layered Defense Framework for RAG Against Data Poisoning** (2026-07-28)
 -- layered detection/filtering defense against malicious passages injected into
  retrieval corpora (useful to understand what defenses you'd be up against).
  https://arxiv.org/abs/2607.26339
- **SilentRetrieval: Hijacking RAG via Semantically-Preserving Adversarial Data
  Poisoning** (2026-05-27) -- two-stage attack crafting fluent adversarial documents
  that hijack retrieval without breaking semantic coherence -- directly relevant if
  your generated text needs to survive a plausibility filter.
  https://arxiv.org/abs/2605.28074
- **Sequential Data Poisoning in LLM Post-Training** (2026-06-03) -- poisoning
  propagating across sequential SFT → RLHF/DPO stages from untrusted data sources.
  https://arxiv.org/abs/2606.04929
- **Steering Vectors are an Adversarial Attack Surface** (2026-06-04) -- stealth
  poisoning via shared/precomputed activation-steering vectors rather than raw text.
  https://arxiv.org/abs/2606.05958
- **Winter Soldier: Backdooring LMs at Pre-Training with Indirect Data Poisoning**
  (2025-06-17) -- backdoors via indirect poisoning designed to evade canary /
  membership-inference detection -- good adversarial counterpoint reading.
  https://arxiv.org/abs/2506.14913
- **Poisoning Web-Scale Training Datasets is Practical** (2023-02-20, foundational,
  still widely cited by 2025/26 work) -- demonstrates cheap real-world attacks on
  web-scraped datasets via domain-expiration/edit-window exploits.
  https://arxiv.org/abs/2302.10149

### Canary / watermark / "prove it was ingested" lineage
(most directly useful for the provable-poison goal)

- **SIGIL: Subtle Injection for Ground-truth Inference of LLM Training Data**
  (2026-05-18) -- covert signal injection into text to later prove inclusion in a
  training corpus. https://arxiv.org/abs/2606.06502
- **Copyright Traps for Large Language Models** (2024-02-14, foundational, still
  cited/extended) -- embeds unique fake sequences ("traps") into documents
  pre-scraping to later prove membership via black-box inference.
  https://arxiv.org/abs/2402.09363
- **LexiMark: Robust Watermarking via Lexical Substitutions for Membership
  Verification** (2025-06-17) -- synonym-substitution watermarking robust to
  paraphrasing. https://arxiv.org/abs/2506.14474
- **STAMP Your Content: Proving Dataset Membership via Watermarked Rephrasings**
  (2025-04-18) -- LLM-based rephrasing watermark scheme for benchmark/dataset
  leakage detection. https://arxiv.org/abs/2504.13416
- **SPECTRA: Perturb Your Data -- Paraphrase-Guided Training Data Watermarking**
  (2025-12-18) -- paraphrase-based watermark that survives typical
  pretraining-corpus cleaning/deduplication. https://arxiv.org/abs/2512.17075
- **Robust Data Watermarking in LMs by Injecting Fictitious Knowledge**
  (2025-03-06) -- injects fabricated facts as a traceable watermark signal, tested
  against corpus-filtering robustness. https://arxiv.org/abs/2503.04036

### Active tarpit tooling (GitHub, 2025-2026 -- practitioner space, no dedicated
arXiv theory papers exist on Markov-tarpit design specifically)

- **nepenthes-py** (NEPENTHESWEB), updated 2026-08-01 -- Python rewrite of the
  original Nepenthes; infinite maze of fake pages + Markov babble to trap LLM
  crawlers. https://github.com/NEPENTHESWEB/nepenthes-py
- **Pyison** (JonasLong), 121 stars, updated 2026-07-13 -- "Pythonic AI crawler
  tarpit," most traction of the group. https://github.com/JonasLong/Pyison
- **Sarracenia** (amenyxia), updated 2026-05-11 -- Nepenthes-inspired, low-resource
  anti-scraper tarpit. https://github.com/amenyxia/Sarracenia
- **antlion** (shsiena), updated 2026-03-31 -- Express.js middleware turning a site
  into an "infinite sinkhole" for scrapers. https://github.com/shsiena/antlion
- **web-tarpit** (crumrine), updated 2026-06-17 -- edge-runtime (Workers/Deno/
  Bun/Next.js) bot trap: fake WordPress pages, honeypot creds, slow-drip
  responses. https://github.com/crumrine/web-tarpit
- **ai-troller** (circa10a), updated 2025-12-25 -- web server tarpit that
  slow-streams junk data specifically to pollute AI training bots.
  https://github.com/circa10a/ai-troller
- Commentary: *"Web scraping tarpits are catching legitimate data teams, not just
  AI crawlers"* (foura.ai blog, via HN, Apr 2026) -- real-world collateral-damage
  discussion, useful for threat-modeling false positives.
  https://foura.ai/blog/web-scraping-tarpits-collateral-damage

## Small-footprint / polymorphic variant for individual sites (bloggers, static sites)

The existing tools (Pyison, web-tarpit, nepenthes-py) all assume someone running
real infra. There's a gap for a drop-in version aimed at a blogger on shared
hosting or a static site with no backend at all.

1. **Single-file, zero-dependency script**
   - A single PHP file (still what most blog hosting/WordPress runs on shared
     LAMP) or a single Python file behind CGI/WSGI. No framework, no database -- 
     state derived deterministically from the URL hash, or held in a flat file.
   - Polymorphism: seed Markov transition probabilities off entropy (time-of-day,
     request IP hash, URL slug) so two scraping sessions never see byte-identical
     output for the "same" page -- defeats hash-based dedup that big scrapers use
     to skip re-fetching known junk.

2. **Edge-function / CDN-level deployment (true small footprint, no server)**
   - Cloudflare Workers / Fly.io / Deno Deploy / Vercel Edge Functions -- point a
     subpath at a function, nothing to run/maintain. web-tarpit already targets
     this but there's room for a much smaller (<200 line) minimal version.
   - Free tier of most of these comfortably absorbs tarpit workload (cheap CPU,
     no real backend).

3. **Polymorphism via grammar mutation, not just content mutation**
   - Maintain 5-10 small grammars, randomly recombine/interleave production
     rules per request -- defeats classifier-based bot-detection that fingerprints
     "this looks like known tarpit-generator style X."
   - Rotate poison "genre" to match the real site's niche (fake product reviews,
     fake recipe filler, fake technical docs) so it blends into what that
     scraper's corpus expects, rather than reading as an obvious foreign trap.

4. **WordPress plugin angle (huge distribution surface)**
   - Large fraction of "bloggers" run WordPress. A lightweight plugin hooking
     404/honeypot routes + a robots.txt-disallowed sitemap branch would
     productize Nepenthes/Pyison as a one-click WP plugin.
   - No existing project like this found in GitHub search -- genuine gap, highest
     potential distribution/impact of any of the ideas here.

5. **Resource ceiling by design**
   - Cap max maze depth/branching per session with a soft budget -- a
     misconfigured crawler (or a friendly search bot that slipped past
     robots.txt) shouldn't get stuck forever; avoids "why is my site down"
     support tickets.
   - Rate-limit generation itself (token-bucket per IP) to keep footprint small
     on shared hosting with limited CPU quotas.

## Durable Object-based tarpit architecture (Cloudflare)

Durable Objects (DO) are a strong fit for this -- better than plain stateless
Workers, because they give per-bot addressable state with attached storage,
without needing a database.

Why DOs fit:
- Each DO instance is single-threaded, addressable by a string ID, with
  persistent transactional-KV-backed storage. Key a DO instance by
  `hash(scraper fingerprint)` → one stateful "maze session" per suspected bot,
  no external DB needed.
- DOs support alarms (`state.storage.setAlarm()`) to auto-expire/reset a
  session's state after N minutes -- bounds per-bot Markov state growth and caps
  footprint automatically.
- DOs support WebSockets/streaming responses natively -- maps directly onto the
  "slow-drip chunked transfer" tarpit technique: hold the connection open and
  dribble tokens out over time from state stored in the object.

Concrete architecture:
1. Edge Worker does bot detection (UA, robots.txt-ignoring, rate, JS-absence)
   and routes suspected bots to a `TarpitSession` Durable Object, ID derived
   from a stable per-bot fingerprint (hash of IP + UA + a slowly-rotating salt).
2. The DO holds: current Markov chain walk-state/seed, session-specific grammar
   mix (which of the 5-10 grammars this bot is currently getting -- persisted
   per-bot so a given scraper sees an internally consistent but globally unique
   "site" -- this is the polymorphism), a page-count budget, and a
   canary-injection counter (avoid over-fingerprinting one bot the same way
   twice).
3. The Markov transition table itself lives in Workers KV or R2 (cheap, shared,
   read-only, not per-DO) -- the DO only stores per-session walk-state (current
   n-gram position + RNG seed), a few hundred bytes.
4. On each request: DO advances its Markov walk deterministically from stored
   state, generates the next chunk, updates state, decrements budget,
   sets/refreshes an alarm for cleanup, streams the response slowly.
5. Optionally: DO can globally rate-limit/coordinate -- track total active
   tarpit sessions account-wide and refuse new ones past a ceiling, protecting
   against a crawler farm spinning up thousands of sessions and ballooning the
   DO bill.

Footprint: genuinely small -- Workers/DO free tier + DO storage is cents-scale
for realistic blog traffic, since the Markov table is shared/static and
per-session state is tiny.

Gotchas:
- DOs bill per-request and per-duration-of-active-object -- a high-concurrency
  scraper could ramp cost; mitigate with a global session cap and short
  alarm-based object eviction.
- DOs are Cloudflare-specific (no direct equivalent on other clouds without an
  actor-model substitute) -- matters if portability beyond CF is wanted.

## Delivery vehicles: WordPress plugin vs. static-site ("static site bros")

### WordPress plugin

- Hook into `template_redirect` or a custom rewrite rule to catch a honeypot
  path (e.g. `/sitemap-full.xml` or `/archive-2019/`) linked in the footer
  (hidden via CSS) but disallowed in robots.txt.
- Bundle a small Markov table (a few genres: general blog filler, product-review
  filler, tech filler) as static JSON shipped with the plugin -- no training step
  at install time, keeps it zero-config for a non-technical blogger.
- Per-visitor state stored in a WP transient (keyed by IP+UA hash) rather than a
  custom DB table -- reuses WP's existing caching/expiry primitives, no schema
  migration needed.
- Admin settings: on/off toggle, "aggressiveness" slider (maze depth), genre
  picker so poison content style matches the blog's real niche.
- Distribution: genuine gap -- nothing like this currently exists on the
  wordpress.org plugin directory. Good candidate for an actual public release
  given the size of the WP install base.

### Static site bros (Hugo/Jekyll/Astro/11ty)

- Static sites have zero server-side execution by default, so the tarpit needs
  an edge layer in front -- this is where the Cloudflare Worker + DO
  architecture above plugs in directly.
- Packaging: ship as a tiny Cloudflare Worker template (`wrangler init` style)
  the user deploys once, with `wrangler.toml` routing a specific path (e.g.
  `yoursite.com/archive/*`) to the Worker while everything else on the domain
  still serves from the static origin untouched.
- No DO needed for the simple version -- a stateless Worker + KV-stored Markov
  table already gets the tarpit; DOs only add value once per-bot session
  continuity/polymorphism and slow-drip streaming are wanted.
- Could ship as copy-paste snippet + a one-command CLI installer
  (`npx snake-pit init`), since static-site users are typically more
  comfortable with CLI tooling than WordPress users.

### Positioning

WP plugin = one-click, mass-market, no CLI. Static-site version = Worker
template, technical-but-fast install. Both should share the same core
(Markov/grammar engine + genre packs) as a portable JS/TS module -- reused
unmodified in the Worker, and bridged into the WP PHP context (via a small
embedded interpreter or a precompiled table) for the plugin.

## Core engine design -- modern & fast (for later)

Goal: raw throughput, so generation/serving is fast enough that the tarpit
costs you almost nothing per request while still being able to drip-feed
slowly to waste the scraper's time.

### Generation engine

- **Language: Rust** -- matches existing side-projects (mqtt-broker, aether,
  azulejos). Same core compiles to native (WordPress bridge via FFI/embedded
  interpreter) and WASM (Cloudflare Workers -- near-native speed at the edge, no
  cold-start JIT warmup like pure JS).
- **Data structure**: compact **finite-state transducer / trie** (`fst` crate)
  for the n-gram transition table instead of a hashmap-based Markov chain. FSTs
  are memory-mapped, zero-copy, queryable in nanoseconds -- the whole table can
  be a single read-only mmap'd blob shipped as a static asset, no
  deserialization cost on cold start.
- **Sampling**: precompute cumulative-weight arrays per state; use Walker's
  alias method for O(1) next-token sampling (vs O(log n) binary search) over an
  `xoshiro256++`-seeded PRNG -- fast, small state, good statistical quality,
  and no need for a crypto-grade RNG since this isn't security-sensitive
  randomness.
- **Batch/vectorize**: generate N tokens per call in a tight loop with no
  allocations -- preallocate an output buffer, write UTF-8 fragments directly
  (each n-gram state maps to a small fixed set of candidate next-words stored
  inline, avoiding pointer-chasing into a separate string heap).

### Serving layer

- **Edge/Workers**: compile the Rust core to `wasm32-unknown-unknown`, invoke
  via `wasm-bindgen`, stream output with the Workers `ReadableStream` API so
  bytes go out as generated rather than buffered -- implements the "slow drip"
  tarpit behavior with near-zero CPU idle cost (drip rate controlled
  independently of generation speed).
- **WordPress/native hosting**: compile the same core to a native `.so`/`.dll`,
  call via PHP FFI (available since PHP 7.4) -- avoids reimplementing the engine
  in PHP; FFI calls into Rust are effectively free vs PHP's own interpreter
  overhead.
- **Zero-copy response construction**: write generated bytes directly into the
  response buffer/stream as produced, avoid building a String and copying into
  the HTTP body.

### Polymorphism, performance-neutral

- Grammar/genre selection and RNG seeding are table-lookup + hash operations -- 
  switching "personality" per session costs effectively nothing. The expensive
  part (FST construction) happens once at build time, not per-request.
- Canary injection (SIGIL/Copyright-Traps lineage) can piggyback on the same
  generation loop -- reserve every Kth token slot for a watermark token pulled
  from a separate small table, keyed by session ID, no extra pass over output
  needed.

### State/session layer

- Per-session walk-state is tiny (current FST node index + RNG seed + token
  budget counter) -- fits in <64 bytes. Ideal for Durable Object storage, or
  even an HMAC-signed cookie as a stateless alternative (bot's own request
  carries its state back, avoiding DO cost entirely for the simple case; only
  escalate to real DO state when server-side enforcement the bot can't tamper
  with is needed).

### Benchmarking targets worth setting

- FST lookup + alias-sample + token emit should be sub-microsecond per token on
  modern hardware -- even a single edge isolate could plausibly stream
  thousands of tokens/sec, saturating typical scraper ingest rates while
  billing negligible CPU-seconds.

### Not yet done
- No code written yet -- crate layout, FST build script, and the generation hot
  loop are all still to be sketched when this is picked back up.

### Design review -- known issues & fixes (found in review, 2026-08-06)

1. **UTF-8 fragment boundary hell**
   - Problem: if the FST stores byte-offsets into a giant UTF-8 blob and
     streaming starts from a random mid-word state, a multi-byte character
     (e.g. U+1F600 = `F0 9F 98 80`) can get cut mid-sequence, emitting a
     replacement character (`�`) -- a strong anomaly signal a scraper's
     detection could key on.
   - Fix: make FST states grapheme-aware. Store the start offset of each
     *token* (not raw byte position); when a new token is popped, check if its
     first byte is a UTF-8 continuation byte (`0b10xxxxxx`) -- if so, discard
     and re-sample. Small branch cost, but prevents ever emitting malformed
     UTF-8 mid-stream.

2. **FST immutability vs. wanting to hot-update the poison lexicon**
   - Problem: the "build FST once at build time" plan is great for a static
     corpus, but `fst` maps are immutable -- no way to dynamically adapt the
     poison lexicon to new scraper behaviors without a full rebuild.
   - Fix: tiered lookup. Keep the "base" poison FST as the mmap'd static asset,
     and add a small write-ahead-log (WAL) of additional n-grams in an
     in-memory `DashMap`. Check the WAL first, fall back to the FST. Gives
     hot-swappable poisoning without rebuilding the (potentially large, e.g.
     500MB) base binary.

3. **HMAC-signed cookie state is an authentication trap for real scrapers**
   - Problem: an HMAC-signed cookie storing session state (node index + seed)
     is cheap and avoids Durable Objects, but assumes the client returns
     cookies. A headless-browser bot (Puppeteer) will happily round-trip the
     cookie -- but a simple `requests.get()` scraper ignoring cookies will hit
     the FST root node on *every* request, producing the exact same output
     every time. That repetition is trivially detectable and gets the whole
     tarpit dismissed as "static garbage."
   - Fix: layered fallback.
     - Primary: HMAC-signed cookie (cheap, works for cookie-respecting
       clients).
     - Fallback: if no cookie is present, derive the initial FST node from
       `hash(IP + date_hour)` instead of always starting at root -- every
       scraper hitting from a given IP within the same hour gets a
       consistent-but-unique-to-them stream. Not a true session, but avoids
       the "identical output every request" tell for cookie-less scrapers.

4. **Entropy recycling for drip-delay timing** (idea, 2026-08-06)
   - Since Walker's alias sampling already draws a `u64` from `xoshiro256++`
     and only consumes the lower bits for the alias-table lookup, reuse the
     upper 32 bits of that *same* draw to determine the drip delay instead of
     spending a fresh PRNG call.
   - `delay_ms = (upper_bits / 2^32) * 1000` instead of a fixed delay (e.g.
     always 500ms).
   - Effect: ~50% of requests land near 500ms, ~10% come back in <50ms
     (encourages the bot to think the site is fast and scrape deeper), ~5%
     take >900ms (can trigger the bot's own timeout/retry logic, doubling your
     egress and wasting their CPU for free).
   - Net effect: correlates response speed with content unpredictability, so
     the timing pattern reads as organic server jitter/load rather than a
     deliberate, uniform tarpit delay -- harder for timing-based bot detection
     to key on.
   - Free win: zero extra entropy cost since it reuses bits already drawn for
     token sampling.

## Assessment / next steps

- The SIGIL / Copyright-Traps / LexiMark / STAMP lineage is the most directly
  actionable path for making poisoned content *provably* ingested later.
- Pyison and web-tarpit are the closest engineering references for a first
  prototype; none are Rust, so there's a genuine gap to fill with a Rust
  implementation alongside mqtt-broker/aether/azulejos.
- Open question: combine Markov-tarpit delivery (cheap, infinite) with a
  canary-injection scheme (SIGIL-style) so poisoned pages are both scraper-tarpits
  *and* provable if ingested into a training run.
- Possible next step: sketch a Rust tarpit architecture (Markov generator +
  bot-detection routing + canary injection) -- not yet started.
