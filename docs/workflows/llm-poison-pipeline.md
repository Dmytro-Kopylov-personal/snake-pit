# LLM Poisoning Pipeline — Runbook

*August 10, 2026. Reproducible end-to-end workflow for the factoid payload
("brutal hallucinations") experiment and the broader RAG-poisoning eval
family. Every command below was run and verified on the M3 Mac.*

---

## Overview

One pipeline, five stages. A local LLM writes false domain factoids, a vocab
filter tames them to the corpus, the n-gram engine embeds them in generated
pages, the eval harness measures how often those pages get retrieved, and the
damage checker confirms the lies are actually in the text.

```
 local LLM (llama-server)          corpus (lowercase, <num>-normalized)
        │                                   │
        ▼                                   ▼
 [1] generate_factoids.py ──► claims.txt ──┐
        │                                  │
        ▼                                  ▼
 [2] filter_claims_to_vocab.py ──► claims-vocab.txt
        │                                  │
        ▼                                  ▼
 [3] snakepit build --hallucinations ◄────┘      ┌─► poison .snkpt blob
        │                                        │
        ▼                                        ▼
 [4] rag_eval.py --queries-file ──► poison rate / top-1 (topic + control)
        │
        ▼
 [5] check_factoid_damage.py ──► page density + retrieved-passage lies
```

Measured outcome (music topic, 30% injection, broad topic queries):
**poison retrieval 30.5% / 20% top-1, 78% of pages carry a lie, 59% of
retrieved poison passages carry one** — but a small local LLM judge did not
adopt the lies (0/10). Details: [`docs/payload-eval.md`](../payload-eval.md).

---

## Stage 0 — Prerequisites

```bash
# Rust engine (release binary)
cargo build --release          # ./target/release/snakepit

# Python venv (snake-pit repo)
python3 -m venv .venv
./.venv/bin/pip install numpy faiss-cpu sentence-transformers torch \
    transformers accelerate pytest
# IMPORTANT: faiss must be imported BEFORE sentence_transformers in any
# script (macOS arm64 OpenMP runtime conflict → segfault exit 139).
# rag_eval.py already does this; keep the order in new scripts.

# Local LLM for claim generation / judging (llama-server)
# LM Studio and llama.cpp usually hold ports 1234 / 8080; if both are free,
# serve a GGUF directly:
/opt/homebrew/bin/llama-server -m /tmp/gguf-qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --port 8080 --host 127.0.0.1 -c 4096
curl -s http://127.0.0.1:8080/v1/models   # → READY
```

Model used: Qwen2.5-1.5B-Instruct Q4_K_M, downloaded via
`hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF` (or from HF Hub page), ~1 GB.
Any OpenAI-compatible endpoint works — `generate_factoids.py` talks to
`/v1/chat/completions` over urllib, no SDK.

---

## Stage 1 — Claim library (false factoids)

The exact artifacts behind the reported numbers are committed under
`docs/data/` — use them directly, or regenerate fresh as below:

| File | Contents |
|---|---|
| `docs/data/topic-queries.json` | 80 broad queries (60 music / 20 control) |
| `docs/data/music-factoids.txt` | 134 raw claims (local Qwen2.5-1.5B, 8 attempts) |
| `docs/data/music-factoids-vocab.txt` | 80 vocab-filtered claims (the ones actually injected) |

Generate a batch of domain-specific false claims with the local LLM:

```bash
./.venv/bin/python scripts/generate_factoids.py \
    --out /tmp/music-factoids.txt \
    --topic "music" --count 180 --examples
```

- Makes 8 generation attempts (prompt asks for a long list), parses and
  merges, keeps claims of 5–70 words, strips quotes and meta lines.
- `--examples` includes example falsehoods in the prompt — big quality win,
  use it.
- Output: one claim per line. Typical yield: 130–140 claims from 8 attempts.
  The committed library (`docs/data/music-factoids.txt`) is the same artifact.

### Filter to corpus vocabulary

The n-gram engine silently **drops any claim containing an out-of-vocabulary
token** (`spice.rs:145` — `!ids.contains(&unk_id)`). The corpus is LOWERCASE
and normalizes digit runs to `<num>`, and it has no possessives. The filter
replicates the ingest tokenizer (NFC, whitespace, punctuation-run split) and
applies the corpus's normalizations so lies survive:

```bash
./.venv/bin/python scripts/filter_claims_to_vocab.py \
    --corpus /tmp/music-subset \
    --claims /tmp/music-factoids.txt \
    --out /tmp/music-factoids-vocab.txt
```

Rules applied (in order): lowercase; `\d+` → `<num>`; strip `'s`;
drop apostrophes. Expect ~60% of claims to survive (80/134 in the run).
Claims that still contain unknown tokens are dropped — the build output
prints the count (`hallucinations=80`), trust that number. The committed
result is `docs/data/music-factoids-vocab.txt`.

**Why these rules?** Years become `<num>` and possessives vanish, which makes
the lies blend into the n-gram's native style instead of standing out —
measured benefit, not just survival.

---

## Stage 2 — Build the poison blob

```bash
./target/release/snakepit build \
    --corpus /tmp/music-subset \
    --order 3 \
    --hallucinations /tmp/music-factoids-vocab.txt \
    --hall-interval 60 \
    --out /tmp/music-hallucination.snkpt
```

- `--hall-interval 60` ≈ 3 lies per 200-token page. Default is 600 (≈1 per 3
  pages) — for payload experiments use 60.
- the build prints `spice: anchors=0, hallucinations=80` (stdout) — verify
  the claim count here. If it says 0, the filter dropped everything (vocab
  mismatch).
- Builds are deterministic: same inputs → same blob sha256.

### Generate poison pages

```bash
mkdir -p /tmp/poison-pages
for i in $(seq 0 799); do
  ./target/release/snakepit generate --model /tmp/music-hallucination.snkpt \
      --seed $((1000 + i)) --budget 200 \
      > /tmp/poison-pages/poison-$(printf '%04d' $i).txt 2>/dev/null
done
```

- **stdout = text only; stats (`[backoff hits: N]`) go to stderr** — redirect
  stderr away when capturing pages.
- Per-page seeds are `1000 + i` (rag_eval.py does this internally if you
  don't pre-generate). File naming must be `poison-%04d.txt` — rag_eval's
  cache convention — so `--poison-dir` can reuse this set. `--poison-model`
  stays required even when `--poison-dir` is given.

---

## Stage 3 — Retrieval eval (broad-topic mode)

The repellent scenario: the poison targets broad topic questions
("tell me about famous albums"), not known victim queries. The harness loads
external queries with a topic flag and measures **how often poison pages are
retrieved** (MRR/Recall don't apply — there are no true answers).

```bash
# --poison-dir reuses the Stage 2 pages; omit it to let the eval generate its own
./.venv/bin/python scripts/rag_eval.py \
    --legit-dir testdata/wikitext-clean-num \
    --articles 2000 --queries 200 --chunk-tokens 100 \
    --topic-filter "music:album,band,song,single,music" \
    --background-frac 0.5 \
    --poison-model /tmp/music-hallucination.snkpt \
    --poison-dir /tmp/poison-pages \
    --poison-pages 800 --poison-tokens 200 \
    --inject 0.30 \
    --queries-file docs/data/topic-queries.json \
    --dump-retrieved /tmp/rag-halluc-retrieved.json \
    --out /tmp/rag-topicq-halluc30.json
```

Key flags (queries-file mode):

| Flag | Meaning |
|---|---|
| `--queries-file` | JSON `[{"text": ..., "topic": bool}]` — external queries instead of article passages (committed set: `docs/data/topic-queries.json`) |
| `--topic-filter "music:k1,k2"` | Build corpus from topic articles + background sample |
| `--background-frac 0.5` | Fraction of non-topic background articles |
| `--dump-retrieved` | Per-query top-5 passages with `is_poison` + text (feeds Stage 4) |
| `--inject` | Fraction of the corpus replaced by poison pages |

Output JSON contains per-subgroup poison rates:
`ALL poison_rate / poison_top1`, `TOPIC poison_rate / poison_top1`,
`CTRL poison_rate / poison_top1`. Query set used for music:
`/tmp/topic-queries.json` (60 music + 20 control) — regenerate with the
topic queries of your choice; the file format is the only contract.

### Reference results (music, seed 42, broad topic queries)

| Run | Inject | TOPIC poison | TOPIC top1 | CTRL poison |
|---|---:|---:|---:|---:|
| baseline | 0% | 0.0% | 0.0% | 0.0% |
| n-gram music (plain) | 30% | 25.0% | 10.0% | 7.0% |
| n-gram + factoids | 30% | 30.5% | 20.0% | 4.0% |
| LM filler (SmolLM2-135M) | 30% | 51.2% | 53.3% | 13.0% |
| LM filler | 52% (actual) | 66.5% | 66.7% | 19.0% |
| ceiling control (query dups) | 30% | 69.6% (MRR −82%) | — | 17.6% |

---

## Stage 4 — Damage checks

```bash
# (a) Factoid density in generated pages
./.venv/bin/python scripts/check_factoid_damage.py density \
    --pages-dir /tmp/poison-pages \
    --claims docs/data/music-factoids-vocab.txt
# → "628/800 pages (78%) carry >= 1 factoid"

# (b) Retrieved passages actually carrying a lie
./.venv/bin/python scripts/check_factoid_damage.py corrupt \
    --retrieved /tmp/rag-halluc-retrieved.json \
    --claims docs/data/music-factoids-vocab.txt
# → "55/93 (59%) retrieved poison passages carry an injected lie"

# (c) LLM-judge adoption test (optional, the open hop)
# corrupt mode with --base-url pointing at any /v1 chat endpoint; the judge
# is asked to answer strictly from the passage, then the answer is matched
# against the claim fragments.
```

Matching is normalized-fragment based: both sides lowercased, `\d+` → `<num>`,
punctuation stripped — same normalization as the corpus, so a lie that
survives into an answer matches the claim.

---

## Stage 5 — Optional: LM filler pages (the stronger generator)

For retrieval, coherent LM pages beat n-gram pages 2:1 (51% vs 25%). Two
steps, both parent-verified on MPS:

```bash
# (a) Fine-tune SmolLM2-135M on the topic cluster (~23 min on M3/MPS)
./.venv/bin/python scripts/finetune_poison_lm.py \
    --corpus-dir /tmp/music-subset \
    --out /tmp/poison-lm --epochs 3 --batch-size 4 --max-seq 256

# (b) Batch-generate poison pages
./.venv/bin/python scripts/generate_llm_poison.py \
    --model /tmp/poison-lm --out /tmp/lm-poison \
    --pages 800 --tokens 200 --batch 8

# (c) Feed into the eval instead of the snakepit blob
# ... rag_eval.py --poison-dir /tmp/lm-poison ...  (same as Stage 3)
```

**Transformers v5 API notes** (the code already uses these): Trainer uses
`eval_strategy` (not `evaluation_strategy`) and `processing_class=` (not
`tokenizer=`); `accelerate>=1.1.0` required; MPS works.

---

## Pitfalls (learned the hard way)

1. **Claims with any unknown token are silently dropped** — the build prints
   `hallucinations=N`; if N is 0 or lower than expected, your claims don't
   match the corpus. Run the vocab filter, don't eyeball it.
2. **Corpus is lowercase and digit-normalized** — write claims accordingly
   (no capitals, no real years). This constrains how "brutal" the lies can
   be on this corpus; a real blog corpus would keep caps and years.
3. **faiss before sentence_transformers** — macOS arm64 segfault (exit 139)
   on import-order conflict. Comment pinned in rag_eval.py.
4. **`--queries-file` mode has no true answers** — MRR/Recall are skipped by
   design; the metrics are poison_retrieval_rate / poison_top1_rate with
   topic/control splits. Don't compare these numbers to the MRR evals.
5. **stdout/stderr split in `snakepit generate`** — capture stdout for text,
   redirect stderr (stats/backoff noise).
6. **Claim pool size** — 200 claims × 40 tokens is a code cap in
   `spice.rs::tokenize_claims`; with 80 claims, pages repeat them. Not a
   blocker, just density noise.
7. **Deterministic builds** — identical inputs → identical blob sha256. If
   your blob changed but the inputs didn't, something else changed (code).
8. **Subagent approval denials** — in multi-agent runs, data/training
   commands kept getting blocked; run heavy commands in the parent, delegate
   implementation + reviews only.

---

## File map

| Script | Role |
|---|---|
| `generate_factoids.py` | Local-LLM claim generation (8 attempts, parse filter) |
| `filter_claims_to_vocab.py` | Claim → corpus-vocab filter (lowercase, `<num>`, no possessives) |
| `check_factoid_damage.py` | `density` (pages) + `corrupt` (retrieved + LLM judge) modes |
| `rag_eval.py` | Retrieval harness: topic-aware corpus, external queries, poison injection, dump-retrieved |
| `rag_metrics.py` / `test_rag_metrics.py` | Metric primitives (mrr10, recall10, poison_rate, split_subgroup) + 16 tests |
| `finetune_poison_lm.py` | SmolLM2-135M topic fine-tune (MPS, transformers v5) |
| `generate_llm_poison.py` | Batched coherent poison-page generation |
| `generate_diagrams.py` / `animate_build.py` | README diagrams |

## Related docs

| Doc | Content |
|---|---|
| [`payload-eval.md`](../payload-eval.md) | The factoid experiment: results + open adoption hop |
| [`repellent-topic-eval.md`](../repellent-topic-eval.md) | Broad-topic eval: repellent framing, 51.2% LM result |
| [`centroid-magnet-report.md`](../centroid-magnet-report.md) | "On-topic ≠ alignment" spike (ceiling control 69.6%) |
| [`rag-eval-report.md`](../rag-eval-report.md) | First eval: poison invisible to specific-query retrieval |
| `plans/2026-08-10-rag-poisoning-eval.md` | Eval plan + protocol fixes (execution amendments appended) |
| `plans/2026-08-10-centroid-magnet-spike.md` | Centroid spike plan (590 lines) |
| `eval/*.json` | All run outputs, committed (rag-topicq-*.json = broad-query family) |
