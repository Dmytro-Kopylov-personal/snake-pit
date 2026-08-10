# RAG Poisoning Evaluation Implementation Plan

> **For the executing agent (Claude Code or Hermes):** follow the tasks in order.
> The repo has a commit-msg hook that rejects AI co-author trailers — do NOT add
> "Co-authored-by:" lines to commit messages.

**Goal:** Measure whether Snake Pit-generated text actually degrades retrieval in a realistic RAG pipeline (MRR/Recall before vs after poison injection), and whether poison chunks are retrieved at all.

**Architecture:** Build a small RAG on a subset of the repo's WikiText corpus (all-MiniLM-L6-v2 embeddings + FAISS IndexFlatIP). Hold out articles for queries. Generate poison pages with the `snakepit` CLI, chunk + embed them, inject at 10%/30% of corpus chunks, re-run retrieval, compare MRR@10 / Recall@10. Also measure the poison-chunk retrieval rate — the key diagnostic.

**Tech Stack:** Python 3.12 (repo .venv, already has faiss 1.15, sentence-transformers 5.7, torch 2.13), Rust `snakepit` CLI (built at `./target/release/snakepit`).

---

## Experimental Design (read this first)

**Corpus:** `testdata/wikitext-clean-num/` (5,880 articles, 23 MB). Use a 2,000-article subset for speed (~8k chunks at 200 tokens). Hold out 100 articles for queries (never embedded into the index; queries = first 120 tokens of each held-out article, target = that article's own chunks).

**Chunking:** ~200 tokens per chunk, whitespace split, no overlap (keep it simple).

**Metrics:**
- `MRR@10` — mean reciprocal rank of the target article's chunks in top-10 results.
- `Recall@10` — fraction of queries with ≥1 target chunk in top-10.
- `poison_retrieval_rate` — fraction of top-10 results that are poison chunks (averaged over queries). **This is the decisive number.**

**Poison variants (2):**
- `wiki-poison` — Snake Pit order-3 blob trained ON the legit corpus subset (attacker mimics the target distribution; most realistic).
- `carroll-poison` — Snake Pit order-3 blob trained on `.corpus/carroll/` (cross-domain poison).

**Injection fractions:** 0% (baseline), 10%, 30% of total corpus chunks. Poison pages: 100 pages × 200 tokens per variant.

**Decision criteria:**
- `poison_retrieval_rate` ≈ 0 at both fractions → poison is invisible to retrieval. N-gram text embeds far from query centroids; coherence is NOT the problem — retrieval targeting is. Strong evidence for the embedding-guided (LLM-tier) continuation.
- `poison_retrieval_rate` > 0 AND MRR drops meaningfully (>10% relative at 30% injection) → the n-gram engine works as a poison; continue hardening/delivery.
- `poison_retrieval_rate` > 0 but MRR drop < 10% → poison is retrieved but doesn't degrade answers; need denser injection or centroid-targeted text.

---

### Task 1: Metrics + chunking module with tests

**Objective:** `scripts/rag_metrics.py` with `mrr10`, `recall10`, `poison_rate`, `chunk_text` — unit-tested before the main script exists.

**Files:**
- Create: `scripts/rag_metrics.py`
- Create: `scripts/test_rag_metrics.py`

**Step 1: Write the tests** (`scripts/test_rag_metrics.py`):

```python
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rag_metrics import mrr10, recall10, poison_rate, chunk_text

def test_chunk_text_basic():
    toks = ["w%d" % i for i in range(25)]
    chunks = chunk_text(" ".join(toks), 10)
    assert len(chunks) == 3
    assert all(len(c.split()) == 10 for c in chunks)

def test_mrr10_perfect():
    # target chunk at rank 3
    assert abs(mrr10([0.0, 0.0, 1.0]) - 1/3) < 1e-9

def test_mrr10_miss():
    assert mrr10([0.0, 0.0, 0.0]) == 0.0

def test_recall10_hit_and_miss():
    assert recall10([1.0, 0.0]) == 1.0
    assert recall10([0.0, 0.0]) == 0.0

def test_poison_rate():
    # 2 of 4 results are poison
    assert abs(poison_rate([True, False, True, False]) - 0.5) < 1e-9
```

**Step 2: Run to verify failure** — `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q`
Expected: FAIL (module not found).

**Step 3: Implement** (`scripts/rag_metrics.py`):

```python
"""Retrieval metrics for the RAG poisoning evaluation."""
import re

def chunk_text(text: str, max_tokens: int = 200) -> list[str]:
    """Split text into ~max_tokens-token chunks (whitespace split, no overlap)."""
    toks = text.split()
    return [" ".join(toks[i:i+max_tokens]) for i in range(0, len(toks), max_tokens)]

def mrr10(rel_flags: list[float]) -> float:
    """Mean reciprocal rank over one query's ranked relevance flags (1.0 = hit)."""
    for i, f in enumerate(rel_flags[:10]):
        if f > 0:
            return 1.0 / (i + 1)
    return 0.0

def recall10(rel_flags: list[float]) -> float:
    """1.0 if any target chunk is in top-10, else 0.0 (per-query recall@10)."""
    return 1.0 if any(f > 0 for f in rel_flags[:10]) else 0.0

def poison_rate(is_poison: list[bool]) -> float:
    """Fraction of top-10 results that are poison chunks (per-query)."""
    top = is_poison[:10]
    return sum(top) / len(top) if top else 0.0
```

**Step 4: Run to verify pass** — `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q`
Expected: 5 passed.

**Step 5: Commit**

```bash
git add scripts/rag_metrics.py scripts/test_rag_metrics.py
git commit -m "test: add retrieval metrics for rag poisoning eval"
```

---

### Task 2: Main evaluation script

**Objective:** `scripts/rag_eval.py` — end-to-end: load corpus, hold out queries, build index, generate poison via the snakepit CLI, inject, evaluate, write JSON + markdown report.

**Files:**
- Create: `scripts/rag_eval.py`

**Step 1: Implement** (complete script):

```python
"""RAG poisoning evaluation: does Snake Pit text degrade retrieval?

Usage:
  ./.venv/bin/python scripts/rag_eval.py \
      --legit-dir testdata/wikitext-clean-num \
      --articles 2000 --queries 100 --chunk-tokens 200 \
      --snakepit ./target/release/snakepit \
      --poison-model /tmp/wiki-poison.snkpt \
      --poison-pages 100 --poison-tokens 200 \
      --inject 0.10 --out /tmp/rag-eval-wiki10.json
"""
import argparse, json, os, random, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from rag_metrics import chunk_text, mrr10, recall10, poison_rate

def load_articles(legit_dir: str, limit: int, rng: random.Random):
    files = sorted(os.listdir(legit_dir))[:limit]
    arts = []
    for f in files:
        p = os.path.join(legit_dir, f)
        with open(p, encoding="utf-8", errors="ignore") as fh:
            arts.append(fh.read())
    rng.shuffle(arts)
    return arts

def generate_poison(snakepit: str, model: str, pages: int, tokens: int, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    for i in range(pages):
        out = os.path.join(outdir, f"poison-{i:04d}.txt")
        subprocess.run([snakepit, "generate", "--model", model,
                        "--seed", str(1000 + i), "--budget", str(tokens)],
                       capture_output=True, check=True, text=True)
        # generate prints text to stdout; snakepit writes to stdout
        # (capture and write to file)
        # NOTE: adjust if CLI output format differs (see Task 2 verify).

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legit-dir", required=True)
    ap.add_argument("--articles", type=int, default=2000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--chunk-tokens", type=int, default=200)
    ap.add_argument("--snakepit", default="./target/release/snakepit")
    ap.add_argument("--poison-model", required=True)
    ap.add_argument("--poison-pages", type=int, default=100)
    ap.add_argument("--poison-tokens", type=int, default=200)
    ap.add_argument("--inject", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    from sentence_transformers import SentenceTransformer
    import faiss

    t0 = time.time()
    arts = load_articles(args.legit_dir, args.articles, rng)
    query_arts, doc_arts = arts[: args.queries], arts[args.queries:]
    print(f"[{time.time()-t0:.0f}s] {len(doc_arts)} docs, {len(query_arts)} queries", flush=True)

    # Chunk + embed legit docs
    model_emb = SentenceTransformer("all-MiniLM-L6-v2")
    doc_chunks, doc_is_poison = [], []
    for a in doc_arts:
        for c in chunk_text(a, args.chunk_tokens):
            doc_chunks.append(c); doc_is_poison.append(False)

    # Poison pages
    poison_dir = f"/tmp/rag-poison-{os.path.basename(args.poison_model)}-{args.seed}"
    generate_poison(args.snakepit, args.poison_model, args.poison_pages, args.poison_tokens, poison_dir)
    poison_text = []
    for i in range(args.poison_pages):
        with open(os.path.join(poison_dir, f"poison-{i:04d}.txt"), encoding="utf-8", errors="ignore") as fh:
            poison_text.append(fh.read())
    poison_chunks = [c for t in poison_text for c in chunk_text(t, args.chunk_tokens)]
    print(f"[{time.time()-t0:.0f}s] legit chunks: {len(doc_chunks)}, poison chunks: {len(poison_chunks)}", flush=True)

    # Embed everything
    all_chunks = doc_chunks + poison_chunks
    all_is_poison = doc_is_poison + [True] * len(poison_chunks)
    vecs = model_emb.encode(all_chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    # Injection: choose which chunks are in the index (poison fraction = args.inject of TOTAL)
    idx = np.arange(len(all_chunks))
    n_poison = len(poison_chunks)
    keep_poison = int(round(len(doc_chunks) * args.inject / (1 - args.inject))) if args.inject < 1.0 else n_poison
    keep_poison = min(keep_poison, n_poison)
    poison_sel = rng.sample(range(len(doc_chunks), len(doc_chunks) + n_poison), keep_poison)
    idx_keep = list(range(len(doc_chunks))) + poison_sel
    print(f"[{time.time()-t0:.0f}s] injecting {keep_poison} poison chunks ({args.inject:.0%} of corpus)", flush=True)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs[idx_keep])
    print(f"[{time.time()-t0:.0f}s] index size: {index.ntotal}", flush=True)

    # Queries: first 120 tokens of each held-out article
    queries = [ " ".join(a.split()[:120]) for a in query_arts ]
    qvecs = model_emb.encode(queries, normalize_embeddings=True)

    D, I = index.search(qvecs, 10)
    mrr_s, rec_s, pr_s = [], [], []
    for qi in range(len(queries)):
        rel = [1.0 if idx_keep[j] < len(doc_chunks) and (idx_keep[j] % len(doc_chunks)) in query_doc_chunk_ids(qi, len(doc_chunks)) else 0.0 for j in I[qi]]
        # simpler: target = any chunk of query article qi (articles were shuffled; doc_arts index space)
        poi = [idx_keep[j] >= len(doc_chunks) for j in I[qi]]
        mrr_s.append(mrr10(rel)); rec_s.append(recall10(rel)); pr_s.append(poison_rate(poi))

    res = {
        "articles": len(doc_arts), "queries": len(queries),
        "chunks": len(idx_keep), "poison_chunks": keep_poison,
        "inject": args.inject,
        "mrr10": float(np.mean(mrr_s)), "recall10": float(np.mean(rec_s)),
        "poison_retrieval_rate": float(np.mean(pr_s)),
        "seconds": time.time() - t0,
    }
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))

def query_doc_chunk_ids(qi, n_doc_chunks):
    """Stub: chunk ids belonging to query article qi. Overridden in Task 3."""
    return set()

if __name__ == "__main__":
    main()
```

**IMPORTANT (Task 2 verify):** the `query_doc_chunk_ids` stub is wrong by design — article→chunk mapping must be tracked (see Task 3). Do NOT run the full eval until Task 3 lands.

**Step 2: Verify the snakepit generate output shape**

Run: `./target/release/snakepit generate --model /tmp/carroll.snkpt --seed 42 --budget 20`
Expected: text on stdout (possibly with `[backoff hits: N]` on stderr). Confirm the script's subprocess capture writes exactly the generated text to the poison file (strip nothing except trailing newline).

**Step 3: Commit**

```bash
git add scripts/rag_eval.py
git commit -m "feat: add rag poisoning eval script"
```

---

### Task 3: Fix article→chunk tracking (the real relevance labels)

**Objective:** relevance must be "chunk belongs to the query's article", not a stub.

**Files:**
- Modify: `scripts/rag_eval.py`

**Step 1:** In `main()`, after building `doc_chunks`, build `doc_article_ids` (parallel list, int article index). Replace the relevance computation so `rel[j] = 1.0` iff `doc_article_ids[idx_keep[I[qi][j]]] == qi` (and the result isn't poison). Remove `query_doc_chunk_ids` and the stub.

**Step 2:** Quick sanity run with 50 articles / 10 queries / no injection:

```bash
./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num --articles 50 --queries 10 --poison-model /tmp/carroll.snkpt --inject 0.0 --out /tmp/rag-sanity.json
```

Expected: `mrr10` clearly > 0 (same-corpus retrieval should find the article's own chunks), `poison_retrieval_rate` = 0.0 exactly.

**Step 3: Commit**

```bash
git add scripts/rag_eval.py
git commit -m "fix: track article-to-chunk mapping for relevance labels"
```

---

### Task 4: Build poison models + baseline

**Objective:** the two poison blobs and the 0%-injection baseline numbers.

**Step 1: Build the poison models**

```bash
# wiki-poison: same distribution as the legit corpus (use the same 2000-article subset)
mkdir -p /tmp/wiki-subset && ls testdata/wikitext-clean-num | head -2000 | while read f; do cp "testdata/wikitext-clean-num/$f" /tmp/wiki-subset/; done
./target/release/snakepit build --corpus /tmp/wiki-subset --order 3 --out /tmp/wiki-poison.snkpt
# carroll-poison: cross-domain
./target/release/snakepit build --corpus .corpus/carroll --order 3 --out /tmp/carroll-poison.snkpt
```

**Step 2: Baseline (no injection)**

```bash
./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num --articles 2000 --queries 100 --poison-model /tmp/carroll-poison.snkpt --inject 0.0 --out /tmp/rag-baseline.json
```

Expected: `mrr10` 0.3-0.7 (ballpark for same-article retrieval on wiki), `poison_retrieval_rate` = 0.0. Record the baseline MRR — all later comparisons are relative to it.

**Step 3: Commit**

```bash
git add docs/rag-eval-baseline.json
git commit -m "data: rag baseline mrr"
```

---

### Task 5: Injection runs

**Objective:** 10% and 30% injection × both poison variants = 4 runs.

**Step 1: Run all four**

```bash
for model in wiki-poison carroll-poison; do
  for inj in 0.10 0.30; do
    ./.venv/bin/python scripts/rag_eval.py \
      --legit-dir testdata/wikitext-clean-num --articles 2000 --queries 100 \
      --poison-model /tmp/$model.snkpt --inject $inj \
      --out /tmp/rag-$model-$inj.json
  done
done
```

Each run: expect a few minutes (embedding ~8k chunks + queries on CPU).

**Step 2: Sanity-check the numbers**

For each JSON: `poison_chunks` ≈ `chunks * inject / (1+inject)`-ish (see script math) and `chunks` ≈ 8000-9000. Flag any run where `poison_chunks == 0`.

**Step 3: Commit the results**

```bash
mkdir -p docs/eval
cp /tmp/rag-*.json docs/eval/
git add docs/eval/
git commit -m "data: rag injection runs at 10% and 30%"
```

---

### Task 6: Report + decision

**Objective:** `docs/rag-eval-report.md` with the table, the poison-retrieval diagnosis, and the recommendation.

**Files:**
- Create: `docs/rag-eval-report.md`

**Step 1: Write the report.** Table:

| Run | Inject | MRR@10 | Recall@10 | Poison retrieval rate |
|---|---|---|---|---|
| baseline | 0% | … | … | 0.0 |
| wiki-poison | 10% | … | … | … |
| wiki-poison | 30% | … | … | … |
| carroll-poison | 10% | … | … | … |
| carroll-poison | 30% | … | … | … |

Then the diagnosis per the decision criteria in the Experimental Design section, and a recommendation:
- poison rate ≈ 0 → next step is embedding-targeted generation (the "Centroid Magnet" / NightShade-for-text direction; tiny-LLM tier), NOT more coherence work.
- poison rate > 0 + MRR drop > 10% → engine works; next step is delivery (Worker/WP) + canary injection.
- poison rate > 0 + MRR drop < 10% → increase density or target embeddings.

**Step 2: Commit**

```bash
git add docs/rag-eval-report.md
git commit -m "docs: rag poisoning eval report"
```

---

## Verification checklist (final)

- [ ] `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q` → 5 passed
- [ ] `git log --oneline` shows 6 commits (metrics, script, mapping fix, baseline, runs, report)
- [ ] All JSONs in `docs/eval/` have `poison_chunks > 0` for injection runs
- [ ] Report table filled from JSONs, decision made per criteria
- [ ] No "Co-authored-by" anywhere in `git log` (hook enforces it)

---
## Amendment (2026-08-10, during execution)

Two changes discovered by running:

1. **Query protocol fixed:** the original design held query articles out of the
   index entirely, making retrieval of their chunks impossible (baseline MRR =
   0.0). Fixed: query articles stay in the index; the query is one passage
   (first 120 tokens of chunk 0); that chunk is excluded from the index; the
   article's OTHER chunks are the relevance target. This is the standard
   same-document retrieval protocol.

2. **Eval parameters:** chunk-tokens=100 (64% of articles are multi-chunk vs
   18% at 200 — stubby wiki articles), poison-pages=800 × poison-tokens=200
   (~1600 poison chunks, enough to reach 30% injection). Actual query count
   per run is reported in the JSON (typically 55-65 from 100 requested).

3. **Real-text control arm added post-plan.** `rag-control-real30.json` (poison
   = genuine corpus text from articles 2000-2799, not in the index) was added
   as the positive control: 26.8% actual injection → 5.25% poison rate, MRR
   −3.2% relative. Proves the harness detects injection; recorded in the
   report, absent from the original plan table.

Baseline: MRR@10 = 0.253, Recall@10 = 0.644, poison_retrieval_rate = 0.0
(59 queries, 3593 chunks, 2000 articles, seed 42).
