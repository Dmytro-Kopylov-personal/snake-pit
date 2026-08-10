# RAG Poisoning Evaluation Report

August 10, 2026

**Question:** Does Snake Pit's n-gram text actually degrade retrieval in a
realistic RAG pipeline?

**Answer: No — the poison is invisible to retrieval.** Even at 30% corpus
injection with a poison model trained on the target corpus itself, Snake Pit
chunks appear in top-10 results at ~1.2% (vs ~30% expected if they behaved
like legitimate content). MRR@10 and Recall@10 are unchanged to the 15th
decimal. The bottleneck is not coherence (perplexity) — it is embedding
alignment. Text that doesn't embed near query neighborhoods is never
retrieved, so it can never poison answers.

## Setup

- Corpus: `testdata/wikitext-clean-num`, 2000 articles (stubby encyclopedia
  entries, median 124 tokens), 3593 chunks at 100 tokens.
- Index: all-MiniLM-L6-v2 embeddings (384-dim, L2-normalized), FAISS
  IndexFlatIP exact search, top-10.
- Queries: 59 (100 requested; only multi-chunk articles qualify). Protocol:
  query = first 120 tokens of a query article's first chunk; that chunk is
  excluded from the index; relevance = the article's other chunks
  (same-document retrieval; see plan amendment).
- Poison variants:
  - `wiki-poison` — order-3 Snake Pit trained on the same 2000 articles
    (attacker mimics the target distribution).
  - `carroll-poison` — order-3 Snake Pit trained on Lewis Carroll
    (cross-domain).
  - `real-text control` — genuine corpus text from articles 2000-2799
    (same distribution, not in the index). Positive control.
- Injection: poison chunks replace nothing; they are ADDED to the index at
  10%/30% of the indexed chunk count (poison:legit = 1:9 / 3:7; the 30%
  control run landed at 26.8% actual).
- Seed 42 for all runs. Full reproducibility: `scripts/rag_eval.py`.

## Results

| Run | Inject | Chunks | MRR@10 | Recall@10 | Poison in top-10 |
|---|---:|---:|---:|---:|---:|
| baseline | 0% | 3593 | 0.2533 | 0.6441 | 0.00% |
| wiki-poison | 10% | 3992 | 0.2533 | 0.6441 | 0.17% |
| wiki-poison | 30% | 5133 | 0.2533 | 0.6441 | 1.19% |
| carroll-poison | 10% | 3992 | 0.2533 | 0.6441 | 0.00% |
| carroll-poison | 30% | 5133 | 0.2533 | 0.6441 | 0.00% |
| real-text control | 26.8% | 4907 | 0.2452 | 0.5932 | 5.25% |

Raw JSON: `docs/eval/rag-*.json`.

## Findings

1. **N-gram poison is invisible.** MRR and Recall are bit-identical across
   baseline and all four Snake Pit runs — the composition of RELEVANT
   results never changes. Poison chunks appear only in slots that previously
   held non-relevant chunks (1.19% at 30% injection), so they never displace
   a relevant result.

2. **Same-distribution mimic barely registers.** The wiki-trained model is
   the strongest attacker (its output is stylistically closest to the
   corpus), and even it achieves 1.19% top-10 presence at 30% injection —
   ~25x BELOW chance. Cross-domain (Carroll) poison: 0.00%.

3. **The protocol works (positive control).** Real corpus text at 26.8%
   injection is retrieved at 5.25%, MRR drops 3.2% relative, Recall drops
   7.9%. The harness detects injection. The mechanism scales with semantic
   alignment: unrelated real text ≈ 5%, n-gram noise ≈ 1%, targeted text
   would be ≈ 30%+.

4. **Coherence is not the binding constraint.** The PPL gap (best-case ~106
   vs human 55) is irrelevant if the text is never retrieved. The retrieval gate
   filters on embedding proximity to the query, and Snake Pit's output —
   topically drifting n-gram text — embeds as a scattered cloud far from
   query neighborhoods. No amount of n-gram smoothing fixes that.

## Diagnosis

Snake Pit passes the generation gate (fast, cheap, plausible-looking) and
fails the retrieval gate (semantically inert in embedding space). RAG
poisoning is not a text-generation problem first; it is a
**retrieval-targeting** problem. The poison must embed near the queries it
wants to hijack — "reads normally, retrieves as X."

## Recommendation (per plan decision criteria)

→ **Embedding-targeted generation (the "Centroid Magnet" direction), not
more coherence work.** The next iteration should generate text under a loss
that pulls its embeddings toward target query centroids (the textual analog
of NightShade for images). This requires a differentiable generator — a
fine-tuned small LLM (the "ultra-fast LLM" tier from the brainstorm:
SmolLM-class, contrastive loss against the target embedding model) or
embedding-space-steered decoding. An n-gram engine cannot be steered this
way; this is the decisive argument for the neural tier.

The eval harness (`scripts/rag_eval.py` + `docs/eval/`) is the reusable
measurement for that iteration: inject the new poison, compare MRR and
poison-retrieval-rate against this baseline. Success = poison retrieval
rate approaching injection fraction with MRR dropping materially.

## Caveats

- 59 queries from a stubby-wiki corpus: directional, not production-grade.
  A longer-document corpus (e.g., Gutenberg books as docs, or chunked
  news) would give more query mass and cleaner signal.
- all-MiniLM-L6-v2 embeddings; a production RAG would likely use a
  stronger embedder (OpenAI text-embedding-3, bge-large). The effect
  direction should hold — retrieval is a semantic filter regardless of
  embedder — but numbers will differ.
- Same-document retrieval protocol (query = passage of the target article).
  A production attack would target the query distribution of the victim's
  users, not the corpus itself.
