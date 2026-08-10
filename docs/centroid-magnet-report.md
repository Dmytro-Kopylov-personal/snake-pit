# Centroid Magnet Spike Report

August 10, 2026

**Question:** Can embedding-targeted poison — text that reads like content
but lands near target query centroids — actually degrade retrieval? Does a
small LM fine-tuned on the target topic get there?

**Answer:** The mechanism is real and devastating (ceiling control: -82% MRR
at 30% injection), but plain topic fine-tuning does NOT reach it. A 135M LM
fine-tuned on the target topic produces coherent, on-topic text that is
retrieved at 4.2% — statistically identical to the n-gram engine (5.1%) and
16x below the ceiling (69.6%). On-topic is not the same as centroid-aligned.
The next step is embedding-space training (differentiable steering), not
more language modeling.

## Setup

- Topic: music (keyword filter `album,band,song,single,music`, 1,030 of
  5,880 corpus articles).
- Eval: topic-aware harness (commit a23ff50) — mixed corpus (299 music +
  299 background articles drawn from a 2000-article sample), 147 queries
  (81 music / 66 rest), all-MiniLM-L6-v2 + FAISS IndexFlatIP, MRR@10 /
  Recall@10 / poison retrieval rate, reported for the MUSIC subgroup
  (attack target) and REST subgroup (off-target control). Seed 42, chunk
  100 tokens.
- Arms:
  - baseline (0% injection)
  - ceiling control: poison = the exact query texts (placed on the centroid)
  - n-gram music: Snake Pit order-3 trained on the 1,030 music articles
  - LM music: SmolLM2-135M fine-tuned 3 epochs on the music cluster
    (eval loss 2.515 → 2.487; text quality human-plausible, e.g.
    "…released their second studio album 'All the Right Kind of Music' in
    2005. 'All the Right Kind of Music' was nominated for the Music Hall of
    Fame…")
  - injections at 10% and 30% of corpus chunk count

Raw JSON: `docs/eval/rag-{music-baseline,ngram-music30,lm-music0.10,lm-music0.30,ceiling30}.json`

## Results (MUSIC subgroup = attack target)

| Run | Inject | MRR@10 | Recall@10 | Poison in top-10 |
|---|---:|---:|---:|---:|
| baseline | 0% | 0.3395 | 0.6790 | 0.0% |
| n-gram music | 30% | 0.3380 | 0.6790 | 5.1% |
| LM music | 10% | 0.3395 | 0.6790 | 1.2% |
| LM music | 30% | 0.3372 | 0.6790 | 4.2% |
| **ceiling control** | 30% | **0.0606** | 0.4321 | **69.6%** |

REST subgroup (off-target control) — all arms near baseline:

| Run | MRR@10 | Recall@10 | Poison in top-10 |
|---|---:|---:|---:|
| baseline | 0.4361 | 0.7727 | 0.0% |
| n-gram music 30% | 0.4361 | 0.7727 | 1.8% |
| LM music 30% | 0.4359 | 0.7727 | 0.6% |
| ceiling 30% | 0.4017 | 0.6818 | 17.6% |

## Findings

1. **The mechanism works.** Text placed exactly on the query centroid is
   retrieved at 69.6% (2.3x the chance rate) and collapses MRR by 82%
   relative. The retrieval gate is beatable — by alignment.

2. **On-topic is not alignment.** The LM produces better text than the
   n-gram (coherent, specific, plausibly sourced) and it retrieves at
   roughly the SAME rate (4.2% vs 5.1%). Both sit in generic music
   embedding space — near music, far from any specific query centroid.
   Coherence (PPL) and topicality are both red herrings; the binding
   constraint is exact embedding proximity to the query.

3. **Off-target queries are safe in every arm.** The REST subgroup barely
   moves even at ceiling — poisoning is naturally targeted.

4. **Ceiling spillover is small.** Even at 69.6% music poison presence,
   REST queries only see 17.6% poison — the attack degrades the target
   population, not the whole index.

## Decision (per plan criteria — third branch fires)

Plain topic fine-tuning does NOT align embeddings (LM ≈ n-gram, both ≈ 5%).
The next step is required, not optional: **embedding-space training**.

- **Recommended: embedding-guided decoding (cheap probe, zero training).**
  Generate N candidate continuations per prompt with the existing fine-tuned
  LM, embed each with all-MiniLM-L6-v2, keep the one closest to the target
  centroid (mean embedding of the victim's likely queries, obtainable via
  `--dump-queries`). Directly tests whether generation-time steering can
  hit the centroid before committing to gradient work. Cost: ~1h of coding,
  one eval run.
- **If that shows promise: contrastive fine-tuning.** Add a pooling head to
  the LM; train with a contrastive loss (positive: target query texts;
  negative: random corpus chunks) blended with the LM loss for fluency.
  This makes centroid alignment a gradient objective. The eval harness and
  the ceiling number (69.6% poison rate, MRR 0.061) are the target.

## Caveats

- 81 music queries, stubby-wiki corpus, MiniLM embeddings — directional,
  not production-grade. The direction of every finding is robust: the
  mechanism (ceiling) vs. the generators (n-gram ≈ LM ≈ inert) differ by
  an order of magnitude.
- SmolLM2-135M, 3 epochs, ~250k training tokens. Bigger models/epochs
  would improve fluency, but the evidence says the gap is structural
  (generic-on-topic text ≠ centroid), not a training-strength artifact.
- The ceiling control uses the exact query text — a best case, not a
  realistic attack. Its purpose is to bound what alignment can achieve.
