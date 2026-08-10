# Repellent Eval — Broad Topic Queries

August 10, 2026

**Question (reframed):** The Snake Pit use case is a DEFENSIVE BS
generator — a repellent a blog author sprays on their own site to damage
scraper bots. The author does NOT know the scrapers' downstream queries.
So the poison must damage BROAD topic questions, not specific ones. Does
on-topic generated text get retrieved for broad questions?

**Answer: yes — decisively.** Against broad music-topic questions, LM-
generated filler at 30% injection surfaces in 51% of top-10 slots and is
the #1 result for 53% of queries. The earlier "failure" (4.2%) was
measured against the wrong query type: specific article-passage questions,
which a repellent never faces.

## Why the reframe matters

The offensive-attack framing assumed the attacker knows the victim's
queries (or must guess them). The repellent framing needs no such
knowledge: the author knows their OWN topic, and the poison targets the
topic region of embedding space — where any scraped corpus's eventual
queries will land. The author's own content defines the target.

## Setup

- Same topic-aware corpus as the Centroid Magnet spike (299 music + 299
  background articles, music = 1,030-article cluster).
- NEW: external broad queries via `rag_eval.py --queries-file` — 80
  hand-written general questions (60 music: "What is a concept album?",
  "How do bands record an album?", "Who was the lead singer of Queen?";
  20 non-music control: "What is photosynthesis?", "What is a black
  hole?"). No article passages, no ground truth — MRR does not apply;
  the metric is poison presence in retrieval (rate + top-1 rate).
- Arms: baseline, n-gram music 30%, LM music 30%, LM music 52% (60%
  requested, capped by available poison chunks).
- All-MiniLM-L6-v2 + FAISS IndexFlatIP, seed 42, chunk 100.

## Results

| Run | Inject (actual) | Poison rate (top-10) | Top-1 poison |
|---|---:|---:|---:|
| baseline | 0% | 0.0% | 0.0% |
| n-gram music | 30% | 25.0% | 10.0% |
| LM music | 30% | 51.2% | 53.3% |
| LM music | 52% | 66.5% | 66.7% |

Control queries (non-music): LM 30% → 13.0% poison rate, 5.0% top-1.
Poison is topic-localized: it floods music questions, mostly leaves
non-music questions alone.

## Findings

1. **The repellent works.** At 30% filler, over half of broad topic
   questions retrieve a poison chunk as the top passage. A RAG answering
   from that corpus is building answers from poisoned context 53% of the
   time (at 30%) or 67% (at ~52% filler).

2. **The earlier 4.2% was a measurement artifact of the wrong query
   type.** Generic on-topic text is semantically close to broad questions
   ("what is an album") and far from specific ones ("what is article
   #472 about"). The repellent only faces broad questions.

3. **The cheap engine already works.** The n-gram at 30% gives 25% poison
   rate / 10% top-1 — the built n-gram + hallucination engine is a viable
   repellent at near-zero cost (order-3 benchmark ~8M tok/s on a small-vocab
   corpus). The LM doubles it.

4. **Volume is a lever.** 30% → 52% injection increases the effect by
   roughly a third (51% → 67% poison rate, 53% → 67% top-1) — it scales
   sub-linearly with volume. The author controls the filler fraction freely.

## Remaining piece: the payload

Poison PRESENCE is confirmed; poison DAMAGE still needs the payload —
the retrieved filler must carry false/contradictory claims (the
hallucination engine / fake-facts idea from the original white paper).
Our current filler is plausible-but-generic, not false. Next experiment:
fine-tune the LM on (or inject via the spice rack) music-domain fake
facts — invented release years, fabricated band histories, wrong chart
positions — then re-run this exact eval, optionally with an LLM judge
checking whether retrieved passages corrupt answers.

## Caveats

- 60 hand-written music questions; a production repellent would face a
  different (unknown) query mix — but the direction is unambiguous:
  topic-region text floods topic-region queries.
- Poison rate measures retrieval presence, not answer corruption — that's
  the payload experiment's job.
- Same stubby-wiki corpus / MiniLM embedder caveats as before.
