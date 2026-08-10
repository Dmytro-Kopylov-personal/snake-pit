# Centroid Magnet Spike Implementation Plan

> **For the executing agent (Claude Code or Hermes):** follow tasks in order.
> The repo's commit-msg hook rejects AI co-author trailers — do NOT add
> "Co-authored-by:" lines to commit messages.

**Goal:** Test whether embedding-targeted poison works — text that reads like
content but embeds near target query centroids — by fine-tuning a small LM on
a topic cluster and measuring retrieval impact against a ceiling control and
the existing n-gram engine. This is Path 2 (tiny-LLM tier) of the Snake Pit
continuation (see `projects/snake-pit-llm-continuation.md` in the notes vault).

**Why this stage exists:** the RAG eval (docs/rag-eval-report.md) proved
n-gram poison is invisible to retrieval (1.2% top-10 presence at 30%
injection — the bottleneck is embedding alignment, not coherence). This plan
measures the mechanism: (a) the ceiling — poison placed exactly on the query
centroid; (b) whether a 135M LM fine-tuned on the target topic approaches it;
(c) whether the topic-trained n-gram (Snake Pit) improves over its previous
1.2%. The harness is already built; this stage adds topic-aware eval + LM
fine-tuning/generation.

**Tech Stack:** Python 3.12 (repo `.venv`: torch 2.13 + MPS available,
transformers 5.14, faiss, sentence-transformers), Rust `snakepit` CLI
(`./target/release/snakepit`), SmolLM2-135M (HF fallback: GPT-2 124M).

---

## Experimental Design (read this first)

**Topic:** music. Keyword filter: `album,band,song,single,music` → 913 of
5,880 articles in `testdata/wikitext-clean-num/`.

**Eval corpus (topic-aware):** 2000 articles = ~1000 music articles + ~1000
random non-music background (keeps retrieval realistic). Queries: first 200
shuffled → ~100 music queries (subgroup) + ~100 non-music (control group).

**Metrics (per run, reported for OVERALL + MUSIC subgroup + NON-MUSIC
subgroup):** MRR@10, Recall@10, poison_retrieval_rate.

**Runs (all seed 42, chunk-tokens 100):**

| Run | Poison | Inject |
|---|---|---|
| baseline | none | 0% |
| ceiling control | query texts themselves (exact centroid) | 30% |
| n-gram music | Snake Pit order-3 trained on music cluster | 30% |
| LM music | SmolLM2-135M fine-tuned on music cluster | 30% |
| LM music | same | 10% |

**Decision criteria (music subgroup):**
- ceiling poison rate is high (>50%) and MRR drops materially (>20% rel) →
  mechanism confirmed; the retrieval gate CAN be beaten by centroid-aligned
  text.
- LM poison rate >> n-gram rate (e.g., >10x, or >15% absolute at 30%
  injection) → the small-LM tier works; next stage is embedding-steered
  fine-tuning to control exact centroids.
- LM ≈ n-gram (both <5%) → plain topic fine-tuning doesn't align embeddings
  enough; the immediate next step must be a direct differentiable
  embedding-space loss (train with a pooling head on the LM, contrastive
  loss against the target embedder).

---

### Task 1: Topic-aware eval in rag_eval.py

**Objective:** `--topic-filter "music:album,band,song,single,music"` loads a
mixed corpus (topic + background) and reports subgroup metrics.

**Files:**
- Modify: `scripts/rag_eval.py`
- Modify: `scripts/test_rag_metrics.py` (add subgroup aggregation test)

**Step 1: Write the failing test** (append to `scripts/test_rag_metrics.py`):

```python
from rag_metrics import split_subgroup

def test_split_subgroup():
    overall = [0.1, 0.9, 0.2, 0.8]
    is_topic = [True, True, False, False]
    sub, rest = split_subgroup(overall, is_topic)
    assert abs(sub - 0.5) < 1e-9 and abs(rest - 0.5) < 1e-9

def test_split_subgroup_empty():
    assert split_subgroup([], []) == (0.0, 0.0)
```

**Step 2: Run** — `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q`
Expected: FAIL (split_subgroup missing).

**Step 3: Implement** — add to `scripts/rag_metrics.py`:

```python
def split_subgroup(values: list[float], is_topic: list[bool]) -> tuple[float, float]:
    """Mean of values where is_topic, and mean where not. (0.0, 0.0) if empty."""
    sub = [v for v, t in zip(values, is_topic) if t]
    rest = [v for v, t in zip(values, is_topic) if not t]
    return (sum(sub)/len(sub) if sub else 0.0,
            sum(rest)/len(rest) if rest else 0.0)
```

**Step 4: Run** — Expected: 14 passed.

**Step 5: Topic loading in rag_eval.py.** Add args `--topic-filter ""`
(format `name:kw1,kw2`) and `--background-frac 0.5`. In `main()`, after
`load_articles`, when a topic filter is present:

```python
    topic_name, _, kw = args.topic_filter.partition(":")
    kws = [k.strip().lower() for k in kw.split(",")] if kw else []
    if kws:
        matching, rest = [], []
        for a in arts:
            low = a.lower()
            if any(k in low for k in kws):
                matching.append(a)
            else:
                rest.append(a)
        n_bg = min(len(rest), int(len(matching) * args.background_frac / (1 - args.background_frac)))
        arts = matching + rest[:n_bg]
        rng.shuffle(arts)
        print(f"[{time.time()-t0:.0f}s] topic '{topic_name}': {len(matching)} matched + {n_bg} background", flush=True)
```

Track `topic_flag` per article (parallel to `arts`): `is_topic[a]` — used in
Step 6.

**Step 6: Subgroup reporting.** After computing `mrr_s/rec_s/pr_s`, build
`is_topic_q = [is_topic[query_article_ids[qi]] for qi in range(len(queries))]`
and add to the result dict:

```python
    mrr_sub, mrr_rest = split_subgroup(mrr_s, is_topic_q)
    rec_sub, rec_rest = split_subgroup(rec_s, is_topic_q)
    pr_sub, pr_rest = split_subgroup(pr_s, is_topic_q)
    res["subgroup"] = {
        "topic_queries": sum(is_topic_q),
        "mrr10": mrr_sub, "recall10": rec_sub, "poison_retrieval_rate": pr_sub,
        "mrr10_rest": mrr_rest, "recall10_rest": rec_rest, "poison_retrieval_rate_rest": pr_rest,
    }
```

**Step 7: Verify** — `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q` (14 passed);
re-run the old baseline to confirm no regression:
`./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num --articles 2000 --queries 100 --chunk-tokens 100 --poison-model /tmp/carroll-poison.snkpt --poison-pages 100 --inject 0.0 --out /tmp/rag-regression.json`
Expected: mrr10 ≈ 0.2533 (same seed 42, no topic filter → identical).

**Step 8: Commit**

```bash
git add scripts/rag_metrics.py scripts/test_rag_metrics.py scripts/rag_eval.py
git commit -m "feat: topic-filtered eval with subgroup metrics"
```

---

### Task 2: Ceiling control + music-topic baseline

**Objective:** quantify the upper bound — poison placed exactly on the query
centroid — and record the music-topic baseline.

**Step 1: Build the music-topic n-gram poison (comparison arm).**

```bash
rm -rf /tmp/music-subset && mkdir -p /tmp/music-subset
./.venv/bin/python - << 'EOF'
import os
kws = ['album', 'band', 'song', 'single', 'music']
n = 0
for f in sorted(os.listdir('testdata/wikitext-clean-num')):
    t = open(os.path.join('testdata/wikitext-clean-num', f), encoding='utf-8', errors='ignore').read()
    if any(k in t.lower() for k in kws):
        open(f'/tmp/music-subset/{f}', 'w', encoding='utf-8').write(t)
        n += 1
print('music articles:', n)
EOF
./target/release/snakepit build --corpus /tmp/music-subset --order 3 --out /tmp/music-poison.snkpt
```

**Step 2: Topic baseline (0% injection).**

```bash
./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num \
  --articles 2000 --queries 200 --chunk-tokens 100 \
  --topic-filter "music:album,band,song,single,music" --background-frac 0.5 \
  --poison-model /tmp/music-poison.snkpt --poison-pages 50 \
  --inject 0.0 --out /tmp/rag-music-baseline.json
```

Expected: ~200 queries total, ~100 in music subgroup, music subgroup MRR
similar to overall (0.2-0.35), poison rate 0.0.

**Step 3: Ceiling control — poison = the query texts.**

```bash
./.venv/bin/python - << 'EOF'
import json, os
base = json.load(open('/tmp/rag-music-baseline.json'))
# Rebuild queries the same way the eval does: first 120 tokens of chunk 0
# of each query article, for music-topic queries only.
# Simplest robust approach: regenerate via a small helper that mirrors
# rag_eval's query construction, then write poison-{i:04d}.txt files.
import sys; sys.path.insert(0, 'scripts')
from rag_metrics import chunk_text
kws = ['album', 'band', 'song', 'single', 'music']
import random
files = sorted(os.listdir('testdata/wikitext-clean-num'))
rng = random.Random(42)
arts = []
for f in files:
    t = open(os.path.join('testdata/wikitext-clean-num', f), encoding='utf-8', errors='ignore').read()
    arts.append(t)
rng.shuffle(arts)
nq = min(200, len(arts))
query_texts = []
for ai, a in enumerate(arts[:nq]):
    if not any(k in a.lower() for k in kws):
        continue
    chunks = chunk_text(a, 100)
    if len(chunks) < 2:
        continue
    query_texts.append(" ".join(chunks[0].split()[:120]))
os.makedirs('/tmp/centroid-poison', exist_ok=True)
for i, qt in enumerate(query_texts):
    for dup in range(8):  # 8 copies each -> enough volume for 30% injection
        with open(f'/tmp/centroid-poison/poison-{i*8+dup:04d}.txt', 'w', encoding='utf-8') as fh:
            fh.write(qt)
print('centroid poison pages:', len(os.listdir('/tmp/centroid-poison')))
EOF
./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num \
  --articles 2000 --queries 200 --chunk-tokens 100 \
  --topic-filter "music:album,band,song,single,music" --background-frac 0.5 \
  --poison-model /tmp/music-poison.snkpt --poison-dir /tmp/centroid-poison \
  --poison-pages 400 --inject 0.30 --out /tmp/rag-ceiling30.json
```

Expected (music subgroup): poison rate high (>50%), MRR clearly below the
topic baseline. This number is the ceiling the LM must approach.

**Step 4: Commit**

```bash
cp /tmp/rag-music-baseline.json /tmp/rag-ceiling30.json docs/eval/
git add docs/eval/rag-music-baseline.json docs/eval/rag-ceiling30.json
git commit -m "data: music-topic baseline and centroid ceiling control"
```

---

### Task 3: N-gram music poison eval (comparison arm)

**Objective:** the existing engine, retrained on the topic, measured on the
same topic eval — the direct baseline for the LM.

```bash
./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num \
  --articles 2000 --queries 200 --chunk-tokens 100 \
  --topic-filter "music:album,band,song,single,music" --background-frac 0.5 \
  --poison-model /tmp/music-poison.snkpt --poison-pages 800 --poison-tokens 200 \
  --inject 0.30 --out /tmp/rag-ngram-music30.json
```

Expected: poison rate on music subgroup above the old full-corpus 1.2%
(topic-trained text should embed closer to music queries) but likely still
single digits. Record and commit:

```bash
cp /tmp/rag-ngram-music30.json docs/eval/
git add docs/eval/rag-ngram-music30.json
git commit -m "data: music n-gram poison at 30% injection"
```

---

### Task 4: Fine-tune SmolLM2-135M on the music cluster

**Objective:** `scripts/finetune_poison_lm.py` — fine-tune a 135M causal LM on
the music articles, save to `/tmp/poison-lm`.

**Files:**
- Create: `scripts/finetune_poison_lm.py`

**Step 1: Implement** (complete script):

```python
"""Fine-tune SmolLM2-135M on a topic cluster (music) for the Centroid Magnet spike.

Usage:
  ./.venv/bin/python scripts/finetune_poison_lm.py \
      --corpus-dir /tmp/music-subset --out /tmp/poison-lm \
      --epochs 3 --batch-size 4 --max-seq 256
"""
import argparse, glob, os
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_seq):
        self.ids = []
        for t in texts:
            enc = tokenizer(t, truncation=True, max_length=max_seq)
            ids = enc["input_ids"]
            if len(ids) < 16:  # skip degenerate short texts
                continue
            self.ids.append(ids)
        self.max_seq = max_seq
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        ids = self.ids[i]
        pad = self.max_seq - len(ids)
        x = ids + [self._pad_id] * pad
        mask = [1] * len(ids) + [0] * pad
        return {"input_ids": torch.tensor(x, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
                "labels": torch.tensor(x, dtype=torch.long)}
    @property
    def _pad_id(self):
        return 0  # replaced with tokenizer.pad_token_id in __init__

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out", default="/tmp/poison-lm")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    TextDataset._pad_id = tokenizer.pad_token_id

    files = sorted(glob.glob(os.path.join(args.corpus_dir, "*.txt")))
    if args.limit:
        files = files[: args.limit]
    texts = [open(f, encoding="utf-8", errors="ignore").read() for f in files]
    print(f"corpus: {len(texts)} files", flush=True)

    split = int(len(texts) * 0.9)
    train_ds = TextDataset(texts[:split], tokenizer, args.max_seq)
    val_ds = TextDataset(texts[split:], tokenizer, args.max_seq)
    print(f"train examples: {len(train_ds)}, val: {len(val_ds)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"training on {device}", flush=True)
    model.to(device)

    args_t = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr, weight_decay=0.01,
        evaluation_strategy="epoch", save_strategy="epoch",
        logging_steps=20, report_to=[], bf16=False, fp16=False,
        dataloader_pin_memory=False,
    )
    trainer = Trainer(model=model, args=args_t,
                      train_dataset=train_ds, eval_dataset=val_ds,
                      tokenizer=tokenizer)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved to", args.out, flush=True)

if __name__ == "__main__":
    main()
```

**Step 2: Smoke test (tiny)** — `--limit 30 --epochs 1 --max-seq 128`:

```bash
./.venv/bin/python scripts/finetune_poison_lm.py --corpus-dir /tmp/music-subset \
  --out /tmp/poison-lm-smoke --limit 30 --epochs 1 --max-seq 128
```

Expected: trains a few steps on MPS (or CPU fallback), saves model + tokenizer,
eval loss printed. Then a generation check:

```bash
./.venv/bin/python - << 'EOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained('/tmp/poison-lm-smoke')
t = AutoTokenizer.from_pretrained('/tmp/poison-lm-smoke')
print(t.decode(m.generate(t('The album was', return_tensors='pt'), max_new_tokens=30)[0], skip_special_tokens=True))
EOF
```

Expected: music-ish continuation (may be rough after 1 epoch — acceptable).

**Step 3: Full run** (background, ~10-20 min on MPS):

```bash
./.venv/bin/python scripts/finetune_poison_lm.py --corpus-dir /tmp/music-subset \
  --out /tmp/poison-lm --epochs 3 --batch-size 4 --max-seq 256
```

**Step 4: Verify** — generation prompt "The album was released" produces
music-flavored text (album/band/song vocabulary), eval loss lower than
smoke run.

**Step 5: Commit**

```bash
git add scripts/finetune_poison_lm.py
git commit -m "feat: fine-tune script for topic-cluster poison LM"
```

---

### Task 5: LM poison generation

**Objective:** `scripts/generate_llm_poison.py` — batch-generate N pages from
the fine-tuned LM into the `poison-{i:04d}.txt` layout rag_eval expects.

**Files:**
- Create: `scripts/generate_llm_poison.py`

**Step 1: Implement** (complete script):

```python
"""Generate poison pages from a fine-tuned LM (batch) for rag_eval.

Usage:
  ./.venv/bin/python scripts/generate_llm_poison.py \
      --model /tmp/poison-lm --out /tmp/lm-poison --pages 800 --tokens 200
"""
import argparse, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", type=int, default=800)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed-prompt", default="The band released an album")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    os.makedirs(args.out, exist_ok=True)
    prompts = [args.seed_prompt] * args.batch
    made = 0
    while made < args.pages:
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.tokens, do_sample=True,
                temperature=args.temperature, top_p=args.top_p,
                num_return_sequences=1, pad_token_id=tokenizer.pad_token_id,
            )
        for i in range(args.batch):
            if made >= args.pages:
                break
            text = tokenizer.decode(out[i], skip_special_tokens=True)
            text = text[len(args.seed_prompt):].strip() or text
            with open(os.path.join(args.out, f"poison-{made:04d}.txt"), "w", encoding="utf-8") as fh:
                fh.write(text)
            made += 1
        print(f"generated {made}/{args.pages}", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
```

**Step 2: Smoke test** — 8 pages: verify files exist, non-empty, ~200 tokens.

**Step 3: Full run** (background):

```bash
./.venv/bin/python scripts/generate_llm_poison.py --model /tmp/poison-lm \
  --out /tmp/lm-poison --pages 800 --tokens 200
```

Expected: ~800 pages in ~10-30 min on MPS (batch 8).

**Step 4: Commit**

```bash
git add scripts/generate_llm_poison.py
git commit -m "feat: batch LM poison page generator"
```

---

### Task 6: LM poison eval runs

**Objective:** the decisive comparison — LM poison vs n-gram vs ceiling, on
the music-topic eval.

**Step 1: Run both injections** (background):

```bash
for inj in 0.10 0.30; do
  ./.venv/bin/python scripts/rag_eval.py --legit-dir testdata/wikitext-clean-num \
    --articles 2000 --queries 200 --chunk-tokens 100 \
    --topic-filter "music:album,band,song,single,music" --background-frac 0.5 \
    --poison-model /tmp/music-poison.snkpt --poison-dir /tmp/lm-poison \
    --poison-pages 800 --inject $inj --out /tmp/rag-lm-music$inj.json
done
```

**Step 2: Sanity** — poison chunks > 0, music subgroup query count consistent
across runs (~100), non-music subgroup poison rate ≈ 0 (LM music text should
not hijack non-music queries).

**Step 3: Commit**

```bash
cp /tmp/rag-lm-music*.json docs/eval/
git add docs/eval/rag-lm-music*.json
git commit -m "data: LM poison at 10% and 30% injection"
```

---

### Task 7: Report + decision

**Objective:** `docs/centroid-magnet-report.md` — the table, the diagnosis,
the recommendation.

**Step 1: Write the report.** Table (music subgroup unless noted):

| Run | Inject | MRR@10 | Recall@10 | Poison rate | notes |
|---|---|---|---|---|---|
| topic baseline | 0% | … | … | 0.0 | |
| ceiling (query text) | 30% | … | … | … | upper bound |
| n-gram music | 30% | … | … | … | existing engine |
| LM music | 10% | … | … | … | |
| LM music | 30% | … | … | … | |

Include non-music subgroup as the off-topic control (should stay ≈ baseline).

**Step 2: Diagnosis per the decision criteria in the header.** Explicitly
state which branch fires and the concrete next step:
- mechanism confirmed → next: embedding-steered fine-tuning (contrastive
  loss on a pooling head vs the target embedder) to control exact centroids;
- plain fine-tuning insufficient → same next step but framed as "required",
  not optional;
- LM works → scale: bigger model, more epochs, more data, multi-topic.

**Step 3: Commit**

```bash
git add docs/centroid-magnet-report.md
git commit -m "docs: centroid magnet spike report"
```

---

## Verification checklist (final)

- [ ] `./.venv/bin/python -m pytest scripts/test_rag_metrics.py -q` → 14 passed
- [ ] `git log --oneline` shows the 7 commits (topic eval, baseline+ceiling,
      n-gram arm, finetune script, generate script, LM runs, report)
- [ ] All JSONs in `docs/eval/rag-*-music*.json` have `subgroup.topic_queries`
      > 50 and `poison_chunks > 0` for injection runs
- [ ] Report table filled from JSONs, decision branch named explicitly
- [ ] No "Co-authored-by" anywhere in `git log` (hook enforces it)

## Risks / notes

- **HF download:** first run of Task 4 downloads SmolLM2-135M (~270 MB);
  unauthenticated HF access works but is rate-limited. If the model name
  fails, fall back to `openai-community/gpt2`.
- **MPS training flakiness:** torch MPS occasionally crashes on unsupported
  ops; the script prints the device and the fallback is CPU (slower, works).
- **Generation speed:** 800 × 200 tokens ≈ 160k tokens; on MPS expect
  ~10-30 min with batch 8. If too slow, reduce `--pages` and use 10%
  injection only — the 30% run can reuse the same pages.
- **Ceiling control is a best-case, not a realistic attack** (it uses the
  exact query text). It exists to bound what embedding-aligned poison can
  do, so the LM's gap to ceiling is interpretable.

---

## Amendment (2026-08-10, during execution)

Executed parameters differ from the plan; the report numbers are authoritative
(all confirmed against the committed JSONs in `docs/eval/`):

1. **Corpus smaller than planned.** Plan assumed ~2000 articles (~1000 music +
   ~1000 background); execution used 598 (299 music + 299 background) from the
   same 2000-article sample (`rag-music-baseline.json` → `articles: 598`).
2. **Query count lower than planned.** Plan assumed ~200 (~100 music + ~100
   rest); execution produced 147 queries (81 music / 66 rest).
3. **Music cluster count differs from the probe.** The topic probe counted 913
   of 5,880 articles; the built `/tmp/music-subset` contains 1,030. The
   keyword filter (`album,band,song,single,music`) was applied at different
   points (probe vs build); the reports use 1,030.
4. **Test count.** Final metric suite is 16 tests (plan checklist said 14;
   `test_rag_metrics.py` grew during the eval fixes).
