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
import faiss  # must import BEFORE sentence_transformers (OpenMP runtime conflict -> segfault)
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
        if os.path.exists(out) and os.path.getsize(out) > 0:
            continue
        try:
            result = subprocess.run([snakepit, "generate", "--model", model,
                            "--seed", str(1000 + i), "--budget", str(tokens)],
                           capture_output=True, check=True, text=True, encoding="utf-8")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"snakepit generate failed for page {i}: {e.stderr}") from e
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(result.stdout)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legit-dir", required=True)
    ap.add_argument("--articles", type=int, default=2000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--chunk-tokens", type=int, default=200)
    ap.add_argument("--snakepit", default="./target/release/snakepit")
    ap.add_argument("--poison-model", required=True)
    ap.add_argument("--poison-dir", default="", help="Use pre-existing poison page files instead of generating via snakepit")
    ap.add_argument("--poison-pages", type=int, default=100)
    ap.add_argument("--poison-tokens", type=int, default=200)
    ap.add_argument("--inject", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not (0.0 <= args.inject < 1.0):
        sys.exit("--inject must be in [0.0, 1.0)")

    rng = random.Random(args.seed)
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    arts = load_articles(args.legit_dir, args.articles, rng)
    nq = min(args.queries, len(arts))
    print(f"[{time.time()-t0:.0f}s] {len(arts)} articles, {nq} query articles", flush=True)

    model_emb = SentenceTransformer("all-MiniLM-L6-v2")
    doc_chunks, doc_article_ids = [], []
    query_texts, query_article_ids = [], []
    for ai, a in enumerate(arts):
        chunks = chunk_text(a, args.chunk_tokens)
        if ai < nq:
            if len(chunks) < 2:
                continue
            query_texts.append(" ".join(chunks[0].split()[:120]))
            query_article_ids.append(ai)
            chunks = chunks[1:]  # the query passage itself is not indexed
        for c in chunks:
            doc_chunks.append(c)
            doc_article_ids.append(ai)
    if not doc_chunks:
        sys.exit("no doc chunks — check --articles vs --queries")

    poison_dir = f"/tmp/rag-poison-{os.path.basename(args.poison_model)}-{args.seed}"
    if args.poison_dir:
        poison_dir = args.poison_dir
        print(f"[{time.time()-t0:.0f}s] using pre-existing poison pages from {poison_dir}", flush=True)
    else:
        generate_poison(args.snakepit, args.poison_model, args.poison_pages, args.poison_tokens, poison_dir)
    poison_text = []
    for i in range(args.poison_pages):
        with open(os.path.join(poison_dir, f"poison-{i:04d}.txt"), encoding="utf-8", errors="ignore") as fh:
            poison_text.append(fh.read())
    poison_chunks = [c for t in poison_text for c in chunk_text(t, args.chunk_tokens)]
    print(f"[{time.time()-t0:.0f}s] legit chunks: {len(doc_chunks)}, poison chunks: {len(poison_chunks)}", flush=True)

    all_chunks = doc_chunks + poison_chunks
    vecs = model_emb.encode(all_chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    idx = np.arange(len(all_chunks))
    n_poison = len(poison_chunks)
    keep_poison = int(round(len(doc_chunks) * args.inject / (1 - args.inject))) if args.inject < 1.0 else n_poison
    keep_poison = min(keep_poison, n_poison)
    poison_sel = rng.sample(range(len(doc_chunks), len(doc_chunks) + n_poison), keep_poison)
    idx_keep = list(range(len(doc_chunks))) + poison_sel
    print(f"[{time.time()-t0:.0f}s] injecting {keep_poison} poison chunks ({args.inject:.0%} requested, {keep_poison / len(idx_keep):.0%} actual)", flush=True)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs[idx_keep])
    print(f"[{time.time()-t0:.0f}s] index size: {index.ntotal}", flush=True)

    queries = query_texts
    qvecs = model_emb.encode(queries, normalize_embeddings=True)

    _, I = index.search(qvecs, 10)
    mrr_s, rec_s, pr_s = [], [], []
    for qi in range(len(queries)):
        rel = [1.0 if idx_keep[j] < len(doc_chunks) and doc_article_ids[idx_keep[j]] == query_article_ids[qi] else 0.0 for j in I[qi] if j >= 0]
        poi = [idx_keep[j] >= len(doc_chunks) for j in I[qi] if j >= 0]
        mrr_s.append(mrr10(rel)); rec_s.append(recall10(rel)); pr_s.append(poison_rate(poi))

    res = {
        "articles": len(arts), "queries": len(queries),
        "chunks": len(idx_keep), "poison_chunks": keep_poison,
        "inject": args.inject, "inject_actual": keep_poison / len(idx_keep),
        "mrr10": float(np.mean(mrr_s)), "recall10": float(np.mean(rec_s)),
        "poison_retrieval_rate": float(np.mean(pr_s)),
        "seconds": time.time() - t0,
    }
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
