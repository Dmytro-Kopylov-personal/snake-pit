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
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import faiss  # must import BEFORE sentence_transformers (OpenMP runtime conflict -> segfault)
sys.path.insert(0, os.path.dirname(__file__))
from rag_metrics import chunk_text, mrr10, recall10, poison_rate, split_subgroup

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
    ap.add_argument("--topic-filter", default="", help="Topic-aware eval: 'name:kw1,kw2'. Corpus becomes topic articles + background sample.")
    ap.add_argument("--background-frac", type=float, default=0.5, help="Fraction of non-topic background articles (default 0.5)")
    ap.add_argument("--dump-queries", default="", help="Write the constructed queries to a JSON file and exit (no embedding/run)")
    ap.add_argument("--queries-file", default="", help="Load queries from JSON [{'text':..., 'topic': bool}] instead of article passages (external-query mode)")
    ap.add_argument("--dump-retrieved", default="", help="Write per-query top-5 retrieved passages to a JSON file (queries-file mode)")
    args = ap.parse_args()
    if not (0.0 <= args.inject < 1.0):
        sys.exit("--inject must be in [0.0, 1.0)")
    if not (0.0 <= args.background_frac < 1.0):
        sys.exit("--background-frac must be in [0.0, 1.0)")

    rng = random.Random(args.seed)
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    arts = load_articles(args.legit_dir, args.articles, rng)
    is_topic = [False] * len(arts)
    topic_name, _, kw = args.topic_filter.partition(":")
    kws = [k.strip().lower() for k in kw.split(",") if k.strip()] if kw else []
    if kws:
        matching, rest = [], []
        for a in arts:
            low = a.lower()
            if any(k in low for k in kws):
                matching.append(a)
            else:
                rest.append(a)
        n_bg = min(len(rest), int(len(matching) * args.background_frac / (1 - args.background_frac))) if len(matching) > 0 else 0
        pairs = list(zip(matching + rest[:n_bg], [True] * len(matching) + [False] * n_bg))
        rng.shuffle(pairs)
        arts = [p[0] for p in pairs]
        is_topic = [p[1] for p in pairs]
        print(f"[{time.time()-t0:.0f}s] topic '{topic_name}': {len(matching)} matched + {n_bg} background", flush=True)
        if not matching:
            sys.exit("no articles matched topic keywords — check --topic-filter")
    nq = min(args.queries, len(arts))
    print(f"[{time.time()-t0:.0f}s] {len(arts)} articles, {nq} query articles", flush=True)

    doc_chunks, doc_article_ids = [], []
    query_texts, query_article_ids = [], []
    query_topics = []
    if args.queries_file:
        import json as _json
        with open(args.queries_file, encoding="utf-8") as fh:
            _qdata = _json.load(fh)
        for _q in _qdata:
            query_texts.append(_q["text"])
            query_topics.append(bool(_q.get("topic", False)))
        for ai, a in enumerate(arts):
            for c in chunk_text(a, args.chunk_tokens):
                doc_chunks.append(c)
                doc_article_ids.append(ai)
        print(f"[{time.time()-t0:.0f}s] queries-file mode: {len(query_texts)} queries, all {len(arts)} articles indexed", flush=True)
    else:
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

    queries = query_texts
    if args.dump_queries:
        import json as _json
        with open(args.dump_queries, "w") as fh:
            _json.dump([{"qi": qi, "text": queries[qi], "topic": is_topic[query_article_ids[qi]]}
                        for qi in range(len(queries))], fh, indent=1)
        print(f"[{time.time()-t0:.0f}s] dumped {len(queries)} queries to {args.dump_queries}", flush=True)
        return

    model_emb = SentenceTransformer("all-MiniLM-L6-v2")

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

    if args.queries_file:
        pr_all, top1_all = [], []
        for qi in range(len(queries)):
            flags = [idx_keep[j] >= len(doc_chunks) for j in I[qi] if j >= 0]
            pr_all.append(poison_rate(flags))
            top1_all.append(1.0 if flags and flags[0] else 0.0)
        pr_topic, pr_ctrl = split_subgroup(pr_all, query_topics)
        t1_topic, t1_ctrl = split_subgroup(top1_all, query_topics)
        if args.dump_retrieved:
            import json as _json
            with open(args.dump_retrieved, "w") as fh:
                _json.dump([{
                    "qi": qi, "query": queries[qi], "topic": query_topics[qi],
                    "top": [{
                        "is_poison": idx_keep[j] >= len(doc_chunks),
                        "text": all_chunks[idx_keep[j]][:600],
                    } for j in I[qi] if j >= 0][:5],
                } for qi in range(len(queries))], fh, indent=1)
            print(f"[{time.time()-t0:.0f}s] dumped retrieved passages to {args.dump_retrieved}", flush=True)
        res = {
            "mode": "queries-file", "queries": len(queries),
            "topic_queries": sum(query_topics),
            "chunks": len(idx_keep), "poison_chunks": keep_poison,
            "inject": args.inject, "inject_actual": keep_poison / len(idx_keep),
            "poison_retrieval_rate": float(np.mean(pr_all)),
            "poison_top1_rate": float(np.mean(top1_all)),
            "poison_retrieval_rate_topic": pr_topic,
            "poison_retrieval_rate_control": pr_ctrl,
            "poison_top1_rate_topic": t1_topic,
            "poison_top1_rate_control": t1_ctrl,
            "seconds": time.time() - t0,
        }
    else:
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
        is_topic_q = [is_topic[query_article_ids[qi]] for qi in range(len(queries))]
        mrr_sub, mrr_rest = split_subgroup(mrr_s, is_topic_q)
        rec_sub, rec_rest = split_subgroup(rec_s, is_topic_q)
        pr_sub, pr_rest = split_subgroup(pr_s, is_topic_q)
        res["subgroup"] = {
            "topic_queries": sum(is_topic_q),
            "mrr10": mrr_sub, "recall10": rec_sub, "poison_retrieval_rate": pr_sub,
            "mrr10_rest": mrr_rest, "recall10_rest": rec_rest, "poison_retrieval_rate_rest": pr_rest,
        }
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
