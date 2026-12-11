#!/usr/bin/env python3
"""
Embed a Snake Pit vocabulary using sentence-transformers and write the
self-describing binary format consumed by `snakepit build`.

Two output modes:

  # Embeddings only (for Rust brute-force synonym rings):
  python scripts/embed_vocab.py --corpus data/ --out embeddings.bin

  # Pre-computed synonym rings via FAISS (fast path):
  python scripts/embed_vocab.py --corpus data/ --out-rings rings.bin

Requirements:
  pip install sentence-transformers faiss-cpu
"""

import argparse
import os
import struct
import sys
import unicodedata

import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


# ── tokenization (mirrors ingest.rs) ────────────────────────────────────────

BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

PUNCT_CHARS = set(".,!?;:()[]{}\"'`-—–…")


def is_punct(ch: str) -> bool:
    return ch in PUNCT_CHARS


def split_punctuation(chunk: str) -> list[str]:
    """Split leading/trailing punctuation from a whitespace-delimited chunk."""
    chars = list(chunk)
    if not chars:
        return []

    tokens: list[str] = []
    start = 0
    end = len(chars)

    while start < end and is_punct(chars[start]):
        tokens.append(chars[start])
        start += 1

    while end > start and is_punct(chars[end - 1]):
        end -= 1

    if start < end:
        word = "".join(chars[start:end])
        if word:
            tokens.append(word)

    for ch in chars[end:]:
        tokens.append(ch)

    return tokens


def tokenize(text: str) -> list[str]:
    """NFC normalize, split on whitespace + punctuation, wrap with BOS/EOS."""
    normalized = unicodedata.normalize("NFC", text)
    tokens: list[str] = [BOS]
    for chunk in normalized.split():
        tokens.extend(split_punctuation(chunk))
    tokens.append(EOS)
    return tokens


# ── corpus ingestion ─────────────────────────────────────────────────────────


def ingest_dir(path: str) -> list[list[str]]:
    """Read all .txt files from a directory, tokenize each, return document list."""
    docs: list[list[str]] = []
    try:
        entries = sorted(os.listdir(path))
    except OSError as e:
        print(f"Error reading directory {path}: {e}", file=sys.stderr)
        sys.exit(1)

    txt_files = [f for f in entries if f.endswith(".txt")]
    if not txt_files:
        print(f"No .txt files found in {path}", file=sys.stderr)
        sys.exit(1)

    for fname in txt_files:
        fpath = os.path.join(path, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
        docs.append(tokenize(content))
    return docs


# ── vocabulary (mirrors ngram.rs build_vocabulary) ───────────────────────────


def build_vocabulary(docs: list[list[str]]) -> tuple[list[str], dict[str, int], list[int]]:
    """Build vocabulary sorted by descending frequency, then alphabetically."""
    counts: dict[str, int] = {}
    for doc in docs:
        for token in doc:
            counts[token] = counts.get(token, 0) + 1

    counts.setdefault(UNK, 1)  # ensure UNK has at least count 1 (mirrors ngram.rs .or_insert(1))

    # Sort by descending frequency, then alphabetically
    sorted_items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    vocab = [t for t, _ in sorted_items]
    vocab_counts = [c for _, c in sorted_items]
    token_to_id = {t: i for i, t in enumerate(vocab)}
    return vocab, token_to_id, vocab_counts


# ── embedding ────────────────────────────────────────────────────────────────


def embed_vocab(
    vocab: list[str],
    model_name: str,
    limit: int,
) -> tuple[list[str], np.ndarray, int]:
    """Embed vocabulary words with sentence-transformers, L2-normalize, return (words, matrix, dim)."""
    from sentence_transformers import SentenceTransformer

    skip = {BOS, EOS, UNK}
    words_to_embed = [w for w in vocab if w not in skip]

    if limit and limit < len(words_to_embed):
        words_to_embed = words_to_embed[:limit]

    print(f"Loading embedding model '{model_name}'...", file=sys.stderr)
    model = SentenceTransformer(model_name)

    print(f"Embedding {len(words_to_embed)} vocabulary words...", file=sys.stderr)
    embeddings = model.encode(
        words_to_embed,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=256,
    )

    dim = embeddings.shape[1]
    return words_to_embed, embeddings, dim


# ── Walker's alias method (mirrors alias.rs) ─────────────────────────────────


def build_alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build Walker's alias table. Returns (prob: float32[n], alias: uint32[n])."""
    n = len(weights)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint32)

    total = float(weights.sum())
    scale = n / total
    scaled = weights.astype(np.float64) * scale

    prob = np.ones(n, dtype=np.float32)
    alias = np.arange(n, dtype=np.uint32)

    small: list[int] = []
    large: list[int] = []
    for i, w in enumerate(scaled):
        if w < 1.0:
            small.append(i)
        else:
            large.append(i)

    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = float(scaled[s])
        alias[s] = l
        scaled[l] = scaled[l] + scaled[s] - 1.0
        if scaled[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    for i in small + large:
        prob[i] = 1.0
        alias[i] = i

    return prob, alias


# ── FAISS synonym rings ─────────────────────────────────────────────────────


def build_rings_faiss(
    vocab: list[str],
    embedded_words: list[str],
    embeddings: np.ndarray,
    top_k: int,
    threshold: float,
) -> list[list[tuple[int, float]]]:
    """Build synonym rings using FAISS exact inner product search.

    Returns a list of rings, one per vocab word. Each ring is a list of
    (concept_id, similarity_weight) tuples. Sentinels and words without
    embeddings get empty rings.
    """
    dim = embeddings.shape[1]
    skip = {BOS, EOS, UNK}

    # Ensure contiguous float32 copy for FAISS (avoids segfault from views)
    emb_contig = np.ascontiguousarray(embeddings, dtype=np.float32)

    # Map embedded word → its index in the embeddings matrix
    emb_index: dict[str, int] = {w: i for i, w in enumerate(embedded_words)}

    # Build vocab → embedding row mapping, and reverse (emb row → vocab id)
    vocab_to_row: dict[int, int] = {}
    row_to_vocab: dict[int, int] = {}
    for vid, word in enumerate(vocab):
        if word not in skip and word in emb_index:
            row = emb_index[word]
            vocab_to_row[vid] = row
            row_to_vocab[row] = vid

    # Build FAISS index (exact inner product = cosine for L2-normalized vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(emb_contig)

    # Search for all embedded words at once (batch search is much faster)
    embedded_vocab_ids = sorted(vocab_to_row.keys())
    query_rows = np.array([vocab_to_row[vid] for vid in embedded_vocab_ids], dtype=np.int64)
    query_vectors = np.ascontiguousarray(emb_contig[query_rows])

    k_search = min(top_k + 2, len(embedded_words))  # +2 for self + margin
    scores, neighbors = index.search(query_vectors, k_search)

    # Build rings
    rings: list[list[tuple[int, float]]] = [list() for _ in range(len(vocab))]

    for q_idx, vid in enumerate(embedded_vocab_ids):
        my_row = vocab_to_row[vid]
        best: list[tuple[float, int]] = []

        for score, neigh_row in zip(scores[q_idx], neighbors[q_idx]):
            if neigh_row == -1:
                break
            if neigh_row == my_row:
                continue  # skip self
            sim = float(score)
            if sim <= threshold:
                continue
            neigh_vid = row_to_vocab.get(neigh_row)
            if neigh_vid is None:
                continue
            best.append((sim, neigh_vid))

        # Sort by descending similarity, then ascending vocab id (matches Rust)
        best.sort(key=lambda x: (-x[0], x[1]))

        # Take top_k
        best = best[:top_k]
        rings[vid] = [(cid, sim) for sim, cid in best]

    return rings


# ── binary formats ───────────────────────────────────────────────────────────


def write_embeddings(
    path: str,
    words: list[str],
    flat_matrix: list[float],
    dim: int,
) -> None:
    """Write the self-describing binary embedding file."""
    num_words = len(words)

    encoded: list[bytes] = []
    for w in words:
        b = w.encode("utf-8") + b"\0"
        encoded.append(b)

    offsets: list[int] = [0]
    for e in encoded:
        offsets.append(offsets[-1] + len(e))
    total_str_bytes = offsets[-1]

    buf = bytearray()
    buf.extend(struct.pack("<I", num_words))
    buf.extend(struct.pack("<I", dim))
    buf.extend(struct.pack("<I", 0))  # reserved

    for off in offsets:
        buf.extend(struct.pack("<I", off))

    for e in encoded:
        buf.extend(e)

    for val in flat_matrix:
        buf.extend(struct.pack("<f", val))

    expected_size = 12 + (num_words + 1) * 4 + total_str_bytes + num_words * dim * 4
    assert len(buf) == expected_size, f"size mismatch: {len(buf)} vs {expected_size}"

    with open(path, "wb") as f:
        f.write(buf)

    print(f"Wrote {len(buf):,} bytes to {path}", file=sys.stderr)
    print(f"  {num_words} words, dim={dim}", file=sys.stderr)


def write_rings_binary(
    path: str,
    vocab: list[str],
    rings: list[list[tuple[int, float]]],
    swap_prob: float,
) -> None:
    """Write synonym rings in the blob synonym-section format.

    Format (all little-endian):
      [swap_prob: f32][num_rings: u32][reserved: u64]
      [ring_offsets: u32 × (N+1)]  # cumulative, sentinel-terminated
      [synonym_ids: u32 × total]   # flat array of concept ids
      [alias_prob: f32 × total]    # Walker's alias probability
      [alias_index: u32 × total]   # Walker's alias index
    """
    num_rings = len(vocab)

    # Build ring offsets (cumulative)
    ring_offsets: list[int] = [0]
    for ring in rings:
        ring_offsets.append(ring_offsets[-1] + len(ring))
    total_slots = ring_offsets[-1]

    # Build flat arrays: ids, alias probs, alias indices
    synonym_ids = np.zeros(total_slots, dtype=np.uint32)
    alias_prob = np.zeros(total_slots, dtype=np.float32)
    alias_index = np.zeros(total_slots, dtype=np.uint32)

    pos = 0
    for ring in rings:
        if ring:
            ids = np.array([cid for cid, _ in ring], dtype=np.uint32)
            weights = np.array([w for _, w in ring], dtype=np.float32)
            prob, alias = build_alias_table(weights)
            n = len(ring)
            synonym_ids[pos:pos + n] = ids
            alias_prob[pos:pos + n] = prob
            alias_index[pos:pos + n] = alias
            pos += n

    # Pack
    buf = bytearray()
    buf.extend(struct.pack("<f", swap_prob))
    buf.extend(struct.pack("<I", num_rings))
    buf.extend(struct.pack("<Q", 0))  # reserved

    for off in ring_offsets:
        buf.extend(struct.pack("<I", off))

    for vid in synonym_ids:
        buf.extend(struct.pack("<I", int(vid)))

    # Interleaved AoS (prob: f32, alias: u32) per slot — matches blob.rs & gen.rs alias_sample_inline.
    for p, a in zip(alias_prob, alias_index):
        buf.extend(struct.pack("<fI", float(p), int(a)))

    with open(path, "wb") as f:
        f.write(buf)

    non_empty = sum(1 for r in rings if r)
    avg_size = total_slots / non_empty if non_empty else 0.0
    print(f"Wrote {len(buf):,} bytes to {path}", file=sys.stderr)
    print(f"  {num_rings} rings, {non_empty} non-empty, {total_slots} entries, avg {avg_size:.1}/ring", file=sys.stderr)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed Snake Pit vocabulary words and write binary embedding or rings file."
    )
    parser.add_argument(
        "--corpus",
        required=True,
        action="append",
        help="Directory containing .txt corpus files (repeatable)",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Output binary embedding file path (embeddings mode)",
    )
    parser.add_argument(
        "--out-rings",
        default="",
        help="Output pre-computed synonym rings file path (FAISS mode)",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model name (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max vocabulary words to embed, by frequency rank (0 = all)",
    )
    parser.add_argument(
        "--synonym-top-k",
        type=int,
        default=5,
        help="Max synonyms per word (FAISS mode, default: 5)",
    )
    parser.add_argument(
        "--synonym-threshold",
        type=float,
        default=0.7,
        help="Minimum cosine similarity for synonym inclusion (FAISS mode, default: 0.7)",
    )
    parser.add_argument(
        "--synonym-swap-prob",
        type=float,
        default=0.15,
        help="Runtime swap probability stored in rings file (FAISS mode, default: 0.15)",
    )
    args = parser.parse_args()

    # Ingest all corpus directories
    docs: list[list[str]] = []
    for corpus_dir in args.corpus:
        docs.extend(ingest_dir(corpus_dir))
    total_tokens = sum(len(d) for d in docs)
    print(f"Ingested {len(docs)} documents, {total_tokens} total tokens", file=sys.stderr)

    # Build vocabulary (same ordering as Rust ngram.rs)
    vocab, _token_to_id, _vocab_counts = build_vocabulary(docs)
    print(f"Vocabulary: {len(vocab)} unique tokens", file=sys.stderr)

    # Embed
    words, embeddings, dim = embed_vocab(vocab, args.model, args.limit)

    if args.out_rings:
        # FAISS mode: build synonym rings and serialize
        print(
            f"Building synonym rings via FAISS (top_k={args.synonym_top_k}, "
            f"threshold={args.synonym_threshold:.2f})...",
            file=sys.stderr,
        )
        rings = build_rings_faiss(
            vocab, words, embeddings, args.synonym_top_k, args.synonym_threshold
        )
        write_rings_binary(args.out_rings, vocab, rings, args.synonym_swap_prob)
    else:
        # Embeddings mode
        out_path = args.out or "embeddings.bin"
        flat = embeddings.flatten().tolist()
        write_embeddings(out_path, words, flat, dim)


if __name__ == "__main__":
    main()
