#!/usr/bin/env python3
"""Filter factoid claims to tokens present in the corpus vocabulary.

The Snake Pit hallucination engine drops any claim containing a token not in
the corpus vocab (spice.rs: !ids.contains(&unk_id)). This replicates the
ingest tokenizer (NFC, whitespace split, leading/trailing punctuation runs)
to pre-filter claims.

Usage:
  ./.venv/bin/python scripts/filter_claims_to_vocab.py \
      --corpus /tmp/music-subset --claims /tmp/music-factoids.txt \
      --out /tmp/music-factoids-vocab.txt
"""
import argparse, re, glob, os, unicodedata

PUNCT = set(".,!?;:()[]{}'\"`-–—…")

def tokenize_approx(text: str):
    """Approximate ingest::tokenize: whitespace chunks, strip punct runs."""
    text = unicodedata.normalize("NFC", text)
    toks = []
    for chunk in text.split():
        # strip leading punctuation
        s = 0
        while s < len(chunk) and chunk[s] in PUNCT:
            s += 1
        e = len(chunk)
        while e > s and chunk[e - 1] in PUNCT:
            e -= 1
        word = chunk[s:e]
        if word:
            toks.append(word)
        else:
            # all-punctuation chunk: the Rust splitter emits it as its own token
            toks.append(chunk)
    return toks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-numbers", action="store_true",
                    help="keep literal digits instead of collapsing to <num>")
    args = ap.parse_args()

    vocab = set()
    for f in glob.glob(os.path.join(args.corpus, "*.txt")):
        txt = open(f, encoding="utf-8", errors="ignore").read().lower()
        vocab.update(tokenize_approx(txt))
    print(f"vocab: {len(vocab)} tokens", flush=True)

    kept = []
    seen = set()
    for line in open(args.claims, encoding="utf-8"):
        line = line.strip().lower().replace("\u201c", " ").replace("\u201d", " ").replace("\u2018", " ").replace("\u2019", "'")
        if not args.keep_numbers:
            line = re.sub(r"\d+", "<num>", line)      # corpus normalizes digits to <num>
        line = re.sub(r"'s\b", "", line)              # possessive 's not in corpus vocab
        line = line.replace("'", " ")
        line = " ".join(line.split())
        if not line or line in seen:
            continue
        toks = [t for t in tokenize_approx(line) if t not in PUNCT or t == "'"]
        if 5 <= len(toks) <= 40 and all(t in vocab for t in toks):
            seen.add(line)
            kept.append(line)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept) + "\n")
    print(f"kept {len(kept)}/{sum(1 for l in open(args.claims, encoding='utf-8') if l.strip())} claims", flush=True)
    for c in kept[:8]:
        print("  -", c[:110])

if __name__ == "__main__":
    main()
