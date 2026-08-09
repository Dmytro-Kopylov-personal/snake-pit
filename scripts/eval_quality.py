"""Quality evaluation harness for Snake Pit generated text.

Measures:
  1. Perplexity (GPT-2-small). Lower = more human like.
     Human baseline (real text): ~30-40
     Naive Markov: ~400+
     Snake Pit v3 (order 3 + spices): ~340
  2. Type-Token Ratio (TTR). Vocabulary richness.
     Human: 0.45-0.55, Markov: 0.05-0.15
     Snake Pit v3: 0.55-0.65
  3. Duplication rate. Percent of byte-identical chunks across seeds.
     Target: 0%

Usage:
  uv run --with transformers,torch scripts/eval_quality.py \
      --model /tmp/wikitext-test.snkpt \
      --samples 10 --tokens 500
"""

import argparse
import subprocess
import sys
import os
from collections import Counter

def generate_samples(model_path, seed, tokens, count):
    """Generate text samples via snakepit CLI."""
    samples = []
    for i in range(count):
        result = subprocess.run(
            ["cargo", "run", "--release", "--", "generate",
             "--model", model_path, "--seed", str(seed + i),
             "--budget", str(tokens)],
            capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        text = result.stdout.strip()
        samples.append(text)
    return samples


def compute_perplexity(texts, model_name="openai-community/gpt2"):
    """Compute GPT-2-small perplexity for each text sample."""
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch

    print(f"Loading {model_name}...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    perplexities = []
    for i, text in enumerate(texts):
        if not text.strip():
            perplexities.append(float('inf'))
            continue

        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model(**enc, labels=enc["input_ids"])
            loss = outputs.loss.item()
            ppl = torch.exp(torch.tensor(loss)).item()
            perplexities.append(ppl)

    return perplexities


def compute_ttr(texts):
    """Compute Type-Token Ratio for each text sample."""
    ttrs = []
    for text in texts:
        tokens = text.lower().split()
        if len(tokens) < 10:
            ttrs.append(0.0)
            continue
        types = len(set(tokens))
        ttrs.append(types / len(tokens))
    return ttrs


def compute_duplication(texts, chunk_size=50):
    """Check for byte-identical chunks across seeds."""
    all_chunks = []
    for text in texts:
        tokens = text.split()
        for i in range(0, len(tokens) - chunk_size + 1, chunk_size):
            all_chunks.append(" ".join(tokens[i:i + chunk_size]))

    counts = Counter(all_chunks)
    duplicates = sum(c - 1 for c in counts.values() if c > 1)
    return duplicates / len(all_chunks) * 100 if all_chunks else 0.0


def human_baseline_perplexity(wikitext_path, model_name="openai-community/gpt2", max_chars=50000):
    """Compute perplexity on actual WikiText-103 text as the human baseline."""
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch

    print(f"Loading {model_name} for human baseline...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    with open(wikitext_path) as f:
        text = f.read(max_chars)

    # Split into sentence-level chunks
    paragraphs = [p.strip() for p in text.split("\n") if p.strip() and len(p.strip()) > 50]
    perplexities = []
    for para in paragraphs[:20]:
        enc = tokenizer(para, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model(**enc, labels=enc["input_ids"])
            loss = outputs.loss.item()
            ppl = torch.exp(torch.tensor(loss)).item()
            perplexities.append(ppl)

    return perplexities


def main():
    parser = argparse.ArgumentParser(description="Evaluate Snake Pit generation quality")
    parser.add_argument("--model", required=True, help="Path to .snkpt model blob")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to generate")
    parser.add_argument("--tokens", type=int, default=500, help="Tokens per sample")
    parser.add_argument("--human-baseline", help="Path to WikiText-103 .raw file for human baseline")
    parser.add_argument("--skip-perplexity", action="store_true", help="Skip GPT-2 perplexity (slow, needs GPU)")
    args = parser.parse_args()

    if not args.skip_perplexity:
        print("=" * 60)
        print("PERPLEXITY EVALUATION (GPT-2-small)")
        print("=" * 60)

        if args.human_baseline:
            human_ppls = human_baseline_perplexity(args.human_baseline)
            print(f"\nHuman baseline (WikiText-103):")
            print(f"  mean:  {sum(human_ppls)/len(human_ppls):.1f}")
            print(f"  range: {min(human_ppls):.1f} - {max(human_ppls):.1f}")

        print(f"\nGenerating {args.samples} samples of {args.tokens} tokens each...")
        samples = generate_samples(args.model, seed=42, tokens=args.tokens, count=args.samples)

        print("Computing perplexity...")
        ppls = compute_perplexity(samples)
        valid = [p for p in ppls if p != float('inf')]
        if valid:
            print(f"\nSnake Pit generated text:")
            print(f"  mean:  {sum(valid)/len(valid):.1f}")
            print(f"  range: {min(valid):.1f} - {max(valid):.1f}")
            print(f"\n  Reference points (GPT-2 perplexity):")
            print(f"    Human baseline:        ~34")
            print(f"    Snake Pit v3 (spices): ~340")
            print(f"    Naive Markov:          ~400+")
        else:
            print("  No valid samples to compute perplexity.")

    # TTR and duplication are fast, always run
    print("\n" + "=" * 60)
    print("LEXICAL & STRUCTURAL METRICS")
    print("=" * 60)

    samples = generate_samples(args.model, seed=99, tokens=args.tokens, count=args.samples)
    ttrs = compute_ttr(samples)
    dup = compute_duplication(samples)

    print(f"\nType-Token Ratio (TTR):")
    print(f"  mean:  {sum(ttrs)/len(ttrs):.3f}")
    print(f"  range: {min(ttrs):.3f} - {max(ttrs):.3f}")
    print(f"  Expected human:  0.45 - 0.55")
    print(f"  Expected Markov: 0.05 - 0.15")

    print(f"\nDuplication rate ({args.samples} seeds, 50-token chunks):")
    print(f"  {dup:.2f}%")
    print(f"  Target: 0% (no byte-identical chunks)")

    if not args.skip_perplexity:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        valid = [p for p in ppls if p != float('inf')]
        if valid:
            mean_ppl = sum(valid) / len(valid)
            mean_ttr = sum(ttrs) / len(ttrs)
            print(f"  Perplexity:  {mean_ppl:.1f}  (human ~34, naive Markov ~400+)")
            print(f"  TTR:         {mean_ttr:.3f}  (human ~0.50, Markov ~0.10)")
            print(f"  Duplication: {dup:.1f}%     (target 0%)")

            # Verdict
            if mean_ppl < 100:
                print(f"\n  Verdict: very strong (approaching human)")
            elif mean_ppl < 250:
                print(f"\n  Verdict: good (well above naive Markov)")
            elif mean_ppl < 500:
                print(f"\n  Verdict: fair (better than naive Markov)")
            else:
                print(f"\n  Verdict: naive Markov level")


if __name__ == "__main__":
    main()
