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
