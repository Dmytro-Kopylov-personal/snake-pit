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
        self.max_seq = max_seq
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        for t in texts:
            enc = tokenizer(t, truncation=True, max_length=max_seq)
            ids = enc["input_ids"]
            if len(ids) < 16:
                continue
            self.ids.append(ids)
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        ids = self.ids[i]
        pad = self.max_seq - len(ids)
        x = ids + [self.pad_id] * pad
        labels = ids + [-100] * pad
        mask = [1] * len(ids) + [0] * pad
        return {"input_ids": torch.tensor(x, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}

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
        eval_strategy="epoch", save_strategy="epoch",
        logging_steps=20, report_to=[], bf16=False, fp16=False,
        dataloader_pin_memory=False,
    )
    trainer = Trainer(model=model, args=args_t,
                      train_dataset=train_ds, eval_dataset=val_ds,
                      processing_class=tokenizer)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved to", args.out, flush=True)

if __name__ == "__main__":
    main()
