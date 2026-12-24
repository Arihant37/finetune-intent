"""Fine-tune MiniLM-L6 on Banking77: all weights, or LoRA adapters with --lora."""
import argparse
import json
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from data import ROOT, load, metrics

BASE = "sentence-transformers/all-MiniLM-L6-v2"  # Apache-2.0
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LEN = 96


def batches(tokenizer, texts, labels, size, shuffle=False):
    order = torch.randperm(len(texts)).tolist() if shuffle else range(len(texts))
    order = list(order)
    for start in range(0, len(order), size):
        idx = order[start:start + size]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt")
        yield enc, torch.tensor([labels[i] for i in idx])


@torch.inference_mode()
def predict(model, tokenizer, texts):
    model.eval()
    out = []
    for enc, _ in batches(tokenizer, texts, [0] * len(texts), 64):
        out += model(**enc).logits.argmax(-1).tolist()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    name = "lora" if args.lora else "full"
    set_seed(42)
    torch.set_num_threads(6)  # torch's default thrashed on a busy laptop CPU

    labels, (x_train, y_train), (x_val, y_val), _ = load()
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, revision=REVISION, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
    )
    lr = 1e-4
    if args.lora:
        # This checkpoint was trained for mean pooling, so BERT's pooler must train too.
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["query", "value"],
            modules_to_save=["pooler", "classifier"]))
        lr = 1e-3
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name}: {trainable:,} trainable parameters")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=0.01)
    steps = args.epochs * ((len(x_train) + 31) // 32)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    out = ROOT / "models" / name
    best, history, start = 0.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = count = 0
        for enc, y in batches(tokenizer, x_train, y_train, 32, shuffle=True):
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
            count += 1
        score = metrics(y_val, predict(model, tokenizer, x_val))
        history.append({"epoch": epoch, "loss": total / count, **score,
                        "minutes": (time.time() - start) / 60})
        print(json.dumps(history[-1]), flush=True)
        if score["macro_f1"] > best:
            best = score["macro_f1"]
            if args.lora:
                model.save_pretrained(out / "adapter")
            else:
                model.save_pretrained(out)
                tokenizer.save_pretrained(out)

    if args.lora:  # merge the best adapter so inference is a plain BERT
        from peft import PeftModel
        fresh = AutoModelForSequenceClassification.from_pretrained(
            BASE, revision=REVISION, num_labels=len(labels),
            id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
        )
        PeftModel.from_pretrained(fresh, out / "adapter").merge_and_unload().save_pretrained(out)
        tokenizer.save_pretrained(out)

    (out / "history.json").write_text(json.dumps(
        {"trainable_parameters": trainable, "epochs": history}, indent=2))


if __name__ == "__main__":
    main()
