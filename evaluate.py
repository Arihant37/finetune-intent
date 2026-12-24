"""Test-set accuracy, macro F1, single-query CPU latency and model size.

Also exports the transformer with the best *validation* macro F1 to ONNX (fp32 and int8).
"""
import json
import platform
import shutil
import time

import joblib
import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import MAX_LEN, MODEL_DIR, THREADS, Predictor
from data import ROOT, load, metrics
from train import predict


def latency_ms(classify, texts):
    """One query at a time, tokenisation included."""
    for text in texts[:20]:
        classify(text)
    times = []
    for text in texts:
        start = time.perf_counter()
        classify(text)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def mb(path):
    return path.stat().st_size / 1e6


def export_onnx(source):
    model = AutoModelForSequenceClassification.from_pretrained(source, attn_implementation="eager")
    model.eval()
    model.config.return_dict = False
    tokenizer = AutoTokenizer.from_pretrained(source)
    shutil.rmtree(MODEL_DIR, ignore_errors=True)
    tokenizer.save_pretrained(MODEL_DIR)
    model.config.save_pretrained(MODEL_DIR)
    sample = tokenizer(["where is my card", "hi"], padding=True, return_tensors="pt")
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        model, (sample["input_ids"], sample["attention_mask"]), str(MODEL_DIR / "model.onnx"),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(MODEL_DIR / "model.onnx", MODEL_DIR / "model.int8.onnx",
                     weight_type=QuantType.QInt8)


def main():
    torch.set_num_threads(THREADS)
    _, _, (x_val, y_val), (x_test, y_test) = load()
    sample = x_test[::6]
    results = {}

    baseline = joblib.load(ROOT / "models" / "baseline.joblib")  # our own file, never a download
    results["tfidf_logreg"] = {
        "val": metrics(y_val, baseline.predict(x_val)),
        "test": metrics(y_test, baseline.predict(x_test)),
        "latency": latency_ms(lambda t: baseline.predict([t]), sample),
        "size_mb": mb(ROOT / "models" / "baseline.joblib"),
    }

    for name in ("full", "lora"):
        source = ROOT / "models" / name
        model = AutoModelForSequenceClassification.from_pretrained(source).eval()
        tokenizer = AutoTokenizer.from_pretrained(source)

        @torch.inference_mode()
        def classify(text):
            enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            return model(**enc).logits.argmax(-1)

        results[f"minilm_{name}"] = {
            "val": metrics(y_val, predict(model, tokenizer, x_val)),
            "test": metrics(y_test, predict(model, tokenizer, x_test)),
            "latency": latency_ms(classify, sample),
            "size_mb": mb(source / "model.safetensors"),
        }

    chosen = max(("full", "lora"), key=lambda n: results[f"minilm_{n}"]["val"]["macro_f1"])
    export_onnx(ROOT / "models" / chosen)
    for key, file in (("onnx_fp32", "model.onnx"), ("onnx_int8", "model.int8.onnx")):
        predictor = Predictor(file)
        score = {split: metrics(y, [int(predictor.probabilities(t).argmax()) for t in x])
                 for split, x, y in (("val", x_val, y_val), ("test", x_test, y_test))}
        results[key] = {**score, "latency": latency_ms(predictor.probabilities, sample),
                        "size_mb": mb(MODEL_DIR / file)}

    for name, r in results.items():
        print(f"{name:18} test acc {r['test']['accuracy']:.4f}  macro F1 {r['test']['macro_f1']:.4f}  "
              f"p50 {r['latency']['p50_ms']:.1f} ms  p95 {r['latency']['p95_ms']:.1f} ms  "
              f"{r['size_mb']:.1f} MB")
    (ROOT / "results.json").write_text(json.dumps({
        "exported_from": chosen, "threads": THREADS, "latency_queries": len(sample),
        "machine": platform.processor(), "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
