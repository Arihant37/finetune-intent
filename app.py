"""FastAPI service for the int8 ONNX intent classifier.

    uvicorn app:app --port 8000
"""
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "models" / "onnx"
MAX_LEN = 96
THREADS = 4


class Predictor:
    def __init__(self, file="model.int8.onnx", model_dir=MODEL_DIR):
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(str(model_dir / file), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.labels = AutoConfig.from_pretrained(model_dir).id2label

    def probabilities(self, text):
        enc = self.tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="np")
        logits = self.session.run(None, {k: enc[k] for k in ("input_ids", "attention_mask")})[0][0]
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=1000, pattern=r"\S")


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor()
    yield


app = FastAPI(title="Banking77 intent classifier", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(query: Query):
    predictor = app.state.predictor
    probs = predictor.probabilities(query.text)
    top = probs.argsort()[::-1][:3]
    return {"intent": predictor.labels[int(top[0])],
            "top3": [{"intent": predictor.labels[int(i)], "score": round(float(probs[i]), 4)}
                     for i in top]}
