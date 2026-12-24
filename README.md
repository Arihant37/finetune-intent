# Banking intent classification: fine-tuned MiniLM vs TF-IDF

Classifies a bank customer's message into one of 77 intents. A small transformer
(`all-MiniLM-L6-v2`, 22.7M parameters) is fine-tuned on CPU, compared with a
TF-IDF + logistic regression baseline, quantised to ONNX int8 and served with FastAPI.

## In plain words

A bank customer types a message, and the model says which of 77 things they are asking about. A small language model is trained for this and compared with a much simpler method, to see whether the extra work is worth it.

## Flow

```mermaid
flowchart LR
    D[Banking77 messages] --> S[Train and validation split]
    S --> B["Baseline: TF-IDF + logistic regression"]
    S --> F["MiniLM, full fine-tune"]
    S --> L["MiniLM with LoRA"]
    B --> T[Compare on the test set]
    F --> T
    L --> T
    L --> O[Export to ONNX int8]
    O --> A[FastAPI /predict]
```

## Sample output

Real `/predict` responses from the served int8 model:

```text
'my card has not arrived yet'                  -> card_arrival
'I was charged twice for the same payment'     -> transaction_charged_twice
'how do I change my PIN?'                      -> change_pin
'what is the weather today'                    -> card_delivery_estimate
```

The last line is deliberately off-topic: the model has no "none of these" class, so it still picks a banking intent.

## Results

Official test split (3,080 messages), one training run per model, seed 42.

| Model | Accuracy | Macro F1 | p50 / p95 latency | Size |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 91.04% | 91.06% | 2.1 / 2.7 ms | 26.8 MB |
| MiniLM, all weights trained (PyTorch) | 91.82% | 91.81% | 11.7 / 20.5 ms | 91.0 MB |
| MiniLM + LoRA, merged (PyTorch) | **92.47%** | **92.49%** | 9.5 / 14.3 ms | 91.0 MB |
| LoRA model, ONNX fp32 | 92.47% | 92.49% | 4.7 / 8.6 ms | 91.1 MB |
| LoRA model, ONNX int8 (served) | 91.98% | 91.99% | 2.0 / 3.4 ms | 23.0 MB |

Latency: one message at a time, tokenisation included, 514 test messages, Intel
Core Ultra 9 185H laptop, 4 threads for PyTorch and ONNX Runtime (the baseline
is single-threaded scikit-learn). Raw numbers are in `results.json`.

### Reading the numbers honestly

- The baseline is strong. The best transformer beats it by 1.4 points of
  accuracy, and the served int8 model by 0.9 points. For many uses the baseline
  would be the right choice: it trains in minutes and needs no deep learning stack.
- LoRA beating full fine-tuning does **not** show LoRA is better in general. It
  ran at a 10x higher learning rate (1e-3 vs 1e-4), neither rate was tuned, and
  both models were still improving at the last (5th) epoch.
- int8 costs about 0.5 points and makes the model 4x smaller and about 2x faster.
- One seed and no significance test, so treat sub-point gaps as noise-level.

## Method

- Data: Banking77 train file (10,003 rows) split, stratified, into 9,002 train and
  1,001 validation. The test file is used only by `evaluate.py`.
- Baseline: word 1-2 grams + character 2-5 grams; `C` picked from {1, 3, 10, 30, 100}
  on validation (30 won).
- Transformer: 5 epochs, batch 32, AdamW, linear warmup/decay, best epoch by
  validation macro F1.
- LoRA: r=16 on the query and value projections. BERT's pooler and the classifier
  head are trained too, because this checkpoint was built for mean pooling.
  324,941 trainable parameters, against 22.7M for full fine-tuning.
- The model exported to ONNX is chosen by validation score, not test score.

## Run it (Windows PowerShell, Python 3.12, CPU)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe baseline.py        # downloads the data, a few minutes
.\.venv\Scripts\python.exe train.py           # full fine-tune
.\.venv\Scripts\python.exe train.py --lora    # LoRA
.\.venv\Scripts\python.exe evaluate.py        # test metrics, ONNX export, results.json
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Training took 47 minutes (full) and 31 minutes (LoRA) on the laptop above, much
of it while other programs were competing for the CPU.

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"text":"my card has not arrived yet"}'
```

returns `intent: card_arrival` (score 0.91) and the top three intents.

## Limits

- There is no "none of these" class. "what is the weather today" comes back as
  `card_delivery_estimate` (score 0.52), so a real service would need
  out-of-scope detection.
- English only, and only the message types in Banking77.
- Not tested: concurrent load, batched ONNX inference, Linux or Docker, other
  seeds, other hardware. The API has no authentication or rate limit and is meant
  for local use.

## Files

| File | What it does |
|---|---|
| `data.py` | download, checksum, split, metrics |
| `baseline.py` | TF-IDF + logistic regression |
| `train.py` | fine-tuning, with or without LoRA |
| `evaluate.py` | test metrics, latency, size, ONNX export and int8 quantisation |
| `app.py` | FastAPI service |
| `test_project.py` | split, metric and API tests (API tests need a trained model) |

## Credits and licences

- Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), PolyAI,
  CC BY 4.0. Casanueva et al., "Efficient Intent Detection with Dual Sentence
  Encoders", 2020.
- Base model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  Apache 2.0.
