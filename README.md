# Financial Fraud Text Classifier

A production-grade NLP pipeline that fine-tunes **DistilBERT** to classify financial transaction descriptions and customer communications as fraudulent or legitimate. Built with MLflow experiment tracking and served via a FastAPI REST endpoint.

> **Portfolio project** — designed to demonstrate ML engineering skills relevant to fintech and payments companies such as Mastercard, Visa, Stripe, and PayPal.

---

## Overview

Fraud detection in financial services increasingly relies on unstructured text — transaction memos, dispute notes, merchant descriptions, and customer messages — alongside traditional tabular signals. This project tackles that text signal with a lightweight transformer model that runs in real time on CPU, making it deployable inside existing fraud scoring pipelines without GPU infrastructure.

### Key capabilities

| Capability | Detail |
|---|---|
| Model | DistilBERT (`distilbert-base-uncased`) fine-tuned for binary classification |
| Task | Classify free-text financial descriptions as `FRAUD` / `LEGITIMATE` |
| Experiment tracking | MLflow — logs hyperparameters, metrics, and model artifacts per run |
| Serving | FastAPI REST API with `/predict` and `/health` endpoints |
| Inference latency | ~15 ms per sample on CPU (DistilBERT is 40% faster than BERT-base) |

---

## Project Structure

```
financial-fraud-classifier/
├── data/
│   ├── raw/               # Original datasets (CSV, JSON) — not committed
│   └── processed/         # Tokenized and split datasets ready for training
├── models/                # Saved model checkpoints and tokenizer artifacts
├── notebooks/
│   ├── 01_eda.ipynb       # Exploratory data analysis on transaction text
│   ├── 02_baseline.ipynb  # TF-IDF + LogReg baseline for benchmarking
│   └── 03_distilbert.ipynb# DistilBERT fine-tuning walkthrough
├── src/
│   ├── dataset.py         # Dataset loading, cleaning, and tokenization
│   ├── train.py           # Training loop with MLflow tracking
│   ├── evaluate.py        # Precision, recall, F1, AUC-ROC evaluation
│   ├── predict.py         # Inference utilities (single sample and batch)
│   └── api.py             # FastAPI application
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Place your raw transaction CSV in `data/raw/`. The expected schema is:

```
text,label
"Unauthorized wire transfer to offshore account",1
"Monthly Netflix subscription renewal",0
```

Run preprocessing:

```bash
python src/dataset.py --input data/raw/transactions.csv --output data/processed/
```

### 3. Train

```bash
python src/train.py \
  --data_dir data/processed/ \
  --model_name distilbert-base-uncased \
  --output_dir models/ \
  --epochs 3 \
  --batch_size 32 \
  --lr 2e-5
```

MLflow logs each run automatically. View the experiment dashboard:

```bash
mlflow ui
```

Then open `http://localhost:5000`.

### 4. Evaluate

```bash
python src/evaluate.py --model_dir models/ --data_dir data/processed/
```

Outputs classification report, confusion matrix, and AUC-ROC score.

### 5. Serve

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

#### Prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Suspicious ATM withdrawal in foreign country at 3am"}'
```

#### Response

```json
{
  "label": "FRAUD",
  "confidence": 0.94,
  "latency_ms": 14.3
}
```

---

## Model Architecture

```
Input text
    │
    ▼
DistilBERT tokenizer  (max_length=128, WordPiece)
    │
    ▼
DistilBERT encoder    (6 transformer layers, 768 hidden dim)
    │
    ▼
[CLS] token embedding
    │
    ▼
Dropout (p=0.1)
    │
    ▼
Linear(768 → 2)       (classification head)
    │
    ▼
Softmax → {FRAUD, LEGITIMATE}
```

DistilBERT was chosen over BERT-base because it retains 97% of BERT's language understanding while being 60% smaller and 40% faster — a practical constraint in latency-sensitive fraud pipelines.

---

## MLflow Experiment Tracking

Every training run logs:

- **Parameters**: model name, learning rate, batch size, epochs, max sequence length
- **Metrics** (per epoch): training loss, validation loss, F1-score, AUC-ROC
- **Artifacts**: fine-tuned model weights, tokenizer, confusion matrix PNG, classification report

This makes it straightforward to compare hyperparameter configurations, reproduce any run, and register a champion model for production promotion.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check — returns model load status |
| `/predict` | POST | Classify a single text string |
| `/predict/batch` | POST | Classify a list of texts (up to 64) |

---

## Performance Targets

| Metric | Target | Notes |
|---|---|---|
| F1-score (fraud class) | ≥ 0.88 | Fraud is the minority class — F1 matters more than accuracy |
| AUC-ROC | ≥ 0.95 | Captures ranking quality across all thresholds |
| P99 latency | ≤ 50 ms | On CPU, single-sample inference |
| False negative rate | ≤ 5% | Missing fraud is more costly than a false alarm |

---

## Relevance to Fintech & Payments

This project directly maps to problems in real fraud and risk systems:

- **Transaction narrative classification** — labeling memo fields in ACH, wire, and card transactions
- **Dispute triage** — routing customer dispute text to the correct team
- **Merchant risk scoring** — flagging high-risk merchant descriptions at onboarding
- **AML typology matching** — detecting language patterns associated with known money-laundering schemes

The MLflow tracking setup mirrors the model lifecycle management workflows used in enterprise ML platforms (e.g., Databricks, SageMaker), and the FastAPI serving layer is compatible with containerized microservice deployment on Kubernetes.

---

## Tech Stack

| Component | Library |
|---|---|
| Model | HuggingFace `transformers` |
| Training | PyTorch + `accelerate` |
| Data | HuggingFace `datasets`, `pandas`, `numpy` |
| Experiment tracking | `mlflow` |
| Evaluation | `scikit-learn` |
| Serving | `fastapi` + `uvicorn` |

---

## License

MIT
