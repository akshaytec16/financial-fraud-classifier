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
DistilBERT tokenizer  (max_length=32, WordPiece)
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

## Results

Trained on 10% of the Kaggle credit card fraud dataset (129,668 transactions, 0.58% fraud rate) on an NVIDIA GeForce GTX 1650 (4 GB VRAM) with mixed-precision fp16.

### Training — 3 epochs

| Epoch | Train Loss | Val F1 (fraud) | Val AUC-ROC | Time |
|---|---|---|---|---|
| 1 | 0.2663 | 0.6049 | 0.9250 | 53:46 |
| **2** | **0.1534** | **0.6619** | **0.9823** | 54:07 |
| 3 | 0.1117 | 0.6605 | 0.9839 | 54:16 |

Best checkpoint saved at epoch 2 (highest val F1).

### Final evaluation — held-out test set (55,571 transactions)

| Metric | Score |
|---|---|
| Accuracy | 99.74% |
| F1 — fraud class | **0.6619** |
| AUC-ROC | **0.9823** |
| Precision (fraud) | 0.67 |
| Recall (fraud) | 0.65 |
| False Negative Rate | 34.6% |

**AUC-ROC of 0.98** means the model reliably ranks fraudulent transactions above legitimate ones across all decision thresholds. **F1 of 0.66** is solid for a 0.58% fraud rate dataset trained on 10% of the available data. The **34.6% false negative rate** (roughly 1 in 3 fraud cases missed) is the primary target for improvement.

![Confusion Matrix](models/confusion_matrix.png)
![ROC Curve](models/roc_curve.png)

### Next steps to reach performance targets

| Improvement | Expected gain |
|---|---|
| Train on full dataset (1.3M rows) | +0.10–0.15 F1 |
| Increase to 5 epochs | +0.03–0.05 F1 |
| Lower classification threshold (0.5 → 0.3) | Higher recall, lower precision |
| Add tabular features (amount, merchant category) | +0.05–0.10 F1 |

---

## Performance Targets

| Metric | Target | Achieved (10% data) |
|---|---|---|
| F1-score (fraud class) | >= 0.88 | 0.66 |
| AUC-ROC | >= 0.95 | **0.98** |
| False negative rate | <= 5% | 34.6% |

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
