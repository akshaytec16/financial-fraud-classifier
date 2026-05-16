
"""
evaluate.py — Evaluate the trained model on the held-out test set.

Prints:
  - Accuracy, macro F1, weighted F1, AUC-ROC
  - Full sklearn classification report (precision / recall / F1 per class)
  - Confusion matrix (console + PNG saved to models/)

Designed to run after train.py has saved a checkpoint to models/best_model/.

Usage:
    python src/evaluate.py
    python src/evaluate.py --model_dir models/best_model --data_dir data/processed
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe on headless Windows servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast


# ─────────────────────────────────────────────────────────────────────────────
# Dataset (self-contained copy so evaluate.py has no import dependency on train.py)
# ─────────────────────────────────────────────────────────────────────────────

class FraudDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        encodings = tokenizer(
            df["text"].tolist(),
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.input_ids      = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels         = torch.tensor(df["label"].tolist(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def collect_predictions(
    model,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the model over the full test set.
    Returns (true_labels, predicted_labels, fraud_probabilities).
    """
    all_labels: list[int]   = []
    all_preds:  list[int]   = []
    all_probs:  list[float] = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference", unit="batch"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Column 1 of softmax = P(FRAUD); used for AUC-ROC and ROC curve
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=-1)

            all_labels.extend(batch["labels"].numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_confusion_matrix(labels: np.ndarray, preds: np.ndarray, save_path: Path) -> None:
    cm   = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["LEGITIMATE", "FRAUD"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — Financial Fraud Classifier", pad=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved: {save_path}")


def save_roc_curve(labels: np.ndarray, probs: np.ndarray, auc: float, save_path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC-ROC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Financial Fraud Classifier")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ROC curve saved:        {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(args: argparse.Namespace) -> None:
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    plots_dir = model_dir.parent  # save plots alongside the best_model/ folder

    # ── Load model ────────────────────────────────────────────────────────────
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory '{model_dir}' not found. Run train.py first."
        )
    print(f"Loading model from {model_dir} ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model     = DistilBertForSequenceClassification.from_pretrained(model_dir).to(device)

    # ── Load test data ────────────────────────────────────────────────────────
    test_df = pd.read_csv(Path(args.data_dir) / "test.csv")
    dataset = FraudDataset(test_df, tokenizer, args.max_length)
    # Larger batch is fine here — no gradients stored during eval
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ── Inference ─────────────────────────────────────────────────────────────
    print("Running inference on test set ...")
    labels, preds, probs = collect_predictions(model, loader, device)

    # ── Metrics ───────────────────────────────────────────────────────────────
    accuracy    = accuracy_score(labels, preds)
    f1_macro    = f1_score(labels, preds, average="macro",    zero_division=0)
    f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
    f1_fraud    = f1_score(labels, preds, pos_label=1,        zero_division=0)
    auc_roc     = roc_auc_score(labels, probs)

    # False negative rate: fraction of actual fraud cases we missed
    # FNR is the key metric in fraud — missing a fraud is worse than a false alarm
    fraud_mask = labels == 1
    fnr = 1.0 - (preds[fraud_mask] == 1).mean() if fraud_mask.sum() > 0 else float("nan")

    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Accuracy         : {accuracy:.4f}")
    print(f"  F1 (macro)       : {f1_macro:.4f}")
    print(f"  F1 (weighted)    : {f1_weighted:.4f}")
    print(f"  F1 (fraud class) : {f1_fraud:.4f}  <- primary metric")
    print(f"  AUC-ROC          : {auc_roc:.4f}")
    print(f"  False Negative % : {fnr * 100:.1f}%   <- fraud we missed")
    print("=" * 55)

    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=["LEGITIMATE", "FRAUD"]))

    # ── Plots ─────────────────────────────────────────────────────────────────
    save_confusion_matrix(labels, preds, plots_dir / "confusion_matrix.png")
    save_roc_curve(labels, probs, auc_roc, plots_dir / "roc_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the trained fraud classifier on the test set"
    )
    parser.add_argument("--model_dir",  default="models/best_model")
    parser.add_argument("--data_dir",   default="data/processed")
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size for inference (no gradients, so 32 fits easily in 4 GB VRAM).",
    )
    parser.add_argument("--max_length", type=int, default=32)
    evaluate(parser.parse_args())
