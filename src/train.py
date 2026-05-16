"""
train.py — Fine-tune DistilBERT for binary financial fraud classification.

Hardware target: GTX 1650 (4 GB VRAM)
  - batch_size=16        → safe with max_length=128 fp16; better GPU utilisation than 8
  - grad_accum_steps=2   → effective batch of 32 without extra VRAM cost
  - Mixed-precision fp16 → halves activation memory via torch.cuda.amp

MLflow logs hyperparameters, per-epoch metrics, and the best model artifact.
The checkpoint with the highest validation F1 is saved to models/best_model/.

Usage:
    python src/train.py
    python src/train.py --epochs 5 --batch_size 8 --lr 2e-5
"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    get_linear_schedule_with_warmup,
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class FraudDataset(Dataset):
    """
    Tokenizes the full split upfront so __getitem__ is a fast tensor slice.

    Tokenized tensors are cached to disk (cache_dir) keyed by row count and
    max_length. On re-runs with the same data the cache is loaded instantly,
    skipping re-tokenization entirely.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        cache_dir: Path | None = None,
    ):
        cache_file = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"tokens_n{len(df)}_l{max_length}.pt"

        if cache_file is not None and cache_file.exists():
            print(f"  Loading tokenized cache: {cache_file.name}")
            data = torch.load(cache_file, weights_only=True)
            self.input_ids      = data["input_ids"]
            self.attention_mask = data["attention_mask"]
            self.labels         = data["labels"]
        else:
            print(f"  Tokenizing {len(df):,} rows ...")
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
            if cache_file is not None:
                torch.save(
                    {
                        "input_ids":      self.input_ids,
                        "attention_mask": self.attention_mask,
                        "labels":         self.labels,
                    },
                    cache_file,
                )
                print(f"  Cached to {cache_file.name}")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(
    model,
    loader: DataLoader,
    loss_fn,
    device: torch.device,
) -> tuple[float, dict]:
    """
    One full pass over the validation set.
    Returns (average_loss, {f1, auc_roc}).
    """
    model.eval()
    total_loss = 0.0
    all_labels: list[int]   = []
    all_preds:  list[int]   = []
    all_probs:  list[float] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  val", leave=False):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss    = loss_fn(outputs.logits, labels)
            total_loss += loss.item()

            # Softmax column 1 gives P(FRAUD) — used for AUC-ROC
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=-1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(loader)

    # auc_roc requires both classes to be present; guard against degenerate batches
    auc = (
        roc_auc_score(all_labels, all_probs)
        if len(set(all_labels)) > 1
        else 0.0
    )
    metrics = {
        "f1":      f1_score(all_labels, all_preds, zero_division=0),
        "auc_roc": auc,
    }
    return avg_loss, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    # ── Device setup ─────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
        print(f"VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Load CSVs created by preprocess.py ───────────────────────────────────
    data_dir = Path(args.data_dir)
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    if args.sample_frac < 1.0:
        train_df = pd.concat(
            [g.sample(frac=args.sample_frac, random_state=42) for _, g in train_df.groupby("label")]
        ).reset_index(drop=True)
        test_df = pd.concat(
            [g.sample(frac=args.sample_frac, random_state=42) for _, g in test_df.groupby("label")]
        ).reset_index(drop=True)
        print(f"Sampled {args.sample_frac*100:.0f}%: train={len(train_df):,}, test={len(test_df):,}")

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_name)
    cache_dir = data_dir / ".token_cache"

    print("\nPreparing datasets ...")
    train_dataset = FraudDataset(train_df, tokenizer, args.max_length, cache_dir=cache_dir)
    val_dataset   = FraudDataset(test_df,  tokenizer, args.max_length, cache_dir=cache_dir)

    # num_workers=0 avoids Windows multiprocessing issues with CUDA tensors.
    # pin_memory=True speeds up CPU→GPU transfers when CUDA is available.
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    # Validation has no gradients, so 2× batch fits in the same VRAM budget
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # ── Class-weighted loss (combat class imbalance) ─────────────────────────
    # Credit card fraud datasets are heavily skewed (often <1% positive rate).
    # Weight = n_legitimate / n_fraud so missing a fraud is penalised in proportion.
    n_legit = int((train_df["label"] == 0).sum())
    n_fraud = int((train_df["label"] == 1).sum())
    fraud_weight = n_legit / n_fraud
    print(f"\nClass distribution — legitimate: {n_legit:,}, fraud: {n_fraud:,}")
    print(f"Fraud class weight: {fraud_weight:.2f}")

    class_weights = torch.tensor([1.0, fraud_weight], dtype=torch.float).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    # ── Model ────────────────────────────────────────────────────────────────
    # num_labels=2 adds a randomly-initialised linear head on top of DistilBERT
    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
    ).to(device)

    # ── Optimizer ────────────────────────────────────────────────────────────
    # Exclude bias and LayerNorm from weight decay — standard practice for transformers
    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    # ── LR scheduler: linear warmup for 10% of steps, then linear decay ─────
    optimizer_steps_per_epoch = len(train_loader) // args.grad_accum_steps
    total_steps   = optimizer_steps_per_epoch * args.epochs
    warmup_steps  = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Mixed-precision scaler (fp16 halves activation VRAM on GTX 1650) ─────
    # enabled=False on CPU so the code path is identical without CUDA
    use_amp = device.type == "cuda"
    scaler  = GradScaler("cuda", enabled=use_amp)

    # ── Output directory ─────────────────────────────────────────────────────
    output_dir = Path(args.output_dir) / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── MLflow experiment ────────────────────────────────────────────────────
    mlflow.set_experiment("financial-fraud-classifier")
    with mlflow.start_run():
        # Log everything that could affect reproducibility
        mlflow.log_params({
            "model_name":           args.model_name,
            "epochs":               args.epochs,
            "batch_size":           args.batch_size,
            "grad_accum_steps":     args.grad_accum_steps,
            "effective_batch_size": args.batch_size * args.grad_accum_steps,
            "lr":                   args.lr,
            "max_length":           args.max_length,
            "fraud_class_weight":   round(fraud_weight, 3),
            "warmup_steps":         warmup_steps,
        })

        best_val_f1 = 0.0

        for epoch in range(args.epochs):
            # ── Training pass ────────────────────────────────────────────────
            model.train()
            epoch_loss   = 0.0
            optimizer.zero_grad()

            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1:02d}/{args.epochs}", unit="batch")
            for step, batch in enumerate(pbar):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)

                # autocast selects fp16 for safe ops, keeps fp32 where needed
                with autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    # Divide loss by accum steps so gradients are averaged, not summed
                    loss = loss_fn(outputs.logits, labels) / args.grad_accum_steps

                scaler.scale(loss).backward()
                epoch_loss += loss.item() * args.grad_accum_steps  # restore true scale

                # Run an optimizer step every grad_accum_steps mini-batches
                if (step + 1) % args.grad_accum_steps == 0:
                    # Unscale before clipping so the threshold is in original fp32 scale
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

                pbar.set_postfix(loss=f"{loss.item() * args.grad_accum_steps:.4f}")

            avg_train_loss = epoch_loss / len(train_loader)

            # ── Validation pass ──────────────────────────────────────────────
            val_loss, val_metrics = run_validation(model, val_loader, loss_fn, device)

            print(
                f"Epoch {epoch + 1:02d}/{args.epochs} | "
                f"train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_f1={val_metrics['f1']:.4f} | "
                f"val_auc={val_metrics['auc_roc']:.4f}"
            )

            mlflow.log_metrics(
                {
                    "train_loss": round(avg_train_loss, 4),
                    "val_loss":   round(val_loss, 4),
                    "val_f1":     round(val_metrics["f1"], 4),
                    "val_auc_roc":round(val_metrics["auc_roc"], 4),
                },
                step=epoch,
            )

            # Save a checkpoint only when validation F1 improves (avoids
            # overwriting a good checkpoint with a worse one from a later epoch)
            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                print(f"  -> New best model saved (val_f1={best_val_f1:.4f})")

        mlflow.log_metric("best_val_f1", round(best_val_f1, 4))
        print(f"\nDone. Best val F1: {best_val_f1:.4f} | Saved to: {output_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for financial fraud classification"
    )
    parser.add_argument("--data_dir",        default="data/processed")
    parser.add_argument("--model_name",      default="distilbert-base-uncased")
    parser.add_argument("--output_dir",      default="models")
    parser.add_argument("--epochs",          type=int,   default=5)
    parser.add_argument(
        "--batch_size", type=int, default=16,
        help="Per-GPU mini-batch size. 16 is safe for 4 GB VRAM with max_length=128 fp16.",
    )
    parser.add_argument(
        "--grad_accum_steps", type=int, default=2,
        help="Gradient accumulation steps. Effective batch = batch_size × this value.",
    )
    parser.add_argument("--lr",              type=float, default=2e-5)
    parser.add_argument("--max_length",      type=int,   default=32)
    parser.add_argument(
        "--sample_frac", type=float, default=1.0,
        help="Fraction of each split to use, 0.0–1.0 (default: 1.0 = full dataset).",
    )
    train(parser.parse_args())
