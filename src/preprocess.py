"""
preprocess.py — Load credit card fraud Excel files and build DistilBERT-ready CSVs.

Reads fraudTrain.xls and fraudTest.xls from data/raw/, combines four transaction
fields into a natural-language sentence, and writes binary-labelled CSVs to
data/processed/.

Text format (one row → one string):
  "Transaction at {category} merchant {merchant} for ${amount} in {city}"
  e.g. "Transaction at grocery pos merchant Walmart for $49.50 in Dublin"

Label source: the is_fraud column (0 = legitimate, 1 = fraud).

Usage:
    python src/preprocess.py
    python src/preprocess.py --sample_frac 0.1   # 10% sample for quick dev runs
"""

import argparse
import pandas as pd
from pathlib import Path


# Columns that must be present in the Excel file
REQUIRED_COLUMNS = {"merchant", "category", "amt", "city", "is_fraud"}


def build_text(row: pd.Series) -> str:
    """
    Combine four transaction fields into a sentence DistilBERT can reason over.

    Why strip "fraud_" from merchant names?
    The Kaggle synthetic dataset prefixes merchant names with "fraud_" when the
    transaction is fraudulent. Keeping that prefix would let the model trivially
    memorise the label from the text itself — a data leakage bug that inflates
    metrics while teaching the model nothing useful.
    """
    merchant = str(row["merchant"]).removeprefix("fraud_").strip()

    # "grocery_pos" → "grocery pos" so DistilBERT sees real words, not underscored tokens
    category = str(row["category"]).replace("_", " ")

    amount = f"{float(row['amt']):.2f}"
    city   = str(row["city"])

    return f"Transaction at {category} merchant {merchant} for ${amount} in {city}"


def load_and_process(path: Path, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Read one XLS file, validate its schema, build the text column, and return
    a two-column DataFrame: text (str), label (int 0/1).
    """
    print(f"  Reading {path.name} ...")
    # Use read_csv for .csv files, read_excel for .xls/.xlsx
    if path.suffix.lower() in {".xls", ".xlsx"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    # Fail fast if the schema doesn't match — better than a cryptic KeyError later
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {missing}\n"
            f"Columns found: {list(df.columns)}"
        )

    if sample_frac < 1.0:
        # Stratified sample preserves the fraud/legitimate ratio in the sample
        df = (
            df.groupby("is_fraud", group_keys=False)
            .apply(lambda g: g.sample(frac=sample_frac, random_state=42), include_groups=False)
            .reset_index(drop=True)
        )
        print(f"  Sampled {len(df):,} rows ({sample_frac * 100:.0f}% stratified)")

    # Build the text string for every row — this is what DistilBERT will read
    print(f"  Building text strings for {len(df):,} rows ...")
    texts  = df.apply(build_text, axis=1)
    labels = df["is_fraud"].astype(int)

    return pd.DataFrame({"text": texts, "label": labels})


def print_stats(name: str, df: pd.DataFrame) -> None:
    counts    = df["label"].value_counts().sort_index()
    n_legit   = counts.get(0, 0)
    n_fraud   = counts.get(1, 0)
    pct_fraud = 100.0 * n_fraud / len(df) if len(df) > 0 else 0.0
    print(
        f"  {name}: {len(df):,} total | "
        f"legitimate={n_legit:,} | "
        f"fraud={n_fraud:,} ({pct_fraud:.2f}%)"
    )


def main(args: argparse.Namespace) -> None:
    raw_dir    = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_xls = raw_dir / args.train_file
    test_xls  = raw_dir / args.test_file

    # Check both files exist before doing any work
    for p in [train_xls, test_xls]:
        if not p.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {p}\n"
                f"Place fraudTrain.xls and fraudTest.xls in {raw_dir}/"
            )

    print("Loading and processing datasets...")
    train_df = load_and_process(train_xls, args.sample_frac)
    test_df  = load_and_process(test_xls,  args.sample_frac)

    # Print class distribution so the imbalance is visible before training
    print("\nClass distribution:")
    print_stats("Train", train_df)
    print_stats("Test ", test_df)

    # Show a few examples so you can sanity-check the text format
    print("\nExample text strings (first 3 rows of train):")
    for text, label in zip(train_df["text"].head(3), train_df["label"].head(3)):
        tag = "FRAUD" if label == 1 else "LEGIT"
        print(f"  [{tag}] {text}")

    out_train = output_dir / "train.csv"
    out_test  = output_dir / "test.csv"
    train_df.to_csv(out_train, index=False)
    test_df.to_csv(out_test,   index=False)

    print(f"\nSaved:\n  {out_train}\n  {out_test}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess credit card fraud XLS files for DistilBERT classification"
    )
    parser.add_argument(
        "--raw_dir", default="data/raw",
        help="Folder containing the XLS files (default: data/raw)",
    )
    parser.add_argument(
        "--output_dir", default="data/processed",
        help="Where to save train.csv and test.csv (default: data/processed)",
    )
    parser.add_argument(
        "--train_file", default="fraudTrain.csv",
        help="Training set filename inside --raw_dir (default: fraudTrain.csv)",
    )
    parser.add_argument(
        "--test_file", default="fraudTest.csv",
        help="Test set filename inside --raw_dir (default: fraudTest.csv)",
    )
    parser.add_argument(
        "--sample_frac", type=float, default=1.0,
        help=(
            "Fraction of each split to use, 0.0–1.0 (default: 1.0 = full dataset). "
            "Use 0.05 or 0.1 for quick dev/smoke-test runs."
        ),
    )
    main(parser.parse_args())
