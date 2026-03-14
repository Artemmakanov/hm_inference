from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _read_csv(base_dir: Path, filename: str) -> pd.DataFrame:
    path = base_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing input CSV: {path}")
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert H&M CSV files to parquet.")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory with Kaggle CSV files.")
    parser.add_argument("--output-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--sample-frac", default=1.0, type=float, help="Use <1.0 for a smaller debug subset.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    transactions = _read_csv(args.input_dir, "transactions_train.csv")
    articles = _read_csv(args.input_dir, "articles.csv")
    customers = _read_csv(args.input_dir, "customers.csv")

    if args.sample_frac < 1.0:
        transactions = transactions.sample(frac=args.sample_frac, random_state=42)

    transactions["customer_id"] = transactions["customer_id"].astype(str)
    transactions["article_id"] = transactions["article_id"].astype(str)
    articles["article_id"] = articles["article_id"].astype(str)
    customers["customer_id"] = customers["customer_id"].astype(str)

    transactions.to_parquet(args.output_dir / "transactions_train.parquet", index=False)
    articles.to_parquet(args.output_dir / "articles.parquet", index=False)
    customers.to_parquet(args.output_dir / "customers.parquet", index=False)

    print(f"Saved parquet files to: {args.output_dir}")


if __name__ == "__main__":
    main()

