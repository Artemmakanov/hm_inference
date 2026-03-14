from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


def main() -> None:
    parser = argparse.ArgumentParser(description="Build naive user/item embeddings from interactions.")
    parser.add_argument("--transactions-parquet", default=Path("data/processed/transactions_train.parquet"), type=Path)
    parser.add_argument("--output-dir", default=Path("data/artifacts"), type=Path)
    parser.add_argument("--dim", default=64, type=int)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tx = pd.read_parquet(args.transactions_parquet, columns=["customer_id", "article_id"])
    tx["customer_id"] = tx["customer_id"].astype(str)
    tx["article_id"] = tx["article_id"].astype(str)

    user_codes, user_uniques = pd.factorize(tx["customer_id"], sort=True)
    item_codes, item_uniques = pd.factorize(tx["article_id"], sort=True)

    matrix = sparse.coo_matrix(
        (np.ones(len(tx), dtype=np.float32), (user_codes, item_codes)),
        shape=(len(user_uniques), len(item_uniques)),
    ).tocsr()

    dim = min(args.dim, max(2, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=dim, random_state=42)
    user_vectors = svd.fit_transform(matrix).astype(np.float32)
    item_vectors = svd.components_.T.astype(np.float32)

    user_df = pd.DataFrame(user_vectors, columns=[f"f_{i}" for i in range(dim)])
    user_df.insert(0, "customer_id", user_uniques.astype(str))

    item_df = pd.DataFrame(item_vectors, columns=[f"f_{i}" for i in range(dim)])
    item_df.insert(0, "article_id", item_uniques.astype(str))

    user_path = args.output_dir / "naive_user_embeddings.parquet"
    item_path = args.output_dir / "naive_item_embeddings.parquet"
    customers_path = args.output_dir / "locust_customers.txt"
    user_df.to_parquet(user_path, index=False)
    item_df.to_parquet(item_path, index=False)
    customers_path.write_text("\n".join(user_uniques.astype(str).tolist()), encoding="utf-8")

    print(f"Saved user embeddings to: {user_path}")
    print(f"Saved item embeddings to: {item_path}")
    print(f"Saved locust customers to: {customers_path}")


if __name__ == "__main__":
    main()

