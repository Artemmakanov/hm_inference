from __future__ import annotations

import os
import random
from pathlib import Path

from locust import HttpUser, between, task


TOP_K = int(os.getenv("LOCUST_TOP_K", "10"))
CUSTOMERS_FILE = Path(os.getenv("LOCUST_CUSTOMERS_FILE", "/mnt/data/artifacts/locust_customers.txt"))
FALLBACK_CUSTOMER_ID = os.getenv("LOCUST_CUSTOMER_ID", "0")


def _load_customers(path: Path) -> list[str]:
    if not path.exists():
        print(f"[locust] customers file not found: {path}. Fallback to LOCUST_CUSTOMER_ID.")
        return [FALLBACK_CUSTOMER_ID]

    customers = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not customers:
        print(f"[locust] customers file is empty: {path}. Fallback to LOCUST_CUSTOMER_ID.")
        return [FALLBACK_CUSTOMER_ID]
    return customers


CUSTOMER_POOL = _load_customers(CUSTOMERS_FILE)


class RecsUser(HttpUser):
    host = os.getenv("LOCUST_HOST", "http://api:8000")
    wait_time = between(0.0, 0.2)

    @task
    def get_recommendations(self) -> None:
        payload = {
            "customer_id": random.choice(CUSTOMER_POOL),
            "top_k": TOP_K,
            "exclude_purchased": random.random() < 0.8,
        }
        self.client.post("/recommendations", json=payload, name="POST /recommendations")

