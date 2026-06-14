from __future__ import annotations

import json
from pathlib import Path


def load_token_contexts(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["tokens"]


def flatten_contexts(records: list[dict], split: str) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        for text in record[split]:
            rows.append({"token": record["token"], "text": text})
    return rows
