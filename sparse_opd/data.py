"""Portable JSONL inputs and length-aware training schedules."""
from __future__ import annotations

import json
import random
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_schedule(rows, *, seed=42, batch_size=16):
    """Keep every visit; randomize equal-length order and optimizer-batch order."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    rows.sort(key=lambda row: int(row.get("length", len(row.get("prompt_ids", [])))))
    batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    random.Random(seed).shuffle(batches)
    return [dict(row, visit_id=index) for index, row in enumerate(sum(batches, []))]


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def train_rows(path, *, start_step, end_step, batch_size):
    rows = read_jsonl(path)
    expected = (end_step - start_step) * batch_size
    if len(rows) == expected:
        return rows
    if len(rows) >= end_step * batch_size:
        return rows[start_step * batch_size:end_step * batch_size]
    raise ValueError(f"Training needs {expected} visits in this step range; got {len(rows)}")
