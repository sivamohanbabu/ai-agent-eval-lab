"""Data model, using Langfuse field names so a later migration is an import, not a rewrite."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DataType = Literal["NUMERIC", "CATEGORICAL", "BOOLEAN"]
Source = Literal["EVAL", "ANNOTATION", "API"]


@dataclass
class DatasetItem:  # == Langfuse DatasetItem
    id: str
    input: dict
    expected_output: dict
    metadata: dict = field(default_factory=dict)


@dataclass
class Score:  # == Langfuse Score
    name: str
    value: float | str | bool | None
    data_type: DataType = "NUMERIC"
    comment: str | None = None
    source: Source = "EVAL"
    trace_id: str | None = None
    observation_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_dataset(path: str | Path, split: str | None = None) -> list[DatasetItem]:
    items = [DatasetItem(**row) for row in load_jsonl(path)]
    if split:
        items = [i for i in items if i.metadata.get("split") == split]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset item ids must be unique")
    return items


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
