"""Collation helpers for Alpamayo reasoning samples."""

from typing import Any

from rlinf.data.datasets import collate_fn as reasoning_collate_fn
from rlinf.data.datasets.item import DatasetItem


def alpamayo_collate_fn(items: list[DatasetItem]) -> dict[str, Any]:
    """Preserve per-sample variable-size multimodal payloads."""
    return reasoning_collate_fn(items)
