"""Shared sequence-position sampling helpers.

The raw TAAC sequences are ordered newest-to-oldest.  Dataset materialization
and sparse-frequency sidecar construction both call these helpers so they keep
the same subset of long-history tokens.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


SeqScatter = Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]


def normalize_seq_sampling_strategy(value: str) -> str:
    strategy = str(value or "recent").strip().lower()
    aliases = {
        "head": "recent",
        "trunc": "recent",
        "truncate": "recent",
        "short_long": "short_long_log",
        "short_long_uniform": "short_long_uniform",
        "short_long_log": "short_long_log",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in {"recent", "short_long_uniform", "short_long_log"}:
        raise ValueError(
            f"Unknown seq_sampling_strategy={value!r}; expected recent, "
            "short_long_uniform, or short_long_log")
    return strategy


def _unique_sorted(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.int64, copy=False)
    return np.unique(values.astype(np.int64, copy=False))


def _fill_budget(
    chosen: np.ndarray,
    start: int,
    end_exclusive: int,
    budget: int,
) -> np.ndarray:
    """Fill duplicate/rounding gaps with uniform positions from the tail."""
    chosen = _unique_sorted(chosen)
    if chosen.size >= budget:
        return chosen[:budget]
    candidates = np.linspace(
        start,
        end_exclusive - 1,
        num=min(max(budget * 2, budget), max(end_exclusive - start, 1)),
        dtype=np.float64,
    )
    candidates = np.rint(candidates).astype(np.int64, copy=False)
    merged = _unique_sorted(np.concatenate([chosen, candidates]))
    return merged[:budget]


def _tail_positions(
    tail_start: int,
    raw_len: int,
    budget: int,
    strategy: str,
) -> np.ndarray:
    tail_len = int(raw_len) - int(tail_start)
    if budget <= 0 or tail_len <= 0:
        return np.empty(0, dtype=np.int64)
    if tail_len <= budget:
        return np.arange(tail_start, raw_len, dtype=np.int64)

    if strategy == "short_long_uniform":
        pos = np.linspace(
            tail_start,
            raw_len - 1,
            num=budget,
            dtype=np.float64,
        )
        return _fill_budget(
            np.rint(pos).astype(np.int64, copy=False),
            tail_start,
            raw_len,
            budget,
        )

    # Log spacing keeps dense coverage near the recent window while still
    # touching very old history.
    rel = np.geomspace(1.0, float(tail_len), num=budget)
    pos = tail_start + np.rint(rel - 1.0).astype(np.int64, copy=False)
    return _fill_budget(pos, tail_start, raw_len, budget)


def _sample_positions_for_length(
    raw_len: int,
    max_len: int,
    strategy: str,
    recent_len: int,
) -> np.ndarray:
    raw_len = max(0, int(raw_len))
    max_len = max(0, int(max_len))
    if raw_len <= 0 or max_len <= 0:
        return np.empty(0, dtype=np.int64)
    if strategy == "recent" or raw_len <= max_len:
        return np.arange(min(raw_len, max_len), dtype=np.int64)

    keep_recent = min(max(0, int(recent_len)), max_len, raw_len)
    if keep_recent <= 0:
        keep_recent = min(max_len, raw_len)
    recent = np.arange(keep_recent, dtype=np.int64)
    tail_budget = max_len - keep_recent
    tail = _tail_positions(keep_recent, raw_len, tail_budget, strategy)
    return _unique_sorted(np.concatenate([recent, tail]))[:max_len]


def build_sequence_scatter_indices(
    offsets: np.ndarray,
    max_len: int,
    batch_size: int,
    strategy: str = "recent",
    recent_len: int = 128,
) -> Tuple[np.ndarray, SeqScatter]:
    """Build scatter indices for sequence padding under a sampling strategy.

    Returns ``(use_lengths, scatter)``.  ``scatter`` is ``None`` when all rows
    are empty; otherwise it contains ``(row_idx, col_idx, src_idx)`` suitable
    for ``out[row_idx, col_idx] = values[src_idx]``.
    """
    strategy = normalize_seq_sampling_strategy(strategy)
    B = int(batch_size)
    raw_lengths = offsets[1:B + 1].astype(np.int64) - offsets[:B].astype(np.int64)
    raw_lengths = np.maximum(raw_lengths, 0)

    if strategy == "recent":
        use_lengths = np.minimum(raw_lengths, int(max_len)).astype(np.int64, copy=False)
        total = int(use_lengths.sum())
        if total <= 0:
            return use_lengths, None
        row_idx = np.repeat(np.arange(B, dtype=np.int64), use_lengths)
        row_offsets = np.cumsum(use_lengths, dtype=np.int64) - use_lengths
        col_idx = np.arange(total, dtype=np.int64) - np.repeat(row_offsets, use_lengths)
        src_idx = np.repeat(offsets[:B].astype(np.int64), use_lengths) + col_idx
        return use_lengths, (row_idx, col_idx, src_idx)

    row_chunks: List[np.ndarray] = []
    col_chunks: List[np.ndarray] = []
    src_chunks: List[np.ndarray] = []
    use_lengths = np.zeros(B, dtype=np.int64)
    for row in range(B):
        pos = _sample_positions_for_length(
            int(raw_lengths[row]),
            int(max_len),
            strategy,
            int(recent_len),
        )
        n = int(pos.size)
        use_lengths[row] = n
        if n <= 0:
            continue
        row_chunks.append(np.full(n, row, dtype=np.int64))
        col_chunks.append(np.arange(n, dtype=np.int64))
        src_chunks.append(int(offsets[row]) + pos.astype(np.int64, copy=False))

    if not row_chunks:
        return use_lengths, None
    return use_lengths, (
        np.concatenate(row_chunks),
        np.concatenate(col_chunks),
        np.concatenate(src_chunks),
    )


def selected_list_values(
    offsets: np.ndarray,
    values: np.ndarray,
    max_len: Optional[int],
    strategy: str = "recent",
    recent_len: int = 128,
) -> np.ndarray:
    """Return list values kept by the same sampling plan used by dataset.py."""
    if values.size == 0:
        return values
    if max_len is None:
        return values
    use_lengths, scatter = build_sequence_scatter_indices(
        offsets,
        max_len=int(max_len),
        batch_size=len(offsets) - 1,
        strategy=strategy,
        recent_len=recent_len,
    )
    if scatter is None or int(use_lengths.sum()) <= 0:
        return values[:0]
    _row_idx, _col_idx, src_idx = scatter
    return values[src_idx]
