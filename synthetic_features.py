"""Shared definitions for synthetic dataset-side features."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


ABS_TIME_HOUR_USER_INT_FID = 1000001
ABS_TIME_WEEKDAY_USER_INT_FID = 1000002

ABS_TIME_USER_INT_FEATURES: Tuple[Tuple[int, int], ...] = (
    (ABS_TIME_HOUR_USER_INT_FID, 24),
    (ABS_TIME_WEEKDAY_USER_INT_FID, 7),
)
ABS_TIME_USER_INT_FIELD_KEYS = frozenset(
    f"user_int_feats_{fid}" for fid, _ in ABS_TIME_USER_INT_FEATURES)
ABS_TIME_USER_INT_FIELD_VOCAB_SIZES = {
    f"user_int_feats_{fid}": int(vocab_size)
    for fid, vocab_size in ABS_TIME_USER_INT_FEATURES
}
ABS_TIME_SPARSE_MODE = "protected_no_freq"


def is_abs_time_user_int_field(field_key: Any) -> bool:
    """Return True for synthetic hour/weekday user_int fields."""
    return str(field_key) in ABS_TIME_USER_INT_FIELD_KEYS


def abs_time_user_int_vocab_size(field_key: Any) -> Optional[int]:
    """Return the canonical raw vocab size for an abs-time field."""
    return ABS_TIME_USER_INT_FIELD_VOCAB_SIZES.get(str(field_key))


def abs_time_user_int_num_embeddings(field_key: Any) -> Optional[int]:
    """Return the canonical embedding row count for an abs-time field."""
    vocab_size = abs_time_user_int_vocab_size(field_key)
    if vocab_size is None:
        return None
    return int(vocab_size) + 1


def normalize_abs_time_timezone(value: Any) -> str:
    """Normalize the absolute-time feature timezone."""
    timezone = str(value or "utc").strip().lower()
    aliases = {
        "utc": "utc",
        "z": "utc",
        "utc+8": "utc+8",
        "utc+08": "utc+8",
        "utc+08:00": "utc+8",
        "asia/shanghai": "utc+8",
        "beijing": "utc+8",
        "cst": "utc+8",
    }
    normalized = aliases.get(timezone)
    if normalized is None:
        raise ValueError(
            f"Unsupported abs_time_timezone={value!r}; expected 'utc' or 'utc+8'")
    return normalized


def build_abs_time_user_int_matrix(
    timestamps: np.ndarray,
    timezone: Any = "utc",
) -> np.ndarray:
    """Return synthetic hour / weekday ids from Unix-second timestamps.

    Output columns are:
      0. hour id in ``1..24``
      1. weekday id in ``1..7`` with Monday=1
    """
    timezone = normalize_abs_time_timezone(timezone)
    ts = np.asarray(timestamps, dtype=np.int64)
    if timezone == "utc+8":
        ts = ts + 8 * 3600
    hours = (np.floor_divide(ts, 3600) % 24) + 1
    days = np.floor_divide(ts, 86400)
    weekdays = ((days + 3) % 7) + 1
    return np.stack([hours, weekdays], axis=1).astype(np.int64, copy=False)
