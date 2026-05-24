"""Shared train/validation split helpers.

The dataset reader and sparse-frequency sidecar builder must use the same
split.  Otherwise validation may be temporal while sparse stats still see a
different slice of the data.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq


RowGroup = Tuple[str, int, int]
RowFilter = Dict[str, Any]


def normalize_split_strategy(value: str) -> str:
    strategy = str(value or "row_group_tail").strip().lower()
    aliases = {
        "row_group": "row_group_tail",
        "tail": "row_group_tail",
        "time": "time_tail",
        "temporal": "time_tail",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in {"row_group_tail", "time_tail"}:
        raise ValueError(
            f"Unknown split_strategy={value!r}; expected row_group_tail or time_tail")
    return strategy


def list_parquet_row_groups(data_path: str) -> List[RowGroup]:
    """Return all Parquet Row Groups in deterministic file order."""
    if os.path.isdir(data_path):
        files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
    else:
        files = [data_path] if data_path.endswith(".parquet") else []
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {data_path}")

    row_groups: List[RowGroup] = []
    for file_path in files:
        pf = pq.ParquetFile(file_path)
        for rg_idx in range(pf.metadata.num_row_groups):
            row_groups.append(
                (file_path, rg_idx, pf.metadata.row_group(rg_idx).num_rows))
    return row_groups


def _split_count(total: int, ratio: float, what: str) -> int:
    if not 0.0 < float(ratio) < 1.0:
        raise ValueError(f"{what} must be in (0, 1); got {ratio}")
    return max(1, int(total * float(ratio)))


def _summary(
    *,
    strategy: str,
    time_col: str,
    total_row_groups: int,
    train_full: Sequence[RowGroup],
    train_selected: Sequence[RowGroup],
    valid: Sequence[RowGroup],
    purged: Sequence[RowGroup] = (),
    train_time_min: Optional[int] = None,
    train_time_max: Optional[int] = None,
    valid_time_min: Optional[int] = None,
    valid_time_max: Optional[int] = None,
    scanned_time_row_groups: int = 0,
    split_cutoff_ts: Optional[int] = None,
    row_level_time_split: bool = False,
    target_valid_rows: int = 0,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "split_strategy": strategy,
        "split_time_col": time_col,
        "total_row_groups": int(total_row_groups),
        "selected_train_row_groups": int(len(train_selected)),
        "full_train_row_groups": int(len(train_full)),
        "valid_row_groups": int(len(valid)),
        "purged_row_groups": int(len(purged)),
        "selected_train_rows": int(sum(r[2] for r in train_selected)),
        "full_train_rows": int(sum(r[2] for r in train_full)),
        "valid_rows": int(sum(r[2] for r in valid)),
        "purged_rows": int(sum(r[2] for r in purged)),
    }
    if strategy == "time_tail":
        out.update({
            "row_level_time_split": bool(row_level_time_split),
            "split_cutoff_ts": split_cutoff_ts,
            "target_valid_rows": int(target_valid_rows),
            "train_time_min": train_time_min,
            "train_time_max": train_time_max,
            "valid_time_min": valid_time_min,
            "valid_time_max": valid_time_max,
            "temporal_gap_sec": (
                None if train_time_max is None or valid_time_min is None
                else int(valid_time_min) - int(train_time_max)
            ),
            "scanned_time_row_groups": int(scanned_time_row_groups),
        })
    return out


def _read_timestamp_values(
    pf: pq.ParquetFile,
    rg_idx: int,
    time_col: str,
    file_path: str,
) -> np.ndarray:
    if pf.schema_arrow.get_field_index(time_col) < 0:
        raise ValueError(f"split_time_col={time_col!r} not found in parquet schema")
    table = pf.read_row_group(rg_idx, columns=[time_col])
    arr = table.column(time_col).combine_chunks()
    if arr.null_count:
        raise ValueError(
            f"split_time_col={time_col!r} contains nulls in "
            f"{file_path} row_group={rg_idx}; "
            "sample-level time split requires non-null timestamps.")
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.int64)


def _load_all_timestamp_values(
    row_groups: Sequence[RowGroup],
    time_col: str,
) -> np.ndarray:
    total_rows = int(sum(rows for _file_path, _rg_idx, rows in row_groups))
    if total_rows <= 0:
        raise ValueError("No rows found for time_tail split")
    all_values = np.empty(total_rows, dtype=np.int64)
    offset = 0
    pf_cache: Dict[str, pq.ParquetFile] = {}
    for file_path, rg_idx, rows in row_groups:
        if file_path not in pf_cache:
            pf_cache[file_path] = pq.ParquetFile(file_path)
        values = _read_timestamp_values(
            pf_cache[file_path], rg_idx, time_col, file_path)
        if values.size != int(rows):
            raise ValueError(
                f"timestamp row count mismatch for {file_path} row_group={rg_idx}: "
                f"timestamps={values.size}, row_group_rows={rows}")
        all_values[offset:offset + values.size] = values
        offset += values.size
    return all_values


def _update_range(
    current_min: Optional[int],
    current_max: Optional[int],
    values: np.ndarray,
) -> Tuple[Optional[int], Optional[int]]:
    if values.size == 0:
        return current_min, current_max
    v_min = int(values.min())
    v_max = int(values.max())
    if current_min is None or v_min < current_min:
        current_min = v_min
    if current_max is None or v_max > current_max:
        current_max = v_max
    return current_min, current_max


def _apply_train_ratio(row_groups: Sequence[RowGroup], train_ratio: float) -> List[RowGroup]:
    if float(train_ratio) >= 1.0:
        return list(row_groups)
    if not 0.0 < float(train_ratio) < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1]; got {train_ratio}")
    n_train = max(1, int(len(row_groups) * float(train_ratio)))
    return list(row_groups[:n_train])


def make_split_row_filter(split_summary: Mapping[str, Any], subset: str) -> Optional[RowFilter]:
    """Return a batch-level row filter for sample-level time splits."""
    if normalize_split_strategy(str(split_summary.get("split_strategy"))) != "time_tail":
        return None
    if not bool(split_summary.get("row_level_time_split", False)):
        return None
    subset_norm = str(subset or "").strip().lower()
    if subset_norm not in {"train", "valid"}:
        raise ValueError(f"Unknown split subset={subset!r}; expected train or valid")
    cutoff = split_summary.get("split_cutoff_ts")
    if cutoff is None:
        raise ValueError("time_tail split summary is missing split_cutoff_ts")
    return {
        "kind": "time_tail",
        "time_col": str(split_summary.get("split_time_col", "timestamp") or "timestamp"),
        "cutoff_ts": int(cutoff),
        "subset": subset_norm,
    }


def row_filter_mask_from_batch(batch: Any, row_filter: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """Build a boolean mask for a PyArrow RecordBatch according to ``row_filter``."""
    if not row_filter:
        return None
    if str(row_filter.get("kind", "")) != "time_tail":
        raise ValueError(f"Unknown row_filter kind={row_filter.get('kind')!r}")
    time_col = str(row_filter.get("time_col", "timestamp") or "timestamp")
    col_idx = batch.schema.get_field_index(time_col)
    if col_idx < 0:
        raise ValueError(f"split_time_col={time_col!r} not found in RecordBatch")
    col = batch.column(col_idx)
    if col.null_count:
        valid = ~col.is_null().to_numpy(zero_copy_only=False).astype(bool)
    else:
        valid = np.ones(batch.num_rows, dtype=bool)
    values = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    cutoff = int(row_filter["cutoff_ts"])
    subset = str(row_filter.get("subset", "train"))
    if subset == "train":
        mask = values < cutoff
    elif subset == "valid":
        mask = values >= cutoff
    else:
        raise ValueError(f"Unknown row_filter subset={subset!r}")
    return mask & valid


def split_row_groups(
    data_path: str,
    valid_ratio: float,
    train_ratio: float,
    split_strategy: str = "row_group_tail",
    split_time_col: str = "timestamp",
) -> Tuple[List[RowGroup], List[RowGroup], Dict[str, Any]]:
    """Return ``(train_row_groups, valid_row_groups, split_summary)``."""
    strategy = normalize_split_strategy(split_strategy)
    row_groups = list_parquet_row_groups(data_path)
    total_rgs = len(row_groups)

    if strategy == "row_group_tail":
        if total_rgs <= 1:
            raise ValueError(
                f"Not enough Row Groups for a non-overlapping train/valid split: "
                f"total_rgs={total_rgs}")
        n_valid = _split_count(total_rgs, valid_ratio, "valid_ratio")
        train_end = total_rgs - n_valid
        if train_end <= 0:
            raise ValueError(
                f"Not enough Row Groups for a non-overlapping train/valid split: "
                f"total_rgs={total_rgs}, n_valid={n_valid}. "
                f"Reduce valid_ratio or provide more data.")
        full_train = row_groups[:train_end]
        selected_train = _apply_train_ratio(full_train, train_ratio)
        valid = row_groups[train_end:]
        return selected_train, valid, _summary(
            strategy=strategy,
            time_col=split_time_col,
            total_row_groups=total_rgs,
            train_full=full_train,
            train_selected=selected_train,
            valid=valid,
        )

    if not 0.0 < float(valid_ratio) < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1); got {valid_ratio}")

    all_timestamps = _load_all_timestamp_values(row_groups, split_time_col)
    total_rows = int(all_timestamps.size)
    target_valid_rows = max(1, int(total_rows * float(valid_ratio)))
    cutoff_idx = max(0, total_rows - target_valid_rows)
    cutoff_ts = int(np.partition(all_timestamps, cutoff_idx)[cutoff_idx])
    del all_timestamps

    train_full: List[RowGroup] = []
    valid: List[RowGroup] = []
    train_ranges_by_key: Dict[Tuple[str, int], Tuple[int, int]] = {}
    valid_time_min: Optional[int] = None
    valid_time_max: Optional[int] = None
    pf_cache: Dict[str, pq.ParquetFile] = {}
    for file_path, rg_idx, _rows in row_groups:
        if file_path not in pf_cache:
            pf_cache[file_path] = pq.ParquetFile(file_path)
        values = _read_timestamp_values(
            pf_cache[file_path], rg_idx, split_time_col, file_path)
        train_mask = values < cutoff_ts
        valid_mask = values >= cutoff_ts
        train_count = int(train_mask.sum())
        valid_count = int(valid_mask.sum())
        if train_count > 0:
            train_full.append((file_path, rg_idx, train_count))
            train_values = values[train_mask]
            train_ranges_by_key[(file_path, rg_idx)] = (
                int(train_values.min()),
                int(train_values.max()),
            )
        if valid_count > 0:
            valid.append((file_path, rg_idx, valid_count))
            valid_time_min, valid_time_max = _update_range(
                valid_time_min,
                valid_time_max,
                values[valid_mask],
            )

    if not train_full:
        raise ValueError(
            "time_tail split produced an empty training split. All timestamps "
            "fall into the validation tail; reduce valid_ratio or inspect "
            "timestamp distribution.")
    if not valid:
        raise ValueError(
            "time_tail split produced an empty validation split. Increase "
            "valid_ratio or inspect timestamp distribution.")

    selected_train = _apply_train_ratio(train_full, train_ratio)
    selected_keys = {(file_path, rg_idx) for file_path, rg_idx, _ in selected_train}
    train_time_min: Optional[int] = None
    train_time_max: Optional[int] = None
    for key, (rg_min, rg_max) in train_ranges_by_key.items():
        if key not in selected_keys:
            continue
        if train_time_min is None or rg_min < train_time_min:
            train_time_min = rg_min
        if train_time_max is None or rg_max > train_time_max:
            train_time_max = rg_max
    if train_time_min is None or train_time_max is None:
        raise ValueError("time_tail split produced no selected training timestamps")
    if valid_time_min is None or valid_time_max is None:
        raise ValueError("time_tail split produced no validation timestamps")

    return selected_train, valid, _summary(
        strategy=strategy,
        time_col=split_time_col,
        total_row_groups=total_rgs,
        train_full=train_full,
        train_selected=selected_train,
        valid=valid,
        train_time_min=train_time_min,
        train_time_max=train_time_max,
        valid_time_min=valid_time_min,
        valid_time_max=valid_time_max,
        scanned_time_row_groups=total_rgs,
        split_cutoff_ts=cutoff_ts,
        row_level_time_split=True,
        target_valid_rows=target_valid_rows,
    )
