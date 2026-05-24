"""Frequency-state helpers for sparse embedding row reset.

This module is imported by train / infer, but the expensive Parquet scan is
only executed when ``build_sparse_frequency_state`` is called from train.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pyarrow as pa

from data_split import (
    make_split_row_filter,
    row_filter_mask_from_batch,
    split_row_groups,
)
from feature_semantics import FeatureSemantics, hash_id_array, stable_hash_bucket
from sequence_sampling import (
    normalize_seq_sampling_strategy,
    selected_list_values,
)
from synthetic_features import (
    ABS_TIME_SPARSE_MODE,
    ABS_TIME_USER_INT_FEATURES,
    abs_time_user_int_num_embeddings,
    abs_time_user_int_vocab_size,
    build_abs_time_user_int_matrix,
    is_abs_time_user_int_field,
    normalize_abs_time_timezone,
)


STATS_VERSION = 1
COUNT_CAP = 1001
MANIFEST_KEY = "__manifest_json__"


def parse_freq_bucket_boundaries(value: Any) -> List[int]:
    """Parse frequency bucket boundaries into a sorted positive int list."""
    if value is None:
        return [1, 5, 20, 100, 1000]
    if isinstance(value, str):
        if not value.strip():
            return []
        raw = [int(v.strip()) for v in value.split(",") if v.strip()]
    else:
        raw = [int(v) for v in value]
    return sorted({v for v in raw if v > 0})


def num_frequency_buckets(boundaries: Any) -> int:
    """Return embedding cardinality for buckets including padding bucket 0."""
    return len(parse_freq_bucket_boundaries(boundaries)) + 2


def frequency_bucket_array(freq: np.ndarray, boundaries: Any) -> np.ndarray:
    """Map row frequencies to bucket ids with 0 reserved for padding/unknown."""
    freq_arr = np.asarray(freq, dtype=np.int64)
    out = np.zeros(freq_arr.shape, dtype=np.int64)
    positive = freq_arr > 0
    if not positive.any():
        return out
    edges = np.asarray(parse_freq_bucket_boundaries(boundaries), dtype=np.int64)
    out[positive] = np.searchsorted(edges, freq_arr[positive], side="left") + 1
    return out


def sparse_policy_field_is_protected(
    sparse_state_or_policy: Optional[Mapping[str, Any]],
    field_key: str,
) -> bool:
    """Return True for stable low-cardinality fields that should be protected."""
    if is_abs_time_user_int_field(field_key):
        return True
    if not sparse_state_or_policy:
        return False
    policy = sparse_state_or_policy.get("policy", sparse_state_or_policy)
    fields = policy.get("fields", {}) if isinstance(policy, Mapping) else {}
    field_policy = (fields.get(field_key) or {}).get("policy")
    if field_policy in {"stable_low_card", "protected_fixed"}:
        return True
    manifest = sparse_state_or_policy.get("manifest", {})
    manifest_fields = manifest.get("fields", {}) if isinstance(manifest, Mapping) else {}
    meta = manifest_fields.get(field_key) or {}
    return (
        bool(meta.get("is_abs_time"))
        or meta.get("abs_time_sparse_mode") == ABS_TIME_SPARSE_MODE
    )


def parse_seq_max_lens(value: Any) -> Dict[str, int]:
    """Return a deterministic ``{domain: max_len}`` mapping."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): int(v) for k, v in sorted(value.items())}
    text = str(value).strip()
    if not text:
        return {}
    out: Dict[str, int] = {}
    for pair in text.split(","):
        if not pair.strip():
            continue
        key, raw_value = pair.split(":")
        out[key.strip()] = int(raw_value.strip())
    return {k: out[k] for k in sorted(out)}


def compute_schema_hash(schema_path: str) -> str:
    h = hashlib.sha256()
    with open(schema_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_parquet_files(data_dir: str) -> List[str]:
    import glob

    files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {data_dir}")
    return files


def _select_train_row_groups(
    data_dir: str,
    valid_ratio: float,
    train_ratio: float,
    split_strategy: str = "row_group_tail",
    split_time_col: str = "timestamp",
) -> Tuple[List[Tuple[str, int]], Dict[str, Any], Optional[Dict[str, Any]]]:
    selected, _valid, split = split_row_groups(
        data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
    )
    return [(f, rg) for f, rg, _ in selected], split, make_split_row_filter(split, 'train')


def _make_count_arrays(
    raw_schema: Mapping[str, Any],
    feature_semantics: FeatureSemantics,
    use_abs_time_user_int_feats: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
    counts: Dict[str, np.ndarray] = {}
    fields: Dict[str, Dict[str, Any]] = {}

    for fid, vocab_size, dim in raw_schema.get("user_int", []):
        if feature_semantics.removes_user_numeric_sparse(int(fid)):
            continue
        key = f"user_int_feats_{int(fid)}"
        eff_vocab_size = feature_semantics.effective_sparse_vocab_size(int(vocab_size))
        counts[key] = np.zeros(eff_vocab_size + 1, dtype=np.uint16)
        fields[key] = {
            "kind": "user_int",
            "fid": int(fid),
            "raw_vocab_size": int(vocab_size),
            "vocab_size": int(eff_vocab_size),
            "num_embeddings": int(eff_vocab_size) + 1,
            "dim": int(dim),
            "column": key,
        }

    if use_abs_time_user_int_feats:
        for fid, vocab_size in ABS_TIME_USER_INT_FEATURES:
            key = f"user_int_feats_{int(fid)}"
            canonical_vocab_size = abs_time_user_int_vocab_size(key)
            if canonical_vocab_size is None:
                canonical_vocab_size = int(vocab_size)
            counts[key] = np.zeros(int(canonical_vocab_size) + 1, dtype=np.uint16)
            fields[key] = {
                "kind": "user_int",
                "fid": int(fid),
                "raw_vocab_size": int(canonical_vocab_size),
                "vocab_size": int(canonical_vocab_size),
                "num_embeddings": int(canonical_vocab_size) + 1,
                "dim": 1,
                "column": "timestamp",
                "is_abs_time": True,
                "abs_time_sparse_mode": ABS_TIME_SPARSE_MODE,
                "lowfreq_remap": "none",
            }

    for fid, vocab_size, dim in raw_schema.get("item_int", []):
        if feature_semantics.removes_item_numeric_sparse(int(fid)):
            continue
        key = f"item_int_feats_{int(fid)}"
        eff_vocab_size = feature_semantics.effective_sparse_vocab_size(int(vocab_size))
        counts[key] = np.zeros(eff_vocab_size + 1, dtype=np.uint16)
        fields[key] = {
            "kind": "item_int",
            "fid": int(fid),
            "raw_vocab_size": int(vocab_size),
            "vocab_size": int(eff_vocab_size),
            "num_embeddings": int(eff_vocab_size) + 1,
            "dim": int(dim),
            "column": key,
        }

    if feature_semantics.use_item_id_hash:
        key = f"item_int_feats_{feature_semantics.item_id_feature_id}"
        counts[key] = np.zeros(feature_semantics.item_id_hash_buckets + 1, dtype=np.uint16)
        fields[key] = {
            "kind": "item_int",
            "fid": int(feature_semantics.item_id_feature_id),
            "raw_vocab_size": int(feature_semantics.item_id_hash_buckets),
            "vocab_size": int(feature_semantics.item_id_hash_buckets),
            "num_embeddings": int(feature_semantics.item_id_hash_buckets) + 1,
            "dim": 1,
            "column": "item_id",
            "is_item_id_hash": True,
        }

    for domain, cfg in sorted(raw_schema.get("seq", {}).items()):
        prefix = cfg["prefix"]
        ts_fid = cfg.get("ts_fid")
        for fid, vocab_size in cfg.get("features", []):
            if fid == ts_fid or feature_semantics.is_seq_numeric(str(domain), int(fid)):
                continue
            key = f"{prefix}_{int(fid)}"
            eff_vocab_size = feature_semantics.effective_sparse_vocab_size(int(vocab_size))
            counts[key] = np.zeros(eff_vocab_size + 1, dtype=np.uint16)
            fields[key] = {
                "kind": "seq",
                "domain": str(domain),
                "fid": int(fid),
                "raw_vocab_size": int(vocab_size),
                "vocab_size": int(eff_vocab_size),
                "num_embeddings": int(eff_vocab_size) + 1,
                "column": key,
            }

    return counts, fields


def _increment_counts(counts: np.ndarray, values: np.ndarray) -> None:
    if values.size == 0 or counts.size <= 1:
        return
    valid = values[(values > 0) & (values < int(counts.shape[0]))]
    if valid.size == 0:
        return
    binc = np.bincount(valid.astype(np.int64, copy=False), minlength=counts.shape[0])
    if binc.shape[0] > counts.shape[0]:
        binc = binc[:counts.shape[0]]
    updated = counts.astype(np.int64, copy=False) + binc
    updated = np.minimum(updated, COUNT_CAP)
    counts[:] = updated.astype(np.uint16, copy=False)


def _iter_truncated_list_values(
    offsets: np.ndarray,
    values: np.ndarray,
    max_len: Optional[int] = None,
) -> Iterable[np.ndarray]:
    limit = None if max_len is None else int(max_len)
    for row_idx in range(len(offsets) - 1):
        start = int(offsets[row_idx])
        end = int(offsets[row_idx + 1])
        if limit is not None:
            end = min(end, start + limit)
        if end > start:
            yield values[start:end]


def _increment_list_counts(
    counts: np.ndarray,
    offsets: np.ndarray,
    values: np.ndarray,
    max_len: Optional[int] = None,
    seq_sampling_strategy: str = "recent",
    seq_recent_len: int = 128,
) -> None:
    """Increment counts for a list column in one vectorized batch.

    ``max_len`` mirrors the dataset-side sequence truncation. When every row is
    already no longer than ``max_len``, this falls back to one bincount over the
    entire value buffer. Only rare over-length batches build a per-value mask.
    """
    if values.size == 0:
        return
    if max_len is None:
        _increment_counts(counts, values)
        return

    seq_sampling_strategy = normalize_seq_sampling_strategy(seq_sampling_strategy)

    lengths = np.diff(offsets).astype(np.int64, copy=False)
    if lengths.size == 0:
        return
    max_len = int(max_len)
    if max_len <= 0:
        return
    if int(lengths.max(initial=0)) <= max_len:
        _increment_counts(counts, values)
        return

    kept = selected_list_values(
        offsets,
        values,
        max_len=max_len,
        strategy=seq_sampling_strategy,
        recent_len=seq_recent_len,
    )
    _increment_counts(counts, kept)


def _encode_scalar_for_counts(
    feature_semantics: FeatureSemantics,
    col: Any,
    raw_vocab_size: int,
) -> np.ndarray:
    missing = col.is_null().to_numpy(zero_copy_only=False).astype(bool)
    values = (
        col.fill_null(0)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )
    present = values < int(raw_vocab_size)
    return feature_semantics.encode_sparse_array(
        values,
        raw_vocab_size=raw_vocab_size,
        present_mask=present,
        missing_mask=missing,
    )


def _encode_list_values_for_counts(
    feature_semantics: FeatureSemantics,
    values: np.ndarray,
    raw_vocab_size: int,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    present = values < int(raw_vocab_size)
    return feature_semantics.encode_sparse_array(
        values,
        raw_vocab_size=raw_vocab_size,
        present_mask=present,
    )


def build_sparse_frequency_state(
    data_dir: str,
    schema_path: str,
    valid_ratio: float,
    train_ratio: float,
    seq_max_lens: Mapping[str, int],
    batch_size: int = 8192,
    feature_semantics: Optional[FeatureSemantics] = None,
    split_strategy: str = "row_group_tail",
    split_time_col: str = "timestamp",
    seq_sampling_strategy: str = "recent",
    seq_recent_len: int = 128,
    use_abs_time_user_int_feats: bool = False,
    abs_time_timezone: str = "utc",
) -> Dict[str, Any]:
    """Scan the training split once and build capped row-frequency counts."""
    import pyarrow.parquet as pq

    feature_semantics = feature_semantics or FeatureSemantics()
    abs_time_timezone = normalize_abs_time_timezone(abs_time_timezone)
    seq_sampling_strategy = normalize_seq_sampling_strategy(seq_sampling_strategy)
    with open(schema_path, "r", encoding="utf-8") as f:
        raw_schema = json.load(f)
    counts, fields = _make_count_arrays(
        raw_schema,
        feature_semantics,
        use_abs_time_user_int_feats=use_abs_time_user_int_feats,
    )
    selected_rgs, split, row_filter = _select_train_row_groups(
        data_dir=data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
    )
    canonical_seq_max_lens = parse_seq_max_lens(seq_max_lens)

    # Precompute which fields belong to each schema group.
    user_fields = [
        f"user_int_feats_{int(fid)}" for fid, _, _ in raw_schema.get("user_int", [])
        if not feature_semantics.removes_user_numeric_sparse(int(fid))
    ]
    if use_abs_time_user_int_feats:
        user_fields.extend(
            f"user_int_feats_{int(fid)}" for fid, _ in ABS_TIME_USER_INT_FEATURES)
    item_fields = [
        f"item_int_feats_{int(fid)}" for fid, _, _ in raw_schema.get("item_int", [])
        if not feature_semantics.removes_item_numeric_sparse(int(fid))
    ]
    if feature_semantics.use_item_id_hash:
        item_fields.append(f"item_int_feats_{feature_semantics.item_id_feature_id}")
    seq_fields_by_domain: Dict[str, List[str]] = {}
    for domain, cfg in sorted(raw_schema.get("seq", {}).items()):
        prefix = cfg["prefix"]
        ts_fid = cfg.get("ts_fid")
        seq_fields_by_domain[str(domain)] = [
            f"{prefix}_{int(fid)}"
            for fid, _ in cfg.get("features", [])
            if fid != ts_fid and not feature_semantics.is_seq_numeric(str(domain), int(fid))
        ]

    needed_columns = sorted(set(
        [
            fields[field]["column"] for field in user_fields
            if field in fields and not fields[field].get("is_abs_time")
        ]
        + [
            fields[field]["column"] for field in item_fields
            if field in fields
        ]
        + [field for fields_in_domain in seq_fields_by_domain.values()
           for field in fields_in_domain]
    ))
    if row_filter:
        needed_columns = sorted(set(needed_columns + [str(row_filter["time_col"])]))
    if use_abs_time_user_int_feats:
        needed_columns = sorted(set(needed_columns + ["timestamp"]))
    total_rgs = len(selected_rgs)
    processed_rgs = 0
    last_log_time = time.time()

    for file_path, rg_idx in selected_rgs:
        pf = pq.ParquetFile(file_path)
        available_columns = set(pf.schema_arrow.names)
        use_columns = [col for col in needed_columns if col in available_columns]
        missing_columns = [col for col in needed_columns if col not in available_columns]
        if missing_columns:
            logging.debug(
                "Sparse stats missing %d sparse columns in %s row_group=%s; "
                "first_missing=%s",
                len(missing_columns),
                file_path,
                rg_idx,
                missing_columns[:5],
            )
        if not use_columns:
            processed_rgs += 1
            continue

        for batch in pf.iter_batches(
            batch_size=batch_size,
            row_groups=[rg_idx],
            columns=use_columns,
        ):
            if row_filter:
                mask = row_filter_mask_from_batch(batch, row_filter)
                if mask is not None:
                    keep = int(mask.sum())
                    if keep <= 0:
                        continue
                    if keep < batch.num_rows:
                        batch = batch.filter(pa.array(mask))
            names = set(batch.schema.names)
            if use_abs_time_user_int_feats and "timestamp" in names:
                ts_col = batch.column(batch.schema.get_field_index("timestamp"))
                timestamps = ts_col.to_numpy(zero_copy_only=False).astype(
                    np.int64, copy=False)
                abs_time = build_abs_time_user_int_matrix(
                    timestamps,
                    timezone=abs_time_timezone,
                )
                for col_idx, (fid, _vocab_size) in enumerate(ABS_TIME_USER_INT_FEATURES):
                    field_key = f"user_int_feats_{int(fid)}"
                    if field_key in counts:
                        _increment_counts(counts[field_key], abs_time[:, col_idx])
            for field_key in user_fields + item_fields:
                if field_key not in fields:
                    continue
                spec = fields[field_key]
                if spec.get("is_abs_time"):
                    continue
                column = spec.get("column", field_key)
                if column not in names:
                    continue
                col = batch.column(batch.schema.get_field_index(column))
                if spec.get("is_item_id_hash"):
                    raw_ids = (
                        col.fill_null(0)
                        .to_numpy(zero_copy_only=False)
                        .astype(np.int64, copy=False)
                    )
                    values = hash_id_array(
                        raw_ids,
                        "item_id",
                        feature_semantics.item_id_hash_buckets,
                    )
                    _increment_counts(counts[field_key], values)
                    continue
                if int(spec.get("dim", 1)) == 1:
                    values = _encode_scalar_for_counts(
                        feature_semantics,
                        col,
                        int(spec["raw_vocab_size"]),
                    )
                    _increment_counts(counts[field_key], values)
                else:
                    offsets = col.offsets.to_numpy()
                    values = col.values.to_numpy(zero_copy_only=False).astype(
                        np.int64, copy=False)
                    values = _encode_list_values_for_counts(
                        feature_semantics,
                        values,
                        int(spec["raw_vocab_size"]),
                    )
                    _increment_list_counts(
                        counts[field_key],
                        offsets,
                        values,
                        max_len=None,
                    )

            for domain, field_keys in seq_fields_by_domain.items():
                max_len = canonical_seq_max_lens.get(domain, 256)
                for field_key in field_keys:
                    if field_key not in names:
                        continue
                    spec = fields[field_key]
                    col = batch.column(batch.schema.get_field_index(field_key))
                    offsets = col.offsets.to_numpy()
                    values = col.values.to_numpy(zero_copy_only=False).astype(
                        np.int64, copy=False)
                    values = _encode_list_values_for_counts(
                        feature_semantics,
                        values,
                        int(spec["raw_vocab_size"]),
                    )
                    _increment_list_counts(
                        counts[field_key],
                        offsets,
                        values,
                        max_len=max_len,
                        seq_sampling_strategy=seq_sampling_strategy,
                        seq_recent_len=seq_recent_len,
                    )

        processed_rgs += 1
        now = time.time()
        if processed_rgs == 1 or processed_rgs % 20 == 0 or now - last_log_time >= 60:
            logging.info(
                "Sparse stats progress: %d/%d row_groups (%.1f%%)",
                processed_rgs,
                total_rgs,
                100.0 * processed_rgs / max(total_rgs, 1),
            )
            last_log_time = now

    manifest = _build_manifest(
        counts=counts,
        fields=fields,
        schema_hash=compute_schema_hash(schema_path),
        seq_max_lens=canonical_seq_max_lens,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split=split,
        feature_semantics=feature_semantics,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
        seq_sampling_strategy=seq_sampling_strategy,
        seq_recent_len=seq_recent_len,
        use_abs_time_user_int_feats=use_abs_time_user_int_feats,
        abs_time_timezone=abs_time_timezone,
    )
    policy = build_sparse_policy(counts)
    return {
        "counts": counts,
        "manifest": manifest,
        "policy": policy,
    }


def _checksum_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _field_summary(counts: np.ndarray) -> Dict[str, Any]:
    positive = counts[counts > 0].astype(np.float64, copy=False)
    unique = int(positive.size)
    total = float(positive.sum())
    singleton = int((positive == 1).sum())
    low5 = int((positive <= 5).sum())
    top1 = float(positive.max() / total) if total > 0 else 0.0
    sorted_counts = np.sort(positive)
    top10 = float(sorted_counts[-10:].sum() / total) if total > 0 else 0.0
    return {
        "occ": int(total),
        "unique": unique,
        "singleton_ratio": float(singleton / max(unique, 1)),
        "low5_ratio": float(low5 / max(unique, 1)),
        "top1_share": top1,
        "top10_share": top10,
    }


def build_sparse_policy(counts: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    fields: Dict[str, Dict[str, Any]] = {}
    risk: List[Tuple[str, float]] = []
    for key, arr in counts.items():
        summary = _field_summary(arr)
        if is_abs_time_user_int_field(key):
            fields[key] = {
                **summary,
                "policy": "protected_fixed",
                "abs_time_sparse_mode": ABS_TIME_SPARSE_MODE,
            }
            continue
        is_long_tail = (
            summary["singleton_ratio"] >= 0.60
            or summary["low5_ratio"] >= 0.90
        )
        is_stable_low_card = (
            summary["unique"] <= 20
            and summary["top1_share"] >= 0.50
        )
        score = (
            summary["singleton_ratio"]
            + summary["low5_ratio"]
            - 0.5 * summary["top1_share"]
        )
        fields[key] = {
            **summary,
            "policy": (
                "stable_low_card"
                if is_stable_low_card
                else "long_tail" if is_long_tail else "default"
            ),
        }
        if is_long_tail and not is_stable_low_card:
            risk.append((key, float(score)))
    risk.sort(key=lambda item: item[1], reverse=True)
    return {
        "policy_version": 1,
        "fields": fields,
        "top_risk_fields": [key for key, _ in risk[:20]],
    }


def _build_manifest(
    counts: Mapping[str, np.ndarray],
    fields: Mapping[str, Dict[str, Any]],
    schema_hash: str,
    seq_max_lens: Mapping[str, int],
    valid_ratio: float,
    train_ratio: float,
    split: Mapping[str, Any],
    feature_semantics: FeatureSemantics,
    split_strategy: str,
    split_time_col: str,
    seq_sampling_strategy: str,
    seq_recent_len: int,
    use_abs_time_user_int_feats: bool = False,
    abs_time_timezone: str = "utc",
) -> Dict[str, Any]:
    field_manifest: Dict[str, Dict[str, Any]] = {}
    for key, arr in sorted(counts.items()):
        spec = dict(fields[key])
        field_manifest[key] = {
            "kind": spec.get("kind"),
            "domain": spec.get("domain"),
            "fid": spec.get("fid"),
            "raw_vocab_size": int(spec.get("raw_vocab_size", spec["vocab_size"])),
            "vocab_size": int(spec["vocab_size"]),
            "num_embeddings": int(spec["num_embeddings"]),
            "count_shape": list(arr.shape),
            "checksum": _checksum_array(arr),
        }
        if spec.get("is_item_id_hash"):
            field_manifest[key]["is_item_id_hash"] = True
        if spec.get("is_abs_time"):
            field_manifest[key]["is_abs_time"] = True
            field_manifest[key]["abs_time_sparse_mode"] = ABS_TIME_SPARSE_MODE
            field_manifest[key]["lowfreq_remap"] = "none"
    return {
        "stats_version": STATS_VERSION,
        "schema_hash": schema_hash,
        "seq_max_lens": parse_seq_max_lens(seq_max_lens),
        "valid_ratio": float(valid_ratio),
        "train_ratio": float(train_ratio),
        "split_strategy": str(split_strategy or "row_group_tail"),
        "split_time_col": str(split_time_col or "timestamp"),
        "seq_sampling_strategy": normalize_seq_sampling_strategy(seq_sampling_strategy),
        "seq_recent_len": int(seq_recent_len),
        "use_abs_time_user_int_feats": bool(use_abs_time_user_int_feats),
        "abs_time_timezone": normalize_abs_time_timezone(abs_time_timezone),
        "abs_time_sparse_mode": (
            ABS_TIME_SPARSE_MODE if use_abs_time_user_int_feats else "none"
        ),
        "train_split": dict(split),
        "feature_semantics": feature_semantics.to_manifest(),
        "feature_semantics_fingerprint": feature_semantics.fingerprint(),
        "fields": field_manifest,
    }


def expand_state_for_lowfreq_remap(
    state: Mapping[str, Any],
    lowfreq_remap: str = "none",
    lowfreq_hash_buckets: int = 1024,
    sparse_min_id_freq: int = 3,
) -> Dict[str, Any]:
    """Expand count arrays / manifest so remapped ids have non-colliding rows.

    Existing raw ids keep their original row numbers. Low-frequency ids are
    remapped by dataset.py to rows starting at the original ``num_embeddings``:

    - ``hash``: append ``lowfreq_hash_buckets`` rows.
    - ``oov``: append one shared OOV row.

    Protected fields are not expanded or remapped. Synthetic absolute-time
    fields are rebuilt to their canonical all-zero validation-only shapes.
    """
    mode = str(lowfreq_remap or "none").lower()
    if mode not in {"none", "hash", "oov"}:
        raise ValueError(f"Unknown lowfreq_remap={lowfreq_remap!r}")
    if mode == "none":
        return dict(state)

    extra_rows = int(lowfreq_hash_buckets) if mode == "hash" else 1
    if extra_rows <= 0:
        raise ValueError(
            f"lowfreq_hash_buckets must be positive for remap, got {extra_rows}")
    min_freq = max(1, int(sparse_min_id_freq))

    counts_in = state.get("counts") or {}
    manifest_in = state.get("manifest") or {}
    policy_in = state.get("policy") or {}
    fields_in = manifest_in.get("fields", {})

    counts_out: Dict[str, np.ndarray] = {}
    manifest = json.loads(json.dumps(manifest_in))
    manifest_fields = manifest.setdefault("fields", {})

    for field_key, arr in counts_in.items():
        src = np.asarray(arr, dtype=np.uint16)
        meta_in = fields_in.get(field_key, {})
        meta = dict(manifest_fields.get(field_key, meta_in))
        original_num_embeddings = int(
            meta.get("original_num_embeddings", src.shape[0]))
        already_mode = meta.get("lowfreq_remap")
        already_extra = int(meta.get("lowfreq_extra_rows", 0))
        abs_time_field = is_abs_time_user_int_field(field_key)
        protected = sparse_policy_field_is_protected(
            {"manifest": manifest_in, "policy": policy_in},
            field_key,
        )

        if abs_time_field:
            canonical_vocab = abs_time_user_int_vocab_size(field_key)
            canonical_rows = abs_time_user_int_num_embeddings(field_key)
            if canonical_vocab is None or canonical_rows is None:
                raise ValueError(f"Unknown abs-time field: {field_key}")
            dst = np.zeros(int(canonical_rows), dtype=np.uint16)
            copy_rows = min(int(canonical_rows), int(src.shape[0]))
            if copy_rows > 0:
                dst[:copy_rows] = src[:copy_rows]
            meta["is_abs_time"] = True
            meta["abs_time_sparse_mode"] = ABS_TIME_SPARSE_MODE
            meta["raw_vocab_size"] = int(canonical_vocab)
            meta["vocab_size"] = int(canonical_vocab)
            meta["num_embeddings"] = int(canonical_rows)
            meta["original_num_embeddings"] = int(canonical_rows)
            meta["lowfreq_remap"] = "none"
            meta["lowfreq_extra_rows"] = 0
        elif protected:
            dst = src.copy()
            meta["lowfreq_remap"] = "none"
            meta["lowfreq_extra_rows"] = 0
        elif already_mode == mode and already_extra == extra_rows:
            dst = src.copy()
        else:
            if src.shape[0] != original_num_embeddings:
                src = src[:original_num_embeddings]
            extra_counts = np.zeros(extra_rows, dtype=np.uint16)
            low_idx = np.flatnonzero((src > 0) & (src < min_freq))
            if low_idx.size > 0:
                if mode == "oov":
                    extra_counts[0] = np.uint16(
                        min(int(src[low_idx].astype(np.int64).sum()), COUNT_CAP))
                else:
                    tmp = extra_counts.astype(np.int64)
                    for raw_id in low_idx:
                        bucket = stable_hash_bucket(
                            field_key, int(raw_id), extra_rows)
                        tmp[bucket] += int(src[raw_id])
                    extra_counts = np.minimum(tmp, COUNT_CAP).astype(np.uint16)
            dst = np.concatenate([
                src.astype(np.uint16, copy=True),
                extra_counts,
            ])
            meta["lowfreq_remap"] = mode
            meta["lowfreq_extra_rows"] = extra_rows
            meta["sparse_min_id_freq"] = min_freq

        if abs_time_field:
            meta["original_num_embeddings"] = int(dst.shape[0])
            meta["num_embeddings"] = int(dst.shape[0])
            meta["vocab_size"] = int(abs_time_user_int_vocab_size(field_key))
        else:
            meta["original_num_embeddings"] = original_num_embeddings
            meta["num_embeddings"] = int(dst.shape[0])
            meta["vocab_size"] = int(dst.shape[0]) - 1
        meta["count_shape"] = list(dst.shape)
        meta["checksum"] = _checksum_array(dst)
        manifest_fields[field_key] = meta
        counts_out[field_key] = dst

    policy = json.loads(json.dumps(policy_in))
    policy["lowfreq_remap"] = mode
    policy["lowfreq_hash_buckets"] = int(lowfreq_hash_buckets)
    policy["effective_remap_rows"] = extra_rows
    policy_fields_out = policy.setdefault("fields", {})
    for field_key, dst in counts_out.items():
        if not is_abs_time_user_int_field(field_key):
            continue
        policy_fields_out[field_key] = {
            **_field_summary(dst),
            "policy": "protected_fixed",
            "abs_time_sparse_mode": ABS_TIME_SPARSE_MODE,
        }
    if "top_risk_fields" in policy:
        policy["top_risk_fields"] = [
            key for key in policy.get("top_risk_fields", [])
            if not is_abs_time_user_int_field(key)
        ]

    return {
        "counts": counts_out,
        "manifest": manifest,
        "policy": policy,
        "path": state.get("path"),
        "policy_path": state.get("policy_path"),
    }


def save_sparse_frequency_state(
    state: Mapping[str, Any],
    npz_path: str,
    policy_path: Optional[str] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    manifest = dict(state["manifest"])
    arrays = {
        key: np.asarray(arr, dtype=np.uint16)
        for key, arr in state["counts"].items()
    }
    arrays[MANIFEST_KEY] = np.array(json.dumps(manifest, sort_keys=True))
    fd, tmp_path = tempfile.mkstemp(
        prefix=os.path.basename(npz_path) + ".",
        suffix=".tmp",
        dir=os.path.dirname(os.path.abspath(npz_path)),
    )
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp_path, npz_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if policy_path:
        tmp_policy = policy_path + ".tmp"
        with open(tmp_policy, "w", encoding="utf-8") as f:
            json.dump(state.get("policy", {}), f, indent=2, sort_keys=True)
        os.replace(tmp_policy, policy_path)


def load_sparse_frequency_state(
    npz_path: str,
    policy_path: Optional[str] = None,
) -> Dict[str, Any]:
    if not npz_path or not os.path.exists(npz_path):
        raise FileNotFoundError(f"sparse frequency state not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        if MANIFEST_KEY not in data.files:
            raise ValueError(f"{npz_path} is missing {MANIFEST_KEY}")
        manifest = json.loads(str(data[MANIFEST_KEY].item()))
        counts = {
            key: data[key].astype(np.uint16, copy=True)
            for key in data.files
            if key != MANIFEST_KEY
        }
    policy: Dict[str, Any] = {}
    if policy_path and os.path.exists(policy_path):
        with open(policy_path, "r", encoding="utf-8") as f:
            policy = json.load(f)
    return {
        "counts": counts,
        "manifest": manifest,
        "policy": policy,
        "path": npz_path,
        "policy_path": policy_path,
    }


def validate_frequency_state_against_registry(
    state: Mapping[str, Any],
    registry: Mapping[str, Mapping[str, Any]],
    schema_hash: str,
    seq_max_lens: Mapping[str, int],
    strict: bool = True,
) -> Dict[str, Any]:
    manifest = state.get("manifest") or {}
    counts = state.get("counts") or {}
    if manifest.get("stats_version") != STATS_VERSION:
        raise ValueError(
            f"Unsupported sparse stats version: {manifest.get('stats_version')}")
    if manifest.get("schema_hash") != schema_hash:
        raise ValueError(
            "Sparse stats schema_hash mismatch: "
            f"state={manifest.get('schema_hash')} current={schema_hash}")
    expected_seq = parse_seq_max_lens(seq_max_lens)
    if parse_seq_max_lens(manifest.get("seq_max_lens", {})) != expected_seq:
        raise ValueError(
            "Sparse stats seq_max_lens mismatch: "
            f"state={manifest.get('seq_max_lens')} current={expected_seq}")

    fields = manifest.get("fields", {})
    checked = 0
    missing: List[str] = []
    for field_key, entry in sorted(registry.items()):
        if field_key not in counts or field_key not in fields:
            missing.append(field_key)
            continue
        arr = counts[field_key]
        meta = fields[field_key]
        if int(arr.shape[0]) != int(entry["num_embeddings"]):
            raise ValueError(
                f"Sparse stats count shape mismatch for {field_key}: "
                f"counts={arr.shape[0]} emb={entry['num_embeddings']}")
        if int(meta.get("vocab_size", -1)) != int(entry["vocab_size"]):
            raise ValueError(
                f"Sparse stats vocab mismatch for {field_key}: "
                f"state={meta.get('vocab_size')} emb={entry['vocab_size']}")
        if list(meta.get("count_shape", [])) != list(arr.shape):
            raise ValueError(
                f"Sparse stats manifest shape mismatch for {field_key}: "
                f"manifest={meta.get('count_shape')} actual={list(arr.shape)}")
        if _checksum_array(arr) != meta.get("checksum"):
            raise ValueError(f"Sparse stats checksum mismatch for {field_key}")
        if arr.shape[0] > 0 and int(arr[0]) != 0:
            raise ValueError(f"Sparse stats padding row count must be zero: {field_key}")
        checked += 1
    if missing and strict:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Sparse stats missing {len(missing)} registry fields: {preview}")
    extra = sorted(set(counts.keys()) - set(registry.keys()))
    return {
        "checked_fields": checked,
        "missing_fields": missing,
        "extra_fields": extra,
    }


def sparse_state_summary(state: Mapping[str, Any]) -> Dict[str, Any]:
    counts = state.get("counts") or {}
    policy = state.get("policy") or {}
    field_policies = policy.get("fields", {})
    risky = [
        key for key, item in field_policies.items()
        if item.get("policy") == "long_tail"
    ]
    return {
        "field_count": len(counts),
        "risk_field_count": len(risky),
        "top_risk_fields": policy.get("top_risk_fields", [])[:10],
        "train_split": (state.get("manifest") or {}).get("train_split", {}),
    }
