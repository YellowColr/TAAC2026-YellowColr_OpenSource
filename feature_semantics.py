"""Feature-semantics helpers shared by dataset / sparse stats / inference.

The raw schema only tells us whether a column is int, dense, or sequence.  It
does not tell us whether an integer column is a categorical id, a numeric
counter, or a sentinel-heavy categorical feature.  This module keeps the small
amount of manually-curated semantic information in one place so ablations can
flip it on/off from the CLI.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np


SEMANTIC_MISSING_ID = 1
SEMANTIC_ZERO_ID = 2
SEMANTIC_NEGATIVE_ID = 3
SEMANTIC_POSITIVE_SHIFT = 3


# Hard-coded sample-audit candidates.  User fid 54 is the cleanest first
# candidate for dual-path ablation.  Item fids 16/85 are plausible numeric
# scalars too, but adding them creates an item_dense token and changes the
# RankMixer token count, so run.sh keeps them out of the first recommended
# numeric experiment.
SAMPLE_AUDIT_NUMERIC_USER_INT = {54}
SAMPLE_AUDIT_NUMERIC_ITEM_INT = {16, 85}


def _parse_int_set(value: Any) -> Set[int]:
    if value is None:
        return set()
    if isinstance(value, str):
        if not value.strip():
            return set()
        return {int(v.strip()) for v in value.split(",") if v.strip()}
    return {int(v) for v in value}


def parse_seq_fid_map(value: Any) -> Dict[str, Set[int]]:
    """Parse ``seq_a:1,2;seq_b:3`` into ``{domain: {fid, ...}}``."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): _parse_int_set(v) for k, v in value.items()}
    text = str(value).strip()
    if not text:
        return {}
    out: Dict[str, Set[int]] = {}
    for chunk in text.split(";"):
        if not chunk.strip():
            continue
        domain, raw_fids = chunk.split(":", 1)
        out[str(domain).strip()] = _parse_int_set(raw_fids)
    return out


def _merge_seq_maps(base: Dict[str, Set[int]], extra: Mapping[str, Iterable[int]]) -> None:
    for domain, fids in extra.items():
        base.setdefault(str(domain), set()).update(int(fid) for fid in fids)


def _seq_map_to_jsonable(value: Mapping[str, Set[int]]) -> Dict[str, List[int]]:
    return {str(k): sorted(int(v) for v in vals) for k, vals in sorted(value.items())}


def stable_hash_bucket(field_key: str, raw_id: int, num_buckets: int) -> int:
    """Stable per-field hash bucket. Never use Python's randomized hash()."""
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be positive, got {num_buckets}")
    payload = f"{field_key}:{int(raw_id)}".encode("utf-8")
    digest = hashlib.sha1(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % int(num_buckets)


def should_protect_semantic_sparse_rows(
    manifest_or_state: Mapping[str, Any],
    field_key: str,
) -> bool:
    """Return whether rows 1..3 are reserved semantic sparse buckets.

    The synthetic item_id hash field is already a hashed categorical feature;
    its low-numbered rows are ordinary hash buckets and should not receive the
    missing/zero/negative protection.
    """
    manifest = manifest_or_state.get("manifest", manifest_or_state)
    semantics = manifest.get("feature_semantics") or {}
    if semantics.get("sparse_value_encoding") != "zero_missing":
        return False
    if semantics.get("use_item_id_hash"):
        item_fid = int(semantics.get("item_id_feature_id", 1000000))
        if str(field_key) == f"item_int_feats_{item_fid}":
            return False
    return True


class FeatureSemantics:
    """Resolved feature-semantics configuration.

    ``sparse_value_encoding='legacy'`` preserves the old behavior:
    non-positive sparse values collapse to padding id 0.

    ``numeric_int_mode`` controls scalar int candidates:
      off   = keep as sparse only
      dense = remove from sparse and append numeric dense channels
      dual  = keep sparse and append numeric dense channels

    ``sparse_value_encoding='zero_missing'`` reserves:
      0 = padding
      1 = scalar null / missing
      2 = raw value 0
      3 = raw negative sentinel
      raw positive x -> x + 3
    """

    def __init__(
        self,
        sparse_value_encoding: str = "legacy",
        numeric_int_mode: str = "off",
        numeric_user_int_fids: Optional[Iterable[int]] = None,
        numeric_item_int_fids: Optional[Iterable[int]] = None,
        seq_numeric_mode: str = "off",
        seq_numeric_fids: Optional[Mapping[str, Iterable[int]]] = None,
        use_item_id_hash: bool = False,
        item_id_hash_buckets: int = 262144,
        item_id_feature_id: int = 1000000,
        numeric_log_scale: float = 16.0,
        numeric_clip_value: float = 8.0,
    ) -> None:
        sparse_value_encoding = str(sparse_value_encoding or "legacy").lower()
        if sparse_value_encoding not in {"legacy", "zero_missing"}:
            raise ValueError(
                f"Unknown sparse_value_encoding={sparse_value_encoding!r}")
        numeric_int_mode = str(numeric_int_mode or "off").lower()
        if numeric_int_mode not in {"off", "dense", "dual"}:
            raise ValueError(f"Unknown numeric_int_mode={numeric_int_mode!r}")
        seq_numeric_mode = str(seq_numeric_mode or "off").lower()
        if seq_numeric_mode not in {"off", "dense"}:
            raise ValueError(f"Unknown seq_numeric_mode={seq_numeric_mode!r}")

        self.sparse_value_encoding = sparse_value_encoding
        self.numeric_int_mode = numeric_int_mode
        self.numeric_user_int_fids = {int(v) for v in (numeric_user_int_fids or [])}
        self.numeric_item_int_fids = {int(v) for v in (numeric_item_int_fids or [])}
        self.seq_numeric_mode = seq_numeric_mode
        self.seq_numeric_fids = {
            str(k): {int(v) for v in vals}
            for k, vals in (seq_numeric_fids or {}).items()
        }
        self.use_item_id_hash = bool(use_item_id_hash)
        self.item_id_hash_buckets = max(1, int(item_id_hash_buckets))
        self.item_id_feature_id = int(item_id_feature_id)
        self.numeric_log_scale = max(1e-6, float(numeric_log_scale))
        self.numeric_clip_value = max(0.0, float(numeric_clip_value))

    @classmethod
    def from_sources(
        cls,
        preset: str = "none",
        config_path: str = "",
        sparse_value_encoding: str = "legacy",
        numeric_int_mode: str = "off",
        numeric_user_int_fids: Any = "",
        numeric_item_int_fids: Any = "",
        seq_numeric_mode: str = "off",
        seq_numeric_fids: Any = "",
        use_item_id_hash: bool = False,
        item_id_hash_buckets: int = 262144,
        item_id_feature_id: int = 1000000,
        numeric_log_scale: float = 16.0,
        numeric_clip_value: float = 8.0,
    ) -> "FeatureSemantics":
        preset = str(preset or "none").lower()
        if preset not in {"none", "sample_audit"}:
            raise ValueError(f"Unknown feature_semantics_preset={preset!r}")

        cfg: Dict[str, Any] = {}
        if config_path:
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"feature_semantics_config not found: {config_path}")
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

        user_numeric: Set[int] = set()
        item_numeric: Set[int] = set()
        seq_numeric: Dict[str, Set[int]] = {}
        if preset == "sample_audit":
            user_numeric.update(SAMPLE_AUDIT_NUMERIC_USER_INT)
            item_numeric.update(SAMPLE_AUDIT_NUMERIC_ITEM_INT)

        user_numeric.update(_parse_int_set(cfg.get("numeric_user_int_fids")))
        item_numeric.update(_parse_int_set(cfg.get("numeric_item_int_fids")))
        _merge_seq_maps(seq_numeric, parse_seq_fid_map(cfg.get("seq_numeric_fids")))

        user_numeric.update(_parse_int_set(numeric_user_int_fids))
        item_numeric.update(_parse_int_set(numeric_item_int_fids))
        _merge_seq_maps(seq_numeric, parse_seq_fid_map(seq_numeric_fids))

        sparse_value_encoding = cfg.get("sparse_value_encoding", sparse_value_encoding)
        numeric_int_mode = cfg.get("numeric_int_mode", numeric_int_mode)
        seq_numeric_mode = cfg.get("seq_numeric_mode", seq_numeric_mode)
        use_item_id_hash = bool(cfg.get("use_item_id_hash", use_item_id_hash))
        item_id_hash_buckets = int(cfg.get("item_id_hash_buckets", item_id_hash_buckets))
        item_id_feature_id = int(cfg.get("item_id_feature_id", item_id_feature_id))
        numeric_log_scale = float(cfg.get("numeric_log_scale", numeric_log_scale))
        numeric_clip_value = float(cfg.get("numeric_clip_value", numeric_clip_value))

        return cls(
            sparse_value_encoding=sparse_value_encoding,
            numeric_int_mode=numeric_int_mode,
            numeric_user_int_fids=user_numeric,
            numeric_item_int_fids=item_numeric,
            seq_numeric_mode=seq_numeric_mode,
            seq_numeric_fids=seq_numeric,
            use_item_id_hash=use_item_id_hash,
            item_id_hash_buckets=item_id_hash_buckets,
            item_id_feature_id=item_id_feature_id,
            numeric_log_scale=numeric_log_scale,
            numeric_clip_value=numeric_clip_value,
        )

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "sparse_value_encoding": self.sparse_value_encoding,
            "numeric_int_mode": self.numeric_int_mode,
            "numeric_user_int_fids": sorted(self.numeric_user_int_fids),
            "numeric_item_int_fids": sorted(self.numeric_item_int_fids),
            "seq_numeric_mode": self.seq_numeric_mode,
            "seq_numeric_fids": _seq_map_to_jsonable(self.seq_numeric_fids),
            "use_item_id_hash": self.use_item_id_hash,
            "item_id_hash_buckets": self.item_id_hash_buckets,
            "item_id_feature_id": self.item_id_feature_id,
            "numeric_log_scale": self.numeric_log_scale,
            "numeric_clip_value": self.numeric_clip_value,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_manifest(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def uses_semantic_sparse_encoding(self) -> bool:
        return self.sparse_value_encoding == "zero_missing"

    def effective_sparse_vocab_size(self, raw_vocab_size: int) -> int:
        raw_vocab_size = int(raw_vocab_size)
        if raw_vocab_size <= 0:
            return raw_vocab_size
        if not self.uses_semantic_sparse_encoding:
            return raw_vocab_size
        return raw_vocab_size + SEMANTIC_POSITIVE_SHIFT - 1

    def is_user_int_numeric(self, fid: int) -> bool:
        return self.removes_user_numeric_sparse(fid)

    def is_item_int_numeric(self, fid: int) -> bool:
        return self.removes_item_numeric_sparse(fid)

    def uses_user_numeric_dense(self, fid: int) -> bool:
        return (
            self.numeric_int_mode in {"dense", "dual"}
            and int(fid) in self.numeric_user_int_fids
        )

    def uses_item_numeric_dense(self, fid: int) -> bool:
        return (
            self.numeric_int_mode in {"dense", "dual"}
            and int(fid) in self.numeric_item_int_fids
        )

    def removes_user_numeric_sparse(self, fid: int) -> bool:
        return self.numeric_int_mode == "dense" and int(fid) in self.numeric_user_int_fids

    def removes_item_numeric_sparse(self, fid: int) -> bool:
        return self.numeric_int_mode == "dense" and int(fid) in self.numeric_item_int_fids

    def is_seq_numeric(self, domain: str, fid: int) -> bool:
        return (
            self.seq_numeric_mode == "dense"
            and int(fid) in self.seq_numeric_fids.get(str(domain), set())
        )

    def encode_sparse_array(
        self,
        values: np.ndarray,
        raw_vocab_size: int,
        present_mask: Optional[np.ndarray] = None,
        missing_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        arr = np.asarray(values, dtype=np.int64)
        raw_vocab_size = int(raw_vocab_size)
        if not self.uses_semantic_sparse_encoding or raw_vocab_size <= 0:
            out = arr.copy()
            out[out <= 0] = 0
            if present_mask is not None:
                out = np.where(present_mask, out, 0)
            return out.astype(np.int64, copy=False)

        if present_mask is None:
            present = np.ones(arr.shape, dtype=bool)
        else:
            present = np.asarray(present_mask, dtype=bool)
        if missing_mask is None:
            missing = np.zeros(arr.shape, dtype=bool)
        else:
            missing = np.asarray(missing_mask, dtype=bool)

        out = np.zeros(arr.shape, dtype=np.int64)
        missing_valid = present & missing
        data_valid = present & ~missing
        out[missing_valid] = SEMANTIC_MISSING_ID
        out[data_valid & (arr == 0)] = SEMANTIC_ZERO_ID
        out[data_valid & (arr < 0)] = SEMANTIC_NEGATIVE_ID
        pos = data_valid & (arr > 0) & (arr < raw_vocab_size)
        out[pos] = arr[pos] + SEMANTIC_POSITIVE_SHIFT
        return out

    def regular_sparse_mask(self, ids: np.ndarray) -> np.ndarray:
        if not self.uses_semantic_sparse_encoding:
            return np.asarray(ids) > 0
        return np.asarray(ids) > SEMANTIC_NEGATIVE_ID

    def transform_numeric_array(
        self,
        values: np.ndarray,
        present_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        finite = np.isfinite(arr)
        if present_mask is not None:
            finite &= np.asarray(present_mask, dtype=bool)
        out = np.zeros(arr.shape, dtype=np.float32)
        transformed = np.sign(arr) * np.log1p(np.abs(arr)) / self.numeric_log_scale
        if self.numeric_clip_value > 0:
            transformed = np.clip(
                transformed,
                -self.numeric_clip_value,
                self.numeric_clip_value,
            )
        out[finite] = transformed[finite]
        return out


def hash_id_array(values: np.ndarray, field_key: str, num_buckets: int) -> np.ndarray:
    """Map positive raw ids to stable hash buckets in ``[1, num_buckets]``."""
    arr = np.asarray(values, dtype=np.int64)
    out = np.zeros(arr.shape, dtype=np.int64)
    valid = arr > 0
    flat = arr[valid].reshape(-1)
    if flat.size == 0:
        return out
    unique_ids, inverse = np.unique(flat, return_inverse=True)
    hashed_unique = np.empty(unique_ids.shape, dtype=np.int64)
    for i, raw_id in enumerate(unique_ids):
        hashed_unique[i] = stable_hash_bucket(field_key, int(raw_id), num_buckets) + 1
    out[valid] = hashed_unique[inverse].reshape(out[valid].shape)
    return out
