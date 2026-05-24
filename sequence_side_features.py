"""Sequence-derived dense feature builders.

The raw sequence tensors remain sparse model inputs.  This module only builds
small dense side features from the full raw history, so dataset.py can keep the
I/O and tensor assembly flow separate from feature engineering details.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa

try:
    import numpy.typing as npt
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


ITEM_SEQ_MATCH_DENSE_FID = 2000001
LONG_HISTORY_SUMMARY_DENSE_FID = 2000002
PROFILE_SEQ_CROSS_DENSE_FID = 2000003
SEQ_ACTIVITY_DENSE_FID = 2000004
LONG_HISTORY_V2_EXTRA_DIM = 8
LONG_HISTORY_V2_SHORT_WINDOW_COUNT = 2
LONG_HISTORY_V2_ANCHOR_COUNT = 5

SeqMatchPlan = Mapping[str, Tuple[Sequence[Tuple[int, int]], Optional[int]]]
SeqPlan = Mapping[str, Tuple[Sequence[Tuple[Any, ...]], Optional[int]]]


class ProfileSeqCrossPair(NamedTuple):
    user_fid: int
    domain: str
    seq_fid: int


class ProfileSeqCrossPlanEntry(NamedTuple):
    user_fid: int
    domain: str
    seq_fid: int
    user_col_idx: int
    seq_col_idx: int
    ts_col_idx: Optional[int]


PROFILE_SEQ_CROSS_MIN_PAIRS: Tuple[ProfileSeqCrossPair, ...] = (
    ProfileSeqCrossPair(66, "seq_b", 70),
    ProfileSeqCrossPair(15, "seq_a", 42),
    ProfileSeqCrossPair(66, "seq_c", 35),
    ProfileSeqCrossPair(65, "seq_c", 35),
    ProfileSeqCrossPair(66, "seq_c", 30),
    ProfileSeqCrossPair(15, "seq_b", 70),
)

PROFILE_SEQ_CROSS_AUDIT_PAIRS: Tuple[ProfileSeqCrossPair, ...] = (
    *PROFILE_SEQ_CROSS_MIN_PAIRS,
    ProfileSeqCrossPair(65, "seq_b", 70),
    ProfileSeqCrossPair(65, "seq_b", 77),
    ProfileSeqCrossPair(66, "seq_b", 71),
    ProfileSeqCrossPair(15, "seq_d", 18),
    ProfileSeqCrossPair(66, "seq_d", 18),
)

PROFILE_SEQ_CROSS_PRESETS: Dict[str, Tuple[ProfileSeqCrossPair, ...]] = {
    "min": PROFILE_SEQ_CROSS_MIN_PAIRS,
    "audit": PROFILE_SEQ_CROSS_AUDIT_PAIRS,
    "all": PROFILE_SEQ_CROSS_AUDIT_PAIRS,
}


def parse_positive_int_list(value: Any, default: Sequence[int]) -> List[int]:
    """Parse a comma/list config into sorted positive integers."""
    if value is None:
        return list(default)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return list(default)
        raw_values = [v.strip() for v in text.split(",") if v.strip()]
    elif isinstance(value, (int, np.integer)):
        raw_values = [value]
    else:
        raw_values = list(value)

    parsed: List[int] = []
    for raw in raw_values:
        try:
            parsed.append(int(raw))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Expected positive integer list, got {value!r}") from exc
    out = sorted({v for v in parsed if v > 0})
    return out or list(default)


def _window_counts_from_deltas(
    deltas: "npt.NDArray[np.int64]",
    windows: Sequence[int],
) -> Dict[int, int]:
    """Count ``delta <= window`` once for each unique window."""
    unique_windows = sorted({int(w) for w in windows if int(w) > 0})
    if not unique_windows:
        return {}
    if deltas.size <= 0:
        return {w: 0 for w in unique_windows}

    if deltas.size == 1 or bool(np.all(deltas[:-1] <= deltas[1:])):
        counts = np.searchsorted(
            deltas,
            np.asarray(unique_windows, dtype=deltas.dtype),
            side="right",
        )
    else:
        counts = np.asarray(
            [np.count_nonzero(deltas <= w) for w in unique_windows],
            dtype=np.int64,
        )
    return {w: int(c) for w, c in zip(unique_windows, counts)}


def normalize_seq_domain_name(value: Any) -> str:
    """Accept both schema names (seq_a) and official names (domain_a)."""
    domain = str(value).strip()
    if domain.startswith("domain_"):
        suffix = domain.split("_", 1)[1]
        if suffix:
            return f"seq_{suffix}"
    return domain


def _parse_fid_values(value: Any) -> List[int]:
    if isinstance(value, str):
        raw_values = [v.strip() for v in value.split(",") if v.strip()]
    elif isinstance(value, (int, np.integer)):
        raw_values = [value]
    else:
        raw_values = list(value)
    parsed: List[int] = []
    for raw in raw_values:
        try:
            fid = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sequence fid {raw!r}") from exc
        if fid > 0:
            parsed.append(fid)
    return sorted(set(parsed))


def _parse_single_fid_token(value: str, prefix: str) -> int:
    token = str(value).strip()
    if token.startswith(prefix):
        token = token[len(prefix):]
    try:
        fid = int(token)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid fid token {value!r}") from exc
    if fid <= 0:
        raise ValueError(f"Expected positive fid token, got {value!r}")
    return fid


def parse_seq_fid_list(value: Any) -> Dict[str, List[int]]:
    """Parse ``seq_a:38,39;domain_b:67`` style configs."""
    if value is None:
        return {}
    if isinstance(value, dict):
        out: Dict[str, List[int]] = {}
        for domain, raw_fids in value.items():
            fids = _parse_fid_values(raw_fids)
            if fids:
                out[normalize_seq_domain_name(domain)] = fids
        return out

    text = str(value).strip()
    if not text:
        return {}

    out: Dict[str, List[int]] = {}
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(
                "seq_match_fids must use 'domain:fids' chunks, "
                f"for example 'seq_a:38;seq_b:69'; got {chunk!r}")
        domain, raw_fids = chunk.split(":", 1)
        fids = _parse_fid_values(raw_fids)
        if fids:
            out[normalize_seq_domain_name(domain)] = fids
    return out


def parse_profile_seq_cross_pairs(value: Any) -> List[ProfileSeqCrossPair]:
    """Parse profile-sequence cross pairs.

    Accepted chunks:
      - ``66:seq_b:70``
      - ``user_int_feats_66=domain_b:70,71``
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: List[ProfileSeqCrossPair] = []
        for item in value:
            if isinstance(item, ProfileSeqCrossPair):
                out.append(item)
                continue
            if isinstance(item, (list, tuple)) and len(item) == 3:
                out.append(ProfileSeqCrossPair(
                    int(item[0]), normalize_seq_domain_name(item[1]), int(item[2])))
                continue
            raise ValueError(f"Invalid profile-seq cross pair {item!r}")
        return _dedupe_profile_seq_pairs(out)

    text = str(value).strip()
    if not text:
        return []

    pairs: List[ProfileSeqCrossPair] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            raw_user, raw_seq = chunk.split("=", 1)
            if ":" not in raw_seq:
                raise ValueError(
                    "profile_seq_cross_pairs chunks with '=' must use "
                    "'user_fid=domain:seq_fids', got "
                    f"{chunk!r}")
            raw_domain, raw_seq_fids = raw_seq.split(":", 1)
        else:
            parts = chunk.split(":")
            if len(parts) != 3:
                raise ValueError(
                    "profile_seq_cross_pairs must use 'user_fid:domain:seq_fids' "
                    f"or 'user_fid=domain:seq_fids', got {chunk!r}")
            raw_user, raw_domain, raw_seq_fids = parts

        user_fid = _parse_single_fid_token(raw_user, "user_int_feats_")
        domain = normalize_seq_domain_name(raw_domain)
        for seq_fid in _parse_fid_values(raw_seq_fids):
            pairs.append(ProfileSeqCrossPair(user_fid, domain, seq_fid))
    return _dedupe_profile_seq_pairs(pairs)


def _dedupe_profile_seq_pairs(
    pairs: Sequence[ProfileSeqCrossPair],
) -> List[ProfileSeqCrossPair]:
    seen = set()
    out: List[ProfileSeqCrossPair] = []
    for pair in pairs:
        key = (int(pair.user_fid), str(pair.domain), int(pair.seq_fid))
        if key in seen:
            continue
        seen.add(key)
        out.append(ProfileSeqCrossPair(*key))
    return out


def resolve_profile_seq_cross_pairs(
    *,
    preset: Any,
    pairs: Any,
) -> List[ProfileSeqCrossPair]:
    """Resolve explicit profile-sequence pairs or a curated local-audit preset."""
    explicit = parse_profile_seq_cross_pairs(pairs)
    if explicit:
        return explicit

    preset_name = str(preset or "min").strip().lower()
    if preset_name not in PROFILE_SEQ_CROSS_PRESETS:
        raise ValueError(
            f"Unknown profile_seq_cross_preset={preset!r}; "
            f"expected one of {sorted(PROFILE_SEQ_CROSS_PRESETS)}")
    return list(PROFILE_SEQ_CROSS_PRESETS[preset_name])


def _list_offsets_and_values(
    col: "pa.ListArray",
) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
    return (
        col.offsets.to_numpy().astype(np.int64, copy=False),
        col.values.to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
    )


def _safe_log_scale(value: np.ndarray, scale: float) -> np.ndarray:
    return (np.log1p(np.maximum(value, 0.0)) / float(scale)).astype(np.float32)


def _rowwise_mask_counts_from_offsets(
    mask: "npt.NDArray[np.bool_]",
    offsets: "npt.NDArray[np.int64]",
    batch_size: int,
) -> "npt.NDArray[np.float32]":
    """Count True values in each ListArray row using prefix sums."""
    B = int(batch_size)
    if B <= 0:
        return np.zeros(0, dtype=np.float32)
    mask_i64 = np.asarray(mask, dtype=np.int64)
    prefix = np.empty(mask_i64.size + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(mask_i64, out=prefix[1:])
    starts = offsets[:B].astype(np.int64, copy=False)
    ends = offsets[1:B + 1].astype(np.int64, copy=False)
    return (prefix[ends] - prefix[starts]).astype(np.float32, copy=False)


def _rowwise_nonzero_negative_ratios(
    offsets: "npt.NDArray[np.int64]",
    values: "npt.NDArray[np.int64]",
    batch_size: int,
) -> Tuple["npt.NDArray[np.float32]", "npt.NDArray[np.float32]"]:
    """Return per-row nonzero and negative ratios for one list column."""
    B = int(batch_size)
    lengths = np.maximum(
        offsets[1:B + 1].astype(np.int64, copy=False)
        - offsets[:B].astype(np.int64, copy=False),
        0,
    ).astype(np.float32, copy=False)
    nonzero_counts = _rowwise_mask_counts_from_offsets(values != 0, offsets, B)
    negative_counts = _rowwise_mask_counts_from_offsets(values < 0, offsets, B)
    nonzero_ratios = np.zeros(B, dtype=np.float32)
    negative_ratios = np.zeros(B, dtype=np.float32)
    np.divide(nonzero_counts, lengths, out=nonzero_ratios, where=lengths > 0)
    np.divide(negative_counts, lengths, out=negative_ratios, where=lengths > 0)
    return nonzero_ratios, negative_ratios


def build_seq_activity_dense(
    *,
    batch: "pa.RecordBatch",
    seq_domains: Sequence[str],
    seq_plan: SeqPlan,
    output_dim: int,
    batch_size: int,
    log_scale: float = 10.0,
) -> Tuple["npt.NDArray[np.float32]", str]:
    """Build per-domain raw-history length activity features."""
    B = int(batch_size)
    out = np.zeros((B, int(output_dim)), dtype=np.float32)
    if output_dim <= 0:
        return out, "seq_activity=disabled"

    scale = max(float(log_scale), 1e-6)
    debug_parts: List[str] = []
    for col, domain in enumerate(seq_domains[:int(output_dim)]):
        side_plan, ts_ci = seq_plan[domain]
        first_side_ci = next((int(p[0]) for p in side_plan if p[0] is not None), None)
        ref_ci = ts_ci if ts_ci is not None else first_side_ci
        if ref_ci is None:
            debug_parts.append(f"{domain}:missing_columns")
            continue
        ref_offsets, _ = _list_offsets_and_values(batch.column(ref_ci))
        raw_lengths = np.maximum(
            ref_offsets[1:B + 1] - ref_offsets[:B],
            0,
        ).astype(np.float32, copy=False)
        out[:, col] = _safe_log_scale(raw_lengths, scale)
        debug_parts.append(f"{domain}:avg_len={float(raw_lengths.mean()) if B > 0 else 0.0:.2f}")
    return out, "seq_activity " + " ".join(debug_parts)


def build_item_seq_match_dense(
    *,
    batch: "pa.RecordBatch",
    timestamps: "npt.NDArray[np.int64]",
    col_idx: Mapping[str, int],
    match_plan: SeqMatchPlan,
    match_domains: Sequence[str],
    output_dim: int,
    recent_windows: Sequence[int],
    batch_size: int,
) -> Tuple["npt.NDArray[np.float32]", str]:
    """Build exact item_id-vs-history match features."""
    B = int(batch_size)
    out = np.zeros((B, int(output_dim)), dtype=np.float32)
    if output_dim <= 0 or "item_id" not in col_idx:
        return out, "item_seq_match=disabled"

    raw_item_ids = (
        batch.column(col_idx["item_id"])
        .fill_null(0)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )

    domain_width = 5 + len(recent_windows)
    col = 0
    debug_parts: List[str] = []
    for domain in match_domains:
        plan = match_plan.get(domain)
        if not plan:
            debug_parts.append(f"{domain}:missing_columns")
            col += domain_width
            continue

        match_cols, ts_ci = plan
        match_arrays = [
            (*_list_offsets_and_values(batch.column(ci)), fid)
            for ci, fid in match_cols
            if ci is not None
        ]
        if not match_arrays:
            debug_parts.append(f"{domain}:missing_columns")
            col += domain_width
            continue

        base_offsets = match_arrays[0][0]
        raw_lengths = np.maximum(
            base_offsets[1:B + 1] - base_offsets[:B],
            0,
        ).astype(np.int64, copy=False)
        ts_offsets = ts_values = None
        if ts_ci is not None:
            ts_offsets, ts_values = _list_offsets_and_values(batch.column(ts_ci))

        sample_matches = 0
        total_matches = 0
        for row in range(B):
            raw_len = int(raw_lengths[row])
            if raw_len <= 0 or raw_item_ids[row] <= 0:
                continue
            positions = []
            for offsets, values, _fid in match_arrays:
                start = int(offsets[row])
                end = int(offsets[row + 1])
                if end <= start:
                    continue
                local = np.nonzero(values[start:end] == raw_item_ids[row])[0]
                if local.size:
                    positions.append(local.astype(np.int64, copy=False))
            if not positions:
                continue

            pos = np.unique(np.concatenate(positions))
            count = int(pos.size)
            sample_matches += 1
            total_matches += count
            newest = int(pos.min())
            oldest = int(pos.max())
            denom = float(max(raw_len - 1, 1))

            out[row, col] = 1.0
            out[row, col + 1] = np.log1p(float(count))
            for wi, window in enumerate(recent_windows):
                out[row, col + 2 + wi] = np.log1p(float(np.sum(pos < int(window))))
            pos_base = col + 2 + len(recent_windows)
            out[row, pos_base] = float(newest) / denom
            out[row, pos_base + 1] = float(oldest) / denom
            if ts_offsets is not None and ts_values is not None:
                ts_start = int(ts_offsets[row])
                ts_end = int(ts_offsets[row + 1])
                match_ts_idx = ts_start + pos
                match_ts_idx = match_ts_idx[match_ts_idx < ts_end]
                if match_ts_idx.size:
                    latest_match_ts = int(np.max(ts_values[match_ts_idx]))
                    delta = max(int(timestamps[row]) - latest_match_ts, 0)
                    out[row, pos_base + 2] = float(np.log1p(delta) / 20.0)

        debug_parts.append(
            f"{domain}:match_rate={sample_matches / max(B, 1):.4f},"
            f"avg_count={total_matches / max(sample_matches, 1):.3f}")
        col += domain_width
    return out, "item_seq_match " + " ".join(debug_parts)


def build_profile_seq_cross_dense(
    *,
    batch: "pa.RecordBatch",
    timestamps: "npt.NDArray[np.int64]",
    plan: Sequence[ProfileSeqCrossPlanEntry],
    aggregate_domains: Sequence[str],
    output_dim: int,
    recent_windows: Sequence[int],
    batch_size: int,
) -> Tuple["npt.NDArray[np.float32]", str]:
    """Build user-profile list vs full-history sequence overlap features."""
    B = int(batch_size)
    out = np.zeros((B, int(output_dim)), dtype=np.float32)
    if output_dim <= 0 or not plan:
        return out, "profile_seq_cross=disabled"

    pair_width = 6 + len(recent_windows)
    domain_width = 5
    aggregate_start = pair_width * len(plan)
    domain_to_idx = {domain: idx for idx, domain in enumerate(aggregate_domains)}
    domain_any = {
        domain: np.zeros(B, dtype=np.float32) for domain in aggregate_domains
    }
    domain_total = {
        domain: np.zeros(B, dtype=np.float32) for domain in aggregate_domains
    }
    domain_max_ratio = {
        domain: np.zeros(B, dtype=np.float32) for domain in aggregate_domains
    }
    domain_recent = {
        domain: np.zeros(B, dtype=np.float32) for domain in aggregate_domains
    }
    domain_pair_hits = {
        domain: np.zeros(B, dtype=np.float32) for domain in aggregate_domains
    }

    debug_parts: List[str] = []
    for pair_idx, entry in enumerate(plan):
        col = pair_idx * pair_width
        profile_offsets, profile_values = _list_offsets_and_values(
            batch.column(entry.user_col_idx))
        seq_offsets, seq_values = _list_offsets_and_values(
            batch.column(entry.seq_col_idx))
        ts_offsets = ts_values = None
        if entry.ts_col_idx is not None:
            ts_offsets, ts_values = _list_offsets_and_values(
                batch.column(entry.ts_col_idx))

        sample_matches = 0
        total_matches = 0
        for row in range(B):
            p_start = int(profile_offsets[row])
            p_end = int(profile_offsets[row + 1])
            s_start = int(seq_offsets[row])
            s_end = int(seq_offsets[row + 1])
            if p_end <= p_start or s_end <= s_start:
                continue

            profile_ids = np.unique(profile_values[p_start:p_end])
            profile_ids = profile_ids[profile_ids > 0]
            if profile_ids.size == 0:
                continue

            seq_slice = seq_values[s_start:s_end]
            valid_seq = seq_slice > 0
            if not np.any(valid_seq):
                continue
            match_mask = valid_seq & np.isin(
                seq_slice, profile_ids, assume_unique=False)
            if not np.any(match_mask):
                continue

            positions = np.nonzero(match_mask)[0]
            matched_ids = np.unique(seq_slice[positions])
            count = int(positions.size)
            sample_matches += 1
            total_matches += count
            newest = int(positions.min())
            denom = float(max(s_end - s_start - 1, 1))
            ratio = float(matched_ids.size) / float(max(profile_ids.size, 1))
            recent_small = 0.0

            out[row, col] = 1.0
            out[row, col + 1] = np.log1p(float(count))
            out[row, col + 2] = np.log1p(float(matched_ids.size))
            for wi, window in enumerate(recent_windows):
                recent = float(np.sum(positions < int(window)))
                out[row, col + 3 + wi] = np.log1p(recent)
                if wi == 0:
                    recent_small = recent
            pos_base = col + 3 + len(recent_windows)
            out[row, pos_base] = float(newest) / denom
            if ts_offsets is not None and ts_values is not None:
                ts_start = int(ts_offsets[row])
                ts_end = int(ts_offsets[row + 1])
                match_ts_idx = ts_start + positions
                match_ts_idx = match_ts_idx[match_ts_idx < ts_end]
                if match_ts_idx.size:
                    latest_match_ts = int(np.max(ts_values[match_ts_idx]))
                    delta = max(int(timestamps[row]) - latest_match_ts, 0)
                    out[row, pos_base + 1] = float(np.log1p(delta) / 20.0)
            out[row, pos_base + 2] = ratio

            domain = entry.domain
            if domain in domain_any:
                domain_any[domain][row] = 1.0
                domain_total[domain][row] += float(count)
                domain_max_ratio[domain][row] = max(
                    domain_max_ratio[domain][row], ratio)
                domain_recent[domain][row] = max(
                    domain_recent[domain][row], recent_small)
                domain_pair_hits[domain][row] += 1.0

        debug_parts.append(
            f"u{entry.user_fid}x{entry.domain}_{entry.seq_fid}:"
            f"match_rate={sample_matches / max(B, 1):.4f},"
            f"avg_count={total_matches / max(sample_matches, 1):.3f}")

    for domain in aggregate_domains:
        domain_idx = domain_to_idx[domain]
        col = aggregate_start + domain_idx * domain_width
        out[:, col] = domain_any[domain]
        out[:, col + 1] = np.log1p(domain_total[domain])
        out[:, col + 2] = domain_max_ratio[domain]
        out[:, col + 3] = np.log1p(domain_recent[domain])
        out[:, col + 4] = domain_pair_hits[domain] / float(
            max(sum(1 for p in plan if p.domain == domain), 1))

    return out, "profile_seq_cross " + " ".join(debug_parts)


def build_long_history_summary_dense(
    *,
    batch: "pa.RecordBatch",
    timestamps: "npt.NDArray[np.int64]",
    seq_domains: Sequence[str],
    seq_plan: SeqPlan,
    output_dim: int,
    windows: Sequence[int],
    batch_size: int,
    include_v2: bool = False,
    v2_windows: Optional[Sequence[int]] = None,
) -> Tuple["npt.NDArray[np.float32]", str]:
    """Build low-dimensional summaries from the full raw sequence history."""
    B = int(batch_size)
    out = np.zeros((B, int(output_dim)), dtype=np.float32)
    if output_dim <= 0:
        return out, "long_history_summary=disabled"

    v2_window_values = list(v2_windows or ())
    if include_v2 and len(v2_window_values) != LONG_HISTORY_V2_ANCHOR_COUNT:
        raise ValueError(
            "long_history_summary_v2 expects five v2 windows: "
            "short, medium, day, week, and long anchors")
    if include_v2:
        short_w, medium_w, day_w, week_w, long_w = [
            int(v) for v in v2_window_values
        ]
        count_windows = list(windows) + v2_window_values
    else:
        short_w = medium_w = day_w = week_w = long_w = 0
        count_windows = list(windows)

    base_domain_width = 8 + len(windows)
    domain_width = base_domain_width + (
        LONG_HISTORY_V2_EXTRA_DIM if include_v2 else 0)
    col = 0
    debug_parts: List[str] = []
    for domain in seq_domains:
        side_plan, ts_ci = seq_plan[domain]
        first_side_ci = next((int(p[0]) for p in side_plan if p[0] is not None), None)
        ref_ci = ts_ci if ts_ci is not None else first_side_ci
        if ref_ci is None:
            debug_parts.append(f"{domain}:missing_columns")
            col += domain_width
            continue

        ref_offsets, _ = _list_offsets_and_values(batch.column(ref_ci))
        raw_lengths = np.maximum(
            ref_offsets[1:B + 1] - ref_offsets[:B],
            0,
        ).astype(np.int64, copy=False)

        out[:, col] = (raw_lengths > 0).astype(np.float32)
        out[:, col + 1] = _safe_log_scale(raw_lengths.astype(np.float32), 10.0)
        has_seq_rate = float(np.mean(raw_lengths > 0)) if B > 0 else 0.0

        if ts_ci is not None:
            ts_offsets, ts_values = _list_offsets_and_values(batch.column(ts_ci))
            for row in range(B):
                raw_len = int(raw_lengths[row])
                if raw_len <= 0:
                    continue
                start = int(ts_offsets[row])
                end = int(ts_offsets[row + 1])
                if end <= start:
                    continue
                seq_ts = ts_values[start:end]
                latest_ts = int(np.max(seq_ts))
                oldest_ts = int(np.min(seq_ts))
                latest_delta = max(int(timestamps[row]) - latest_ts, 0)
                oldest_delta = max(int(timestamps[row]) - oldest_ts, 0)
                span = max(latest_ts - oldest_ts, 0)
                out[row, col + 2] = float(np.log1p(latest_delta) / 20.0)
                out[row, col + 3] = float(np.log1p(oldest_delta) / 20.0)
                out[row, col + 4] = float(np.log1p(span) / 20.0)
                deltas = np.maximum(int(timestamps[row]) - seq_ts, 0)
                count_by_window = _window_counts_from_deltas(
                    deltas,
                    count_windows,
                )
                for wi, window in enumerate(windows):
                    count = count_by_window.get(int(window), 0)
                    out[row, col + 5 + wi] = float(np.log1p(count) / 10.0)
                if include_v2:
                    cnt_short = count_by_window.get(short_w, 0)
                    cnt_medium = count_by_window.get(medium_w, 0)
                    cnt_day = count_by_window.get(day_w, 0)
                    cnt_week = count_by_window.get(week_w, 0)
                    cnt_long = count_by_window.get(long_w, 0)
                    v2_base = col + base_domain_width
                    out[row, v2_base] = float(np.log1p(cnt_short) / 10.0)
                    out[row, v2_base + 1] = float(np.log1p(cnt_medium) / 10.0)
                    if cnt_long > 0:
                        out[row, v2_base + 2] = min(
                            float(cnt_day) / float(cnt_long), 1.0)
                    out[row, v2_base + 3] = min(
                        float(cnt_week) / float(max(raw_len, 1)), 1.0)
                    if cnt_day > 0:
                        out[row, v2_base + 4] = min(
                            float(cnt_short) / float(cnt_day), 1.0)
                    if cnt_long > 0 and cnt_day > 0:
                        day_span = max(float(day_w), 1.0)
                        long_span = max(float(long_w), day_span)
                        burst = (float(cnt_day) / day_span) / max(
                            float(cnt_long) / long_span, 1e-6)
                        out[row, v2_base + 5] = min(
                            float(np.log1p(burst) / np.log1p(
                                max(long_span / day_span, 1.0))), 1.0)
                    if cnt_week > 0 and cnt_medium > 0:
                        medium_span = max(float(medium_w), 1.0)
                        week_span = max(float(week_w), medium_span)
                        burst = (float(cnt_medium) / medium_span) / max(
                            float(cnt_week) / week_span, 1e-6)
                        out[row, v2_base + 6] = min(
                            float(np.log1p(burst) / np.log1p(
                                max(week_span / medium_span, 1.0))), 1.0)
                    len_score = min(max(float(out[row, col + 1]), 0.0), 1.0)
                    latest_score = min(max(float(out[row, col + 2]), 0.0), 1.0)
                    out[row, v2_base + 7] = len_score * latest_score

        ratio_base = col + 5 + len(windows)
        nz_sum = np.zeros(B, dtype=np.float32)
        nz_max = np.zeros(B, dtype=np.float32)
        neg_sum = np.zeros(B, dtype=np.float32)
        used = 0
        for plan_entry in side_plan:
            ci = plan_entry[0]
            if ci is None:
                continue
            offsets, values = _list_offsets_and_values(batch.column(int(ci)))
            ratios, neg_ratios = _rowwise_nonzero_negative_ratios(
                offsets, values, B)
            nz_sum += ratios
            nz_max = np.maximum(nz_max, ratios)
            neg_sum += neg_ratios
            used += 1
        if used > 0:
            out[:, ratio_base] = nz_sum / float(used)
            out[:, ratio_base + 1] = nz_max
            out[:, ratio_base + 2] = neg_sum / float(used)

        debug_parts.append(f"{domain}:has_seq={has_seq_rate:.4f}")
        col += domain_width
    name = "long_history_summary_v2" if include_v2 else "long_history_summary"
    return out, name + " " + " ".join(debug_parts)
