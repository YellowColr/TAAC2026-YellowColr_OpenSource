"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

from sparse_frequency import (
    frequency_bucket_array,
    parse_freq_bucket_boundaries,
    sparse_policy_field_is_protected,
    stable_hash_bucket,
)
from feature_semantics import FeatureSemantics, hash_id_array
from data_split import (
    RowFilter,
    make_split_row_filter,
    row_filter_mask_from_batch,
    RowGroup,
    split_row_groups,
)
from sequence_sampling import (
    build_sequence_scatter_indices,
    normalize_seq_sampling_strategy,
)
from sequence_side_features import (
    ITEM_SEQ_MATCH_DENSE_FID,
    LONG_HISTORY_SUMMARY_DENSE_FID,
    LONG_HISTORY_V2_ANCHOR_COUNT,
    LONG_HISTORY_V2_EXTRA_DIM,
    LONG_HISTORY_V2_SHORT_WINDOW_COUNT,
    PROFILE_SEQ_CROSS_DENSE_FID,
    SEQ_ACTIVITY_DENSE_FID,
    ProfileSeqCrossPlanEntry,
    build_item_seq_match_dense,
    build_long_history_summary_dense,
    build_profile_seq_cross_dense,
    build_seq_activity_dense,
    normalize_seq_domain_name,
    parse_positive_int_list,
    parse_seq_fid_list,
    resolve_profile_seq_cross_pairs,
)
from synthetic_features import (
    ABS_TIME_USER_INT_FEATURES,
    abs_time_user_int_vocab_size,
    build_abs_time_user_int_matrix,
    is_abs_time_user_int_field,
    normalize_abs_time_timezone,
)

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1


class PCVRParquetDataset(IterableDataset):
    """PCVR dataset that reads raw multi-column Parquet directly.

    - int features: scalar or list (multi-hot); legacy mode maps values <= 0
      to padding, while semantic mode can keep missing, raw 0, and negative
      sentinel values in separate buckets.
    - dense features: ``list<float>``, variable-length padded up to ``max_dim``.
    - sequence features: ``list<int64>``, grouped by domain; includes side-info
      columns and an optional timestamp column (used for time-bucketing).
    - label: mapped from ``label_type == 2``.
    """

    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        row_groups: Optional[List[RowGroup]] = None,
        row_filter: Optional[RowFilter] = None,
        clip_vocab: bool = True,
        dense_stats_path: Optional[str] = None,
        dense_norm_type: str = 'none',
        seq_sampling_strategy: str = 'recent',
        seq_recent_len: int = 128,
        use_item_seq_match_feats: bool = False,
        seq_match_fids: Any = '',
        seq_match_recent_windows: Any = '50,200',
        use_long_history_summary: bool = False,
        use_long_history_summary_v2: bool = False,
        long_history_windows: Any = '86400,604800,2592000',
        long_history_v2_short_windows: Any = '3600,21600',
        use_seq_activity_feats: bool = False,
        seq_activity_log_scale: float = 10.0,
        use_profile_seq_cross_feats: bool = False,
        profile_seq_cross_preset: str = 'min',
        profile_seq_cross_pairs: Any = '',
        profile_seq_cross_recent_windows: Any = '16,64,256',
        use_abs_time_user_int_feats: bool = False,
        abs_time_timezone: str = 'utc',
        use_cont_time_feats: bool = False,
        rel_time_feat_dim: int = 4,
        use_din_item_id_target: bool = False,
        din_item_id_hash_buckets: int = 262144,
        is_training: bool = True,
        distributed_rank: int = 0,
        distributed_world_size: int = 1,
        shard_row_groups: bool = False,
        sparse_frequency_state: Optional[Dict[str, Any]] = None,
        sparse_policy: str = 'table_reset',
        use_lowfreq_dropout: bool = False,
        lowfreq_dropout_count1: float = 0.30,
        lowfreq_dropout_count5: float = 0.20,
        lowfreq_dropout_count20: float = 0.10,
        lowfreq_dropout_high: float = 0.02,
        use_freq_bucket_embedding: bool = False,
        freq_bucket_boundaries: Any = '1,5,20,100,1000',
        multi_value_pool: str = 'mean',
        lowfreq_remap: str = 'none',
        sparse_min_id_freq: int = 3,
        lowfreq_hash_buckets: int = 1024,
        feature_semantics: Optional[FeatureSemantics] = None,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            row_groups: explicit Row Groups to read. When provided, this takes
                precedence over ``row_group_range``.
            row_filter: optional sample-level filter applied inside every Row
                Group. ``time_tail`` uses it to keep train rows strictly before
                the validation timestamp cutoff while still reading mixed Row
                Groups.
            clip_vocab: if True, clip out-of-bound ids to 0; if False, raise.
            dense_stats_path: optional ``feature_stats.json`` used when
                ``dense_norm_type='robust_zscore'``.
            dense_norm_type: ``none`` or ``robust_zscore`` for user dense
                features.
            seq_sampling_strategy: sequence token selection mode. ``recent``
                keeps the newest ``max_len`` tokens; short-long modes preserve
                a recent prefix and sample older history.
            seq_recent_len: recent-prefix length for short-long sampling.
            use_item_seq_match_feats: append item-vs-history exact-match
                dense features as a synthetic user_dense fid.
            seq_match_fids: sequence id candidates, e.g.
                ``seq_a:38;seq_b:69;seq_c:29,47``.
            seq_match_recent_windows: recent-position windows for match counts.
            use_long_history_summary: append low-risk long-history summaries as
                a synthetic user_dense fid.
            use_long_history_summary_v2: append short-window, ratio, burst, and
                dormant features after the original long-history summary block.
            long_history_windows: time windows in seconds for history counts.
            long_history_v2_short_windows: two short v2 anchor windows in
                seconds. The remaining v2 anchors reuse long_history_windows.
            use_seq_activity_feats: append per-domain raw sequence lengths as a
                synthetic user_dense fid.
            seq_activity_log_scale: denominator for ``log1p(raw_len)``.
            use_profile_seq_cross_feats: append user-profile-list vs sequence
                side-info overlap features as a synthetic user_dense fid.
            profile_seq_cross_preset: curated pair set from the local audit.
            profile_seq_cross_pairs: optional explicit pair list, e.g.
                ``66:seq_b:70;15:seq_a:42``.
            profile_seq_cross_recent_windows: recent-position windows for
                profile-sequence overlap counts.
            use_abs_time_user_int_feats: append UTC hour/weekday categorical
                features derived from the sample ``timestamp`` column.
            abs_time_timezone: timezone for absolute-time features, ``utc`` or
                ``utc+8``.
            use_cont_time_feats: if True, return continuous relative-time
                features for every sequence domain.
            rel_time_feat_dim: number of relative-time channels to return.
            use_din_item_id_target: if True, emit a DIN-only hashed raw item_id
                tensor. This does not alter item_int schema or sparse sidecars.
            din_item_id_hash_buckets: number of hash buckets for the DIN-only
                item_id target feature.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
            distributed_rank: Process rank used for DDP Row Group sharding.
            distributed_world_size: Number of DDP processes.
            shard_row_groups: If True, keep only Row Groups assigned to this
                rank. Used for distributed training only; validation is left
                unsharded so rank 0 can evaluate on the full validation split.
        """
        super().__init__()

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.row_filter = dict(row_filter) if row_filter else None
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.clip_vocab = clip_vocab
        self.dense_stats_path = dense_stats_path
        self.dense_norm_type = dense_norm_type
        self.seq_sampling_strategy = normalize_seq_sampling_strategy(seq_sampling_strategy)
        self.seq_recent_len = max(0, int(seq_recent_len))
        self.use_item_seq_match_feats = bool(use_item_seq_match_feats)
        self.seq_match_fids_raw = seq_match_fids
        self.seq_match_recent_windows = parse_positive_int_list(
            seq_match_recent_windows, [50, 200])
        self.use_long_history_summary = bool(use_long_history_summary)
        self.use_long_history_summary_v2 = bool(use_long_history_summary_v2)
        if self.use_long_history_summary_v2 and not self.use_long_history_summary:
            raise ValueError(
                "use_long_history_summary_v2 requires use_long_history_summary")
        self.long_history_windows = parse_positive_int_list(
            long_history_windows, [86400, 604800, 2592000])
        self.long_history_v2_short_windows = parse_positive_int_list(
            long_history_v2_short_windows, [3600, 21600])
        self.long_history_v2_windows = (
            list(self.long_history_v2_short_windows)
            + list(self.long_history_windows)
        )
        if self.use_long_history_summary_v2:
            if len(self.long_history_windows) != (
                LONG_HISTORY_V2_ANCHOR_COUNT - LONG_HISTORY_V2_SHORT_WINDOW_COUNT
            ):
                raise ValueError(
                    "use_long_history_summary_v2 requires exactly three "
                    "long_history_windows values")
            if len(self.long_history_v2_short_windows) != LONG_HISTORY_V2_SHORT_WINDOW_COUNT:
                raise ValueError(
                    "use_long_history_summary_v2 requires exactly two "
                    "long_history_v2_short_windows values")
            if any(
                b <= a for a, b in zip(
                    self.long_history_v2_windows,
                    self.long_history_v2_windows[1:],
                )
            ):
                raise ValueError(
                    "long_history_v2_short_windows + long_history_windows must "
                    "be strictly increasing")
        self.use_seq_activity_feats = bool(use_seq_activity_feats)
        self.seq_activity_log_scale = max(1e-6, float(seq_activity_log_scale))
        self.use_profile_seq_cross_feats = bool(use_profile_seq_cross_feats)
        self.profile_seq_cross_preset = str(profile_seq_cross_preset or 'min')
        self.profile_seq_cross_pairs_raw = profile_seq_cross_pairs
        self.profile_seq_cross_recent_windows = parse_positive_int_list(
            profile_seq_cross_recent_windows, [16, 64, 256])
        self.use_abs_time_user_int_feats = bool(use_abs_time_user_int_feats)
        self.abs_time_timezone = normalize_abs_time_timezone(abs_time_timezone)
        self._logged_seq_side_features = False
        self.use_cont_time_feats = bool(use_cont_time_feats)
        self.rel_time_feat_dim = max(1, int(rel_time_feat_dim))
        self.use_din_item_id_target = bool(use_din_item_id_target)
        self.din_item_id_hash_buckets = max(1, int(din_item_id_hash_buckets))
        if self.dense_norm_type not in {'none', 'robust_zscore'}:
            raise ValueError(f"Unknown dense_norm_type: {dense_norm_type}")
        self.is_training = is_training
        self.sparse_frequency_state = sparse_frequency_state
        self.sparse_policy = sparse_policy
        self.use_lowfreq_dropout = bool(use_lowfreq_dropout)
        self.lowfreq_dropout_count1 = float(lowfreq_dropout_count1)
        self.lowfreq_dropout_count5 = float(lowfreq_dropout_count5)
        self.lowfreq_dropout_count20 = float(lowfreq_dropout_count20)
        self.lowfreq_dropout_high = float(lowfreq_dropout_high)
        self.use_freq_bucket_embedding = bool(use_freq_bucket_embedding)
        self.freq_bucket_boundaries = parse_freq_bucket_boundaries(freq_bucket_boundaries)
        self.multi_value_pool = str(multi_value_pool or 'mean')
        if self.multi_value_pool not in {'mean', 'freq_weighted'}:
            raise ValueError(f"Unknown multi_value_pool={multi_value_pool!r}")
        self.lowfreq_remap = str(lowfreq_remap or 'none').lower()
        if self.lowfreq_remap not in {'none', 'hash', 'oov'}:
            raise ValueError(f"Unknown lowfreq_remap={lowfreq_remap!r}")
        self.sparse_min_id_freq = max(1, int(sparse_min_id_freq))
        self.lowfreq_hash_buckets = max(1, int(lowfreq_hash_buckets))
        self.feature_semantics = feature_semantics or FeatureSemantics()
        self._sparse_counts: Dict[str, np.ndarray] = (
            sparse_frequency_state.get('counts', {}) if sparse_frequency_state else {}
        )
        self._sparse_manifest_fields: Dict[str, Dict[str, Any]] = (
            (sparse_frequency_state.get('manifest') or {}).get('fields', {})
            if sparse_frequency_state else {}
        )
        self._emit_sparse_freq = (
            self.use_lowfreq_dropout
            or self.use_freq_bucket_embedding
            or self.multi_value_pool == 'freq_weighted'
            or self.lowfreq_remap != 'none'
        )
        self._emit_sparse_bucket = self.use_freq_bucket_embedding
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups.
        self._rg_list = []
        for f in self._parquet_files:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows))

        if row_groups is not None:
            self._rg_list = list(row_groups)
        elif row_group_range is not None:
            start, end = row_group_range
            self._rg_list = self._rg_list[start:end]

        if shard_row_groups and distributed_world_size > 1:
            self._rg_list, shard_row_totals = self._balanced_row_group_shard(
                self._rg_list,
                rank=distributed_rank,
                world_size=distributed_world_size,
            )
            logging.info(
                f"Balanced Row Group shard: rank={distributed_rank}/"
                f"{distributed_world_size}, local_rgs={len(self._rg_list)}, "
                f"local_rows={sum(r[2] for r in self._rg_list)}, "
                f"all_rank_rows={shard_row_totals}")

        self.num_rows = sum(r[2] for r in self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})
        self._apply_sparse_frequency_vocab_overrides()
        self._load_dense_stats(
            dense_stats_path if self.dense_norm_type == 'robust_zscore' else None)

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        self._col_idx = {name: i for i, name in enumerate(schema_names)}
        if self.use_din_item_id_target and 'item_id' not in self._col_idx:
            raise ValueError(
                "--use_din_item_id_target requires raw item_id in the parquet schema")

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_din_item_id_hash = np.zeros(B, dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_user_dense_mask = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_item_dense = np.zeros((B, self.item_dense_schema.total_dim), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_rel_time = {}
        self._buf_seq_numeric = {}
        self._buf_seq_numeric_mask = {}
        self._buf_seq_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            if self.use_cont_time_feats:
                self._buf_seq_rel_time[domain] = np.zeros(
                    (B, max_len, self.rel_time_feat_dim), dtype=np.float32)
            n_numeric = len(self.seq_numeric_fids.get(domain, []))
            if n_numeric > 0:
                self._buf_seq_numeric[domain] = np.zeros(
                    (B, max_len, n_numeric), dtype=np.float32)
                self._buf_seq_numeric_mask[domain] = np.zeros(
                    (B, max_len, n_numeric), dtype=np.float32)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute int-column plans. ``vs`` is the raw schema vocab
        # bound used for OOB clipping; ``eff_vs`` may be larger when lowfreq
        # remap appends non-colliding hash/OOV rows.
        self._user_int_plan = []
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            field_key = f'user_int_feats_{fid}'
            ci = self._col_idx.get(field_key)
            eff_vs = self._effective_vocab_size(field_key, vs)
            self._user_int_plan.append((ci, dim, offset, vs, eff_vs, field_key))
            offset += dim
        self._abs_time_user_int_plan = []
        if self.use_abs_time_user_int_feats:
            for col_idx, (fid, raw_vs) in enumerate(ABS_TIME_USER_INT_FEATURES):
                dense_offset, _ = self.user_int_schema.get_offset_length(fid)
                field_key = f'user_int_feats_{fid}'
                self._abs_time_user_int_plan.append((
                    col_idx,
                    dense_offset,
                    int(raw_vs),
                    self._effective_vocab_size(field_key, raw_vs),
                    field_key,
                ))

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            field_key = f'item_int_feats_{fid}'
            ci = self._col_idx.get(field_key)
            eff_vs = self._effective_vocab_size(field_key, vs)
            self._item_int_plan.append((ci, dim, offset, vs, eff_vs, field_key))
            offset += dim
        self._item_id_hash_plan = None
        if self.feature_semantics.use_item_id_hash and 'item_id' in self._col_idx:
            self._item_id_hash_plan = (
                self._col_idx['item_id'],
                offset,
                self.feature_semantics.item_id_hash_buckets,
                f"item_int_feats_{self.feature_semantics.item_id_feature_id}",
            )

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx.get(f'user_dense_feats_{fid}')
            self._user_dense_plan.append((ci, dim, offset))
            offset += dim
        self._user_numeric_plan = []
        for fid in self._user_numeric_dense_fids:
            ci = self._col_idx.get(f'user_int_feats_{fid}')
            dense_offset, _ = self.user_dense_schema.get_offset_length(fid)
            if ci is not None:
                self._user_numeric_plan.append((ci, dense_offset, fid))

        self._item_numeric_plan = []
        for fid in self._item_numeric_dense_fids:
            ci = self._col_idx.get(f'item_int_feats_{fid}')
            dense_offset, _ = self.item_dense_schema.get_offset_length(fid)
            if ci is not None:
                self._item_numeric_plan.append((ci, dense_offset, fid))

        # Sequence column plan: {domain: ([(col_idx, feat_slot, raw_vs, eff_vs, field_key), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                field_key = f'{prefix}_{fid}'
                ci = self._col_idx.get(field_key)
                vs = self.seq_vocab_sizes[domain][fid]
                eff_vs = self._effective_vocab_size(field_key, vs)
                side_plan.append((ci, slot, vs, eff_vs, field_key))
            numeric_plan = []
            for slot, fid in enumerate(self.seq_numeric_fids.get(domain, [])):
                ci = self._col_idx.get(f'{prefix}_{fid}')
                if ci is not None:
                    numeric_plan.append((ci, slot, fid))
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)
            self._seq_numeric_plan[domain] = numeric_plan

        self._seq_match_plan: Dict[str, Tuple[List[Tuple[int, int]], Optional[int]]] = {}
        for domain, fids in self.seq_match_fids.items():
            prefix = self._seq_prefix[domain]
            match_cols: List[Tuple[int, int]] = []
            for fid in fids:
                ci = self._col_idx.get(f'{prefix}_{fid}')
                if ci is not None:
                    match_cols.append((ci, fid))
            ts_fid = self.ts_fids.get(domain)
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            if match_cols:
                self._seq_match_plan[domain] = (match_cols, ts_ci)

        self._profile_seq_cross_plan: List[ProfileSeqCrossPlanEntry] = []
        for pair in self.profile_seq_cross_pairs:
            prefix = self._seq_prefix[pair.domain]
            user_ci = self._col_idx.get(f'user_int_feats_{pair.user_fid}')
            seq_ci = self._col_idx.get(f'{prefix}_{pair.seq_fid}')
            ts_fid = self.ts_fids.get(pair.domain)
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            if user_ci is None or seq_ci is None:
                continue
            self._profile_seq_cross_plan.append(ProfileSeqCrossPlanEntry(
                int(pair.user_fid),
                pair.domain,
                int(pair.seq_fid),
                int(user_ci),
                int(seq_ci),
                int(ts_ci) if ts_ci is not None else None,
            ))

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}, "
            f"row_filter={self.row_filter}, "
            f"item_seq_match_dim={self.item_seq_match_dim}, "
            f"profile_seq_cross_dim={self.profile_seq_cross_dim}, "
            f"long_history_summary_dim={self.long_history_summary_dim}, "
            f"seq_activity_dim={self.seq_activity_dim}, "
            f"abs_time_user_int={self.use_abs_time_user_int_feats}, "
            f"din_item_id_target={self.use_din_item_id_target}")

    @staticmethod
    def _balanced_row_group_shard(
        rg_list: List[Tuple[str, int, int]],
        rank: int,
        world_size: int,
    ) -> Tuple[List[Tuple[str, int, int]], List[int]]:
        """Assign Row Groups to ranks by greedy row-count balancing.

        The returned shard preserves the original Row Group order within the
        rank, so reading remains deterministic after balancing.
        """
        if rank < 0 or rank >= world_size:
            raise ValueError(f"Invalid distributed_rank={rank} for world_size={world_size}")

        buckets: List[List[Tuple[int, Tuple[str, int, int]]]] = [
            [] for _ in range(world_size)
        ]
        row_totals = [0 for _ in range(world_size)]
        sorted_rgs = sorted(
            enumerate(rg_list),
            key=lambda x: (-int(x[1][2]), int(x[0])),
        )
        for original_idx, rg in sorted_rgs:
            target_rank = min(range(world_size), key=lambda r: (row_totals[r], r))
            buckets[target_rank].append((original_idx, rg))
            row_totals[target_rank] += int(rg[2])

        shard = [
            rg for _, rg in sorted(buckets[rank], key=lambda item: item[0])
        ]
        return shard, row_totals

    def _effective_vocab_size(self, field_key: str, raw_vocab_size: int) -> int:
        """Return the model vocab_size after optional lowfreq remap expansion."""
        abs_time_vocab = abs_time_user_int_vocab_size(field_key)
        if abs_time_vocab is not None:
            return int(abs_time_vocab)
        meta = self._sparse_manifest_fields.get(field_key)
        if not meta:
            if (
                self.feature_semantics.use_item_id_hash
                and field_key == f'item_int_feats_{self.feature_semantics.item_id_feature_id}'
            ):
                return int(raw_vocab_size)
            return self.feature_semantics.effective_sparse_vocab_size(raw_vocab_size)
        return int(meta.get('vocab_size', raw_vocab_size))

    def _original_num_embeddings(self, field_key: str, raw_vocab_size: int) -> int:
        meta = self._sparse_manifest_fields.get(field_key) or {}
        return int(meta.get('original_num_embeddings', int(raw_vocab_size) + 1))

    def _apply_sparse_frequency_vocab_overrides(self) -> None:
        """Expand dataset vocab metadata to match remap-expanded embeddings."""
        if not self._sparse_manifest_fields:
            return

        user_vocab: List[int] = []
        for fid, raw_vs, dim in self._user_int_cols:
            eff_vs = self._effective_vocab_size(f'user_int_feats_{fid}', raw_vs)
            user_vocab.extend([eff_vs] * int(dim))
        if self.use_abs_time_user_int_feats:
            for fid, raw_vs in ABS_TIME_USER_INT_FEATURES:
                eff_vs = self._effective_vocab_size(f'user_int_feats_{fid}', raw_vs)
                user_vocab.append(eff_vs)
        if user_vocab:
            self.user_int_vocab_sizes = user_vocab

        item_vocab: List[int] = []
        for fid, raw_vs, dim in self._item_int_cols:
            eff_vs = self._effective_vocab_size(f'item_int_feats_{fid}', raw_vs)
            item_vocab.extend([eff_vs] * int(dim))
        if self.feature_semantics.use_item_id_hash:
            item_vocab.append(self._effective_vocab_size(
                f'item_int_feats_{self.feature_semantics.item_id_feature_id}',
                self.feature_semantics.item_id_hash_buckets,
            ))
        if item_vocab:
            self.item_int_vocab_sizes = item_vocab

        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            self.seq_domain_vocab_sizes[domain] = [
                self._effective_vocab_size(
                    f'{prefix}_{fid}',
                    self.seq_vocab_sizes[domain][fid],
                )
                for fid in self.sideinfo_fids[domain]
            ]

    def _field_protected(self, field_key: str) -> bool:
        if is_abs_time_user_int_field(field_key):
            return True
        return sparse_policy_field_is_protected(
            self.sparse_frequency_state or {}, field_key)

    def _regular_sparse_mask(
        self,
        field_key: str,
        ids: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.bool_]":
        if (
            self.feature_semantics.use_item_id_hash
            and field_key == f'item_int_feats_{self.feature_semantics.item_id_feature_id}'
        ):
            return np.asarray(ids) > 0
        if is_abs_time_user_int_field(field_key):
            return np.asarray(ids) > 0
        return self.feature_semantics.regular_sparse_mask(ids)

    def _lookup_freq(
        self,
        field_key: str,
        ids: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        """Lookup train-split row frequencies, preserving input shape."""
        out = np.zeros(ids.shape, dtype=np.int64)
        counts = self._sparse_counts.get(field_key)
        if counts is None:
            return out
        arr = np.asarray(ids, dtype=np.int64)
        valid = (arr > 0) & (arr < int(counts.shape[0]))
        if valid.any():
            out[valid] = counts[arr[valid]].astype(np.int64, copy=False)
        return out

    def _dropout_prob_from_freq(
        self,
        freq: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.float32]":
        prob = np.zeros(freq.shape, dtype=np.float32)
        positive = freq > 0
        prob[(freq == 1)] = self.lowfreq_dropout_count1
        prob[(freq >= 2) & (freq <= 5)] = self.lowfreq_dropout_count5
        prob[(freq >= 6) & (freq <= 20)] = self.lowfreq_dropout_count20
        prob[(freq > 20)] = self.lowfreq_dropout_high
        prob[~positive] = 0.0
        return np.clip(prob, 0.0, 1.0)

    def _maybe_dropout_ids(
        self,
        field_key: str,
        ids: "npt.NDArray[np.int64]",
        freq: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.int64]":
        if (
            not self.is_training
            or not self.use_lowfreq_dropout
            or self._field_protected(field_key)
        ):
            return ids
        valid = self._regular_sparse_mask(field_key, ids)
        if not valid.any():
            return ids
        prob = self._dropout_prob_from_freq(freq)
        mask = (np.random.random(ids.shape) < prob) & valid
        if mask.any():
            ids = ids.copy()
            ids[mask] = 0
        return ids

    def _maybe_remap_lowfreq_ids(
        self,
        field_key: str,
        ids: "npt.NDArray[np.int64]",
        freq: "npt.NDArray[np.int64]",
        raw_vocab_size: int,
    ) -> "npt.NDArray[np.int64]":
        if self.lowfreq_remap == 'none' or self._field_protected(field_key):
            return ids
        valid_low = (
            self._regular_sparse_mask(field_key, ids)
            & (freq > 0)
            & (freq < self.sparse_min_id_freq)
        )
        if not valid_low.any():
            return ids
        out = ids.copy()
        base = self._original_num_embeddings(field_key, raw_vocab_size)
        if self.lowfreq_remap == 'oov':
            out[valid_low] = base
            return out

        raw_vals = ids[valid_low].reshape(-1)
        remapped = np.empty(raw_vals.shape, dtype=np.int64)
        for i, raw_id in enumerate(raw_vals):
            remapped[i] = base + stable_hash_bucket(
                field_key, int(raw_id), self.lowfreq_hash_buckets)
        out[valid_low] = remapped.reshape(out[valid_low].shape)
        return out

    def _prepare_sparse_ids(
        self,
        field_key: str,
        ids: "npt.NDArray[np.int64]",
        raw_vocab_size: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Return transformed ids plus aligned freq and bucket arrays."""
        if is_abs_time_user_int_field(field_key):
            empty = np.zeros(ids.shape, dtype=np.int64)
            return ids, empty, empty

        freq = self._lookup_freq(field_key, ids) if self._emit_sparse_freq else None
        if freq is None:
            empty = np.zeros(ids.shape, dtype=np.int64)
            return ids, empty, empty

        ids = self._maybe_dropout_ids(field_key, ids, freq)
        if self.lowfreq_remap != 'none':
            ids = self._maybe_remap_lowfreq_ids(field_key, ids, freq, raw_vocab_size)
        freq = np.where(ids > 0, freq, 0).astype(np.int64, copy=False)
        bucket = (
            frequency_bucket_array(freq, self.freq_bucket_boundaries)
            if self._emit_sparse_bucket
            else np.zeros(ids.shape, dtype=np.int64)
        )
        return ids, freq, bucket

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """Populate per-group schema information from ``schema_path``."""
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        self._raw_user_int_cols: List[List[int]] = raw['user_int']
        self._user_numeric_dense_fids = sorted(
            fid for fid, _, dim in self._raw_user_int_cols
            if int(dim) == 1 and self.feature_semantics.uses_user_numeric_dense(fid)
        )
        self._user_numeric_remove_fids = sorted(
            fid for fid, _, dim in self._raw_user_int_cols
            if int(dim) == 1 and self.feature_semantics.removes_user_numeric_sparse(fid)
        )
        self._user_int_cols: List[List[int]] = [
            item for item in self._raw_user_int_cols
            if int(item[0]) not in set(self._user_numeric_remove_fids)
        ]
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            eff_vs = self.feature_semantics.effective_sparse_vocab_size(vs)
            self.user_int_vocab_sizes.extend([eff_vs] * dim)
        if self.use_abs_time_user_int_feats:
            for fid, vs in ABS_TIME_USER_INT_FEATURES:
                self.user_int_schema.add(fid, 1)
                self.user_int_vocab_sizes.append(int(vs))

        # ---- item_int ----
        self._raw_item_int_cols: List[List[int]] = raw['item_int']
        self._item_numeric_dense_fids = sorted(
            fid for fid, _, dim in self._raw_item_int_cols
            if int(dim) == 1 and self.feature_semantics.uses_item_numeric_dense(fid)
        )
        self._item_numeric_remove_fids = sorted(
            fid for fid, _, dim in self._raw_item_int_cols
            if int(dim) == 1 and self.feature_semantics.removes_item_numeric_sparse(fid)
        )
        self._item_int_cols: List[List[int]] = [
            item for item in self._raw_item_int_cols
            if int(item[0]) not in set(self._item_numeric_remove_fids)
        ]
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            eff_vs = self.feature_semantics.effective_sparse_vocab_size(vs)
            self.item_int_vocab_sizes.extend([eff_vs] * dim)
        if self.feature_semantics.use_item_id_hash:
            self.item_int_schema.add(self.feature_semantics.item_id_feature_id, 1)
            self.item_int_vocab_sizes.append(self.feature_semantics.item_id_hash_buckets)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)
        for fid in self._user_numeric_dense_fids:
            # Two channels per numeric scalar: transformed value + presence bit.
            self.user_dense_schema.add(fid, 2)

        # ---- item_dense (normally empty; semantic numeric ints can append here) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()
        for fid in self._item_numeric_dense_fids:
            self.item_dense_schema.add(fid, 2)

        # ---- sequence domains ----
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self.seq_numeric_fids: Dict[str, List[int]] = {}
        self.seq_numeric_dims: Dict[str, int] = {}
        self._seq_numeric_plan: Dict[str, List[Tuple[int, int, int]]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            numeric_seq = [
                fid for fid in all_fids
                if fid != ts_fid and self.feature_semantics.is_seq_numeric(domain, fid)
            ]
            self.seq_numeric_fids[domain] = numeric_seq
            sideinfo = [fid for fid in all_fids if fid != ts_fid and fid not in set(numeric_seq)]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.feature_semantics.effective_sparse_vocab_size(
                    self.seq_vocab_sizes[domain][fid])
                for fid in sideinfo
            ]
            self.seq_numeric_dims[domain] = len(numeric_seq)

            # max_len: from seq_max_lens arg; unspecified domains fall back to 256.
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

        if self.feature_semantics.seq_numeric_mode == 'dense':
            requested = self.feature_semantics.seq_numeric_fids
            for req_domain, req_fids in sorted(requested.items()):
                req_fids = {int(fid) for fid in req_fids}
                if req_domain not in self.seq_domains:
                    logging.warning(
                        "Ignoring seq_numeric_fids for unknown domain %s. "
                        "Known domains are %s.",
                        req_domain,
                        ",".join(self.seq_domains),
                    )
                    continue

                known = set(self.seq_feature_ids[req_domain])
                applied = set(self.seq_numeric_fids.get(req_domain, []))
                skipped = sorted(req_fids - applied)
                if not skipped:
                    continue

                details = []
                ts_fid = self.ts_fids.get(req_domain)
                for fid in skipped:
                    if fid == ts_fid:
                        details.append(f"{fid}:timestamp")
                    elif fid not in known:
                        details.append(f"{fid}:missing_from_schema")
                    else:
                        details.append(f"{fid}:not_applied")
                logging.warning(
                    "Some seq_numeric_fids for %s were not applied: %s. "
                    "Sequence numeric domains/fids must use schema domain names "
                    "and non-timestamp side-info fids.",
                    req_domain,
                    ",".join(details),
                )

        self.seq_match_fids: Dict[str, List[int]] = {}
        self.seq_match_domains: List[str] = []
        self.item_seq_match_dim = 0
        if self.use_item_seq_match_feats:
            raw_match = parse_seq_fid_list(self.seq_match_fids_raw)
            for raw_domain, fids in sorted(raw_match.items()):
                domain = normalize_seq_domain_name(raw_domain)
                if domain not in self.seq_domains:
                    logging.warning(
                        "Ignoring item-seq match fids for unknown domain %s. "
                        "Known domains are %s.",
                        raw_domain,
                        ",".join(self.seq_domains),
                    )
                    continue
                ts_fid = self.ts_fids.get(domain)
                known = set(self.seq_feature_ids[domain])
                valid = sorted({
                    int(fid)
                    for fid in fids
                    if int(fid) in known and int(fid) != ts_fid
                })
                skipped = sorted(set(int(fid) for fid in fids) - set(valid))
                if skipped:
                    logging.warning(
                        "Some item-seq match fids for %s were skipped: %s",
                        domain,
                        ",".join(str(v) for v in skipped),
                    )
                if valid:
                    self.seq_match_fids[domain] = valid
            self.seq_match_domains = sorted(self.seq_match_fids.keys())
            if not self.seq_match_fids:
                raise ValueError(
                    "--use_item_seq_match_feats requires valid --seq_match_fids")
            self.item_seq_match_dim = len(self.seq_match_domains) * (
                5 + len(self.seq_match_recent_windows))
            self.user_dense_schema.add(
                ITEM_SEQ_MATCH_DENSE_FID,
                self.item_seq_match_dim,
            )

        self.profile_seq_cross_pairs = []
        self.profile_seq_cross_domains: List[str] = []
        self.profile_seq_cross_dim = 0
        if self.use_profile_seq_cross_feats:
            raw_pairs = resolve_profile_seq_cross_pairs(
                preset=self.profile_seq_cross_preset,
                pairs=self.profile_seq_cross_pairs_raw,
            )
            user_dims = {int(fid): int(dim) for fid, _vs, dim in self._user_int_cols}
            valid_pairs = []
            for pair in raw_pairs:
                domain = normalize_seq_domain_name(pair.domain)
                if int(pair.user_fid) not in user_dims:
                    logging.warning(
                        "Skipping profile-seq cross pair user_int_%s x %s_%s: "
                        "user field is missing from sparse schema.",
                        pair.user_fid,
                        domain,
                        pair.seq_fid,
                    )
                    continue
                if user_dims[int(pair.user_fid)] <= 1:
                    logging.warning(
                        "Skipping profile-seq cross pair user_int_%s x %s_%s: "
                        "profile side must be a multi-value user_int field.",
                        pair.user_fid,
                        domain,
                        pair.seq_fid,
                    )
                    continue
                if domain not in self.seq_domains:
                    logging.warning(
                        "Skipping profile-seq cross pair user_int_%s x %s_%s: "
                        "unknown sequence domain.",
                        pair.user_fid,
                        domain,
                        pair.seq_fid,
                    )
                    continue
                ts_fid = self.ts_fids.get(domain)
                if int(pair.seq_fid) == ts_fid or int(pair.seq_fid) not in set(self.seq_feature_ids[domain]):
                    logging.warning(
                        "Skipping profile-seq cross pair user_int_%s x %s_%s: "
                        "sequence fid is missing or is the timestamp channel.",
                        pair.user_fid,
                        domain,
                        pair.seq_fid,
                    )
                    continue
                valid_pairs.append(pair._replace(domain=domain))
            if not valid_pairs:
                raise ValueError(
                    "--use_profile_seq_cross_feats requires at least one valid pair")
            self.profile_seq_cross_pairs = valid_pairs
            self.profile_seq_cross_domains = sorted({p.domain for p in valid_pairs})
            self.profile_seq_cross_dim = (
                len(valid_pairs) * (6 + len(self.profile_seq_cross_recent_windows))
                + len(self.profile_seq_cross_domains) * 5
            )
            self.user_dense_schema.add(
                PROFILE_SEQ_CROSS_DENSE_FID,
                self.profile_seq_cross_dim,
            )

        self.long_history_summary_dim = 0
        if self.use_long_history_summary:
            domain_width = 8 + len(self.long_history_windows)
            if self.use_long_history_summary_v2:
                domain_width += LONG_HISTORY_V2_EXTRA_DIM
            self.long_history_summary_dim = len(self.seq_domains) * (
                domain_width)
            self.user_dense_schema.add(
                LONG_HISTORY_SUMMARY_DENSE_FID,
                self.long_history_summary_dim,
            )

        self.seq_activity_dim = 0
        if self.use_seq_activity_feats:
            self.seq_activity_dim = len(self.seq_domains)
            self.user_dense_schema.add(
                SEQ_ACTIVITY_DENSE_FID,
                self.seq_activity_dim,
            )

    def _load_dense_stats(self, dense_stats_path: Optional[str]) -> None:
        """Load optional per-fid user dense statistics for robust z-score."""
        dim = self.user_dense_schema.total_dim
        self._dense_clip_lo = np.full(dim, -np.inf, dtype=np.float32)
        self._dense_clip_hi = np.full(dim, np.inf, dtype=np.float32)
        self._dense_mean = np.zeros(dim, dtype=np.float32)
        self._dense_std = np.ones(dim, dtype=np.float32)
        self._has_dense_stats = False

        if not dense_stats_path:
            return
        if not os.path.exists(dense_stats_path):
            raise FileNotFoundError(f"dense_stats_path not found: {dense_stats_path}")

        def _stat_vector(value: Any, length: int, default: float) -> np.ndarray:
            if value is None:
                return np.full(length, default, dtype=np.float32)
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim == 0:
                return np.full(length, float(arr), dtype=np.float32)
            arr = arr.reshape(-1)
            if arr.size == length:
                return arr.astype(np.float32, copy=False)
            if arr.size == 1:
                return np.full(length, float(arr[0]), dtype=np.float32)
            out = np.full(length, default, dtype=np.float32)
            use_len = min(length, arr.size)
            out[:use_len] = arr[:use_len]
            return out

        with open(dense_stats_path, 'r', encoding='utf-8') as f:
            stats_raw = json.load(f)
        stats_by_fid = stats_raw.get('user_dense', stats_raw)

        loaded = 0
        for fid, offset, length in self.user_dense_schema.entries:
            stat = stats_by_fid.get(str(fid), stats_by_fid.get(fid))
            if not stat:
                continue
            p1 = _stat_vector(stat.get('p1'), length, -np.inf)
            p99 = _stat_vector(stat.get('p99'), length, np.inf)
            mean = _stat_vector(stat.get('mean', stat.get('p50')), length, 0.0)
            std = _stat_vector(stat.get('std'), length, 1.0)
            std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
            self._dense_clip_lo[offset:offset + length] = p1
            self._dense_clip_hi[offset:offset + length] = p99
            self._dense_mean[offset:offset + length] = mean
            self._dense_std[offset:offset + length] = std
            loaded += 1
        self._has_dense_stats = loaded > 0
        logging.info(
            "Loaded dense stats from %s for %d/%d user dense fids",
            dense_stats_path,
            loaded,
            len(self.user_dense_schema.entries),
        )

    def _apply_user_dense_norm(
        self,
        values: "npt.NDArray[np.float32]",
        valid_mask: "npt.NDArray[np.float32]",
    ) -> "npt.NDArray[np.float32]":
        """Apply robust z-score to present user dense values only."""
        if self.dense_norm_type != 'robust_zscore' or not self._has_dense_stats:
            return values
        clipped = np.clip(values, self._dense_clip_lo, self._dense_clip_hi)
        normed = (clipped - self._dense_mean) / self._dense_std
        normed = np.where(valid_mask > 0, normed, 0.0)
        return normed.astype(np.float32, copy=False)

    def _build_rel_time_feats(
        self,
        timestamps: "npt.NDArray[np.int64]",
        ts_padded: "npt.NDArray[np.int64]",
        lengths: "npt.NDArray[np.int64]",
    ) -> "npt.NDArray[np.float32]":
        """Build continuous relative-time channels aligned with seq tokens."""
        B, max_len = ts_padded.shape
        feats = np.zeros((B, max_len, self.rel_time_feat_dim), dtype=np.float32)
        raw_delta = timestamps.reshape(-1, 1) - ts_padded
        valid = ts_padded > 0
        delta = np.maximum(raw_delta, 0).astype(np.float32)
        max_delta = float(BUCKET_BOUNDARIES[-1])

        positions = np.arange(max_len, dtype=np.float32).reshape(1, -1)
        denom = np.maximum(lengths.astype(np.float32).reshape(-1, 1) - 1.0, 1.0)
        pos_from_end = (
            lengths.astype(np.float32).reshape(-1, 1) - 1.0 - positions
        ) / denom

        base = [
            np.log1p(delta) / np.log1p(max_delta),
            np.clip(delta, 0.0, max_delta) / max_delta,
            np.clip(pos_from_end, 0.0, 1.0),
            (raw_delta < 0).astype(np.float32),
        ]
        for i in range(min(self.rel_time_feat_dim, len(base))):
            feats[:, :, i] = np.where(valid, base[i], 0.0)
        return feats

    def _count_output_batches(
        self, rg_list: List[Tuple[str, int, int]]
    ) -> int:
        """Count batches produced by __iter__ for a specific Row Group list."""
        input_batch_rows: List[int] = []
        for _, _, n in rg_list:
            full_batches, remainder = divmod(n, self.batch_size)
            input_batch_rows.extend([self.batch_size] * full_batches)
            if remainder:
                input_batch_rows.append(remainder)

        if self.shuffle and self.buffer_batches > 1:
            total = 0
            for i in range(0, len(input_batch_rows), self.buffer_batches):
                rows = sum(input_batch_rows[i:i + self.buffer_batches])
                total += (rows + self.batch_size - 1) // self.batch_size
            return total

        return len(input_batch_rows)

    def __len__(self) -> int:
        # Match __iter__ exactly. Without shuffle buffering, PyArrow emits
        # ceil(row_group_rows / batch_size) batches per Row Group. With shuffle
        # buffering, those PyArrow batches are concatenated in buffer_batches
        # chunks and then re-sliced into batch_size outputs. DataLoader workers
        # each flush their own buffer, so account for the worker Row Group split
        # when the loader records its worker count on the dataset.
        num_workers = int(getattr(self, '_loader_num_workers', 0))
        if num_workers > 1:
            return sum(
                self._count_output_batches([
                    rg for i, rg in enumerate(self._rg_list)
                    if i % num_workers == worker_id
                ])
                for worker_id in range(num_workers)
            )
        return self._count_output_batches(self._rg_list)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        buffer: List[Dict[str, Any]] = []
        for file_path, rg_idx, _ in rg_list:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=self.batch_size, row_groups=[rg_idx]):
                batch = self._apply_row_filter(batch)
                if batch is None:
                    continue
                batch_dict = self._convert_batch(batch)
                if self.shuffle and self.buffer_batches > 1:
                    buffer.append(batch_dict)
                    if len(buffer) >= self.buffer_batches:
                        yield from self._flush_buffer(buffer)
                        buffer = []
                else:
                    yield batch_dict

        if buffer:
            yield from self._flush_buffer(buffer)

        del buffer
        gc.collect()

    def _apply_row_filter(
        self, batch: "pa.RecordBatch"
    ) -> Optional["pa.RecordBatch"]:
        if not self.row_filter:
            return batch
        mask = row_filter_mask_from_batch(batch, self.row_filter)
        if mask is None:
            return batch
        keep = int(mask.sum())
        if keep <= 0:
            return None
        if keep == batch.num_rows:
            return batch
        return batch.filter(pa.array(mask))

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks.
        """
        merged: Dict[str, torch.Tensor] = {}
        merged_dict_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
        merged_lists: Dict[str, List[Any]] = {}
        non_tensor_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = torch.cat([b[k] for b in buffer], dim=0)
            elif (
                isinstance(buffer[0][k], dict)
                and all(isinstance(v, torch.Tensor) for v in buffer[0][k].values())
            ):
                merged_dict_tensors[k] = {
                    sub_k: torch.cat([b[k][sub_k] for b in buffer], dim=0)
                    for sub_k in buffer[0][k].keys()
                }
            elif k == 'user_id' and isinstance(buffer[0][k], list):
                merged_lists[k] = [
                    item for b in buffer for item in b[k]
                ]
            else:
                non_tensor_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        for i in range(0, total_rows, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            batch_idx = rand_idx[i:end]
            batch: Dict[str, Any] = {k: v[batch_idx] for k, v in merged.items()}
            for k, values in merged_dict_tensors.items():
                batch[k] = {sub_k: sub_v[batch_idx] for sub_k, sub_v in values.items()}
            for k, values in merged_lists.items():
                batch[k] = [values[int(j)] for j in batch_idx]
            batch.update(non_tensor_keys)
            yield batch
        del merged
        del merged_dict_tensors
        del merged_lists
        buffer.clear()

    # ---- Helpers ----

    @staticmethod
    def _varlen_scatter_indices(
        offsets: "npt.NDArray[np.int64]",
        max_len: int,
        B: int,
        strategy: str = 'recent',
        recent_len: int = 128,
    ) -> Tuple["npt.NDArray[np.int64]", Optional[Tuple[
        "npt.NDArray[np.int64]",
        "npt.NDArray[np.int64]",
        "npt.NDArray[np.int64]",
    ]]]:
        """Build vectorized scatter indices for a ListArray padding operation.

        Returns ``(use_lengths, indices)``. ``indices`` is ``None`` when every
        row is empty; otherwise it contains ``(row_idx, col_idx, src_idx)`` so
        callers can fill ``padded[row_idx, col_idx] = values[src_idx]``.
        """
        return build_sequence_scatter_indices(
            offsets,
            max_len=max_len,
            batch_size=B,
            strategy=strategy,
            recent_len=recent_len,
        )

    @classmethod
    def _fill_varlen_int_padded(
        cls,
        offsets: "npt.NDArray[np.int64]",
        values: "npt.NDArray[np.int64]",
        out: "npt.NDArray[np.int64]",
        max_len: int,
        B: int,
        scatter_plan: Optional[Tuple[
            "npt.NDArray[np.int64]",
            Optional[Tuple[
                "npt.NDArray[np.int64]",
                "npt.NDArray[np.int64]",
                "npt.NDArray[np.int64]",
            ]],
        ]] = None,
        strategy: str = 'recent',
        recent_len: int = 128,
    ) -> "npt.NDArray[np.int64]":
        """Vectorized fill of an integer ListArray into an existing 2D buffer."""
        if scatter_plan is None:
            use_lengths, scatter = cls._varlen_scatter_indices(
                offsets,
                max_len,
                B,
                strategy=strategy,
                recent_len=recent_len,
            )
        else:
            use_lengths, scatter = scatter_plan
        if scatter is not None:
            row_idx, col_idx, src_idx = scatter
            out[row_idx, col_idx] = values[src_idx]
        return use_lengths

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> "npt.NDArray[np.bool_]":
        """Record out-of-bound indices and (optionally) clip them to 0,
        without printing to the console.
        """
        oob_mask = arr >= vocab_size
        if not oob_mask.any():
            return oob_mask
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")
        return oob_mask

    @staticmethod
    def _present_mask_from_lengths(
        lengths: "npt.NDArray[np.int64]",
        max_len: int,
    ) -> "npt.NDArray[np.bool_]":
        positions = np.arange(max_len, dtype=np.int64).reshape(1, -1)
        return positions < lengths.astype(np.int64).reshape(-1, 1)

    def _encode_sparse_values(
        self,
        values: "npt.NDArray[np.int64]",
        raw_vocab_size: int,
        present_mask: Optional["npt.NDArray[np.bool_]"] = None,
        missing_mask: Optional["npt.NDArray[np.bool_]"] = None,
    ) -> "npt.NDArray[np.int64]":
        return self.feature_semantics.encode_sparse_array(
            values,
            raw_vocab_size=raw_vocab_size,
            present_mask=present_mask,
            missing_mask=missing_mask,
        )

    def _numeric_pair_from_scalar(
        self,
        col: "pa.Array",
    ) -> Tuple["npt.NDArray[np.float32]", "npt.NDArray[np.float32]"]:
        missing = col.is_null().to_numpy(zero_copy_only=False).astype(bool)
        raw = (
            col.fill_null(0)
            .to_numpy(zero_copy_only=False)
            .astype(np.float32, copy=False)
        )
        present = ~missing
        value = self.feature_semantics.transform_numeric_array(raw, present)
        return value.astype(np.float32, copy=False), present.astype(np.float32)

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Raw values are preserved in filled positions. Padding positions remain
        0; callers apply the configured sparse value encoding after building a
        present-position mask from ``lengths``.

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_len), dtype=np.int64)
        lengths = self._fill_varlen_int_padded(
            offsets, values, padded, max_len, B)

        return padded, lengths

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.float32]", "npt.NDArray[np.float32]"]:
        """Pad a ``ListArray<float>`` and return ``(values, valid_mask)``.

        ``valid_mask`` is 1 for finite source values that were present in the
        original list and 0 for padding / missing / non-finite values.
        """
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded = np.zeros((B, max_dim), dtype=np.float32)
        valid_mask = np.zeros((B, max_dim), dtype=np.float32)

        _, scatter = self._varlen_scatter_indices(offsets, max_dim, B)
        if scatter is not None:
            row_idx, col_idx, src_idx = scatter
            raw_values = values[src_idx].astype(np.float32, copy=False)
            finite = np.isfinite(raw_values)
            padded[row_idx, col_idx] = np.where(finite, raw_values, 0.0)
            valid_mask[row_idx, col_idx] = finite.astype(np.float32)

        return padded, valid_mask

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """Convert an Arrow RecordBatch into a training-ready dict of tensors."""
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(np.int64)
        if self.is_training:
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)
        user_ids = batch.column(self._col_idx['user_id']).to_pylist()

        # ---- user_int: write into pre-allocated buffer ----
        # Note: null -> 0 (via fill_null), -1 -> 0 (via arr<=0); missing values
        # are treated the same as padding. Features with vs==0 have no vocab
        # information and are forced to 0 on the dataset side so that the
        # model's 1-slot Embedding (created for vs=0) is never indexed out of
        # range.
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        user_int_freq = (
            np.zeros_like(user_int, dtype=np.int64) if self._emit_sparse_freq else None
        )
        user_int_bucket = (
            np.zeros_like(user_int, dtype=np.int64) if self._emit_sparse_bucket else None
        )
        for ci, dim, offset, raw_vs, eff_vs, field_key in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                missing = col.is_null().to_numpy(zero_copy_only=False).astype(bool)
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                present = np.ones(arr.shape, dtype=bool)
                if raw_vs > 0:
                    oob = self._record_oob('user_int', ci, arr, raw_vs)
                    present = present & ~oob
                else:
                    arr[:] = 0
                    present[:] = False
                arr = self._encode_sparse_values(
                    arr, raw_vs, present_mask=present, missing_mask=missing)
                arr, freq, bucket = self._prepare_sparse_ids(field_key, arr, eff_vs)
                user_int[:, offset] = arr
                if user_int_freq is not None:
                    user_int_freq[:, offset] = freq
                if user_int_bucket is not None:
                    user_int_bucket[:, offset] = bucket
            else:
                padded, lengths = self._pad_varlen_int_column(col, dim, B)
                present = self._present_mask_from_lengths(lengths, dim)
                if raw_vs > 0:
                    oob = self._record_oob('user_int', ci, padded, raw_vs)
                    present = present & ~oob
                else:
                    padded[:] = 0
                    present[:] = False
                padded = self._encode_sparse_values(
                    padded, raw_vs, present_mask=present)
                padded, freq, bucket = self._prepare_sparse_ids(
                    field_key, padded, eff_vs)
                user_int[:, offset:offset + dim] = padded
                if user_int_freq is not None:
                    user_int_freq[:, offset:offset + dim] = freq
                if user_int_bucket is not None:
                    user_int_bucket[:, offset:offset + dim] = bucket

        if self._abs_time_user_int_plan:
            abs_time = build_abs_time_user_int_matrix(
                timestamps,
                timezone=self.abs_time_timezone,
            )
            for col_idx, offset, raw_vs, eff_vs, field_key in self._abs_time_user_int_plan:
                ids = abs_time[:, col_idx]
                ids, freq, bucket = self._prepare_sparse_ids(field_key, ids, eff_vs)
                user_int[:, offset] = ids
                if user_int_freq is not None:
                    user_int_freq[:, offset] = freq
                if user_int_bucket is not None:
                    user_int_bucket[:, offset] = bucket

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        item_int_freq = (
            np.zeros_like(item_int, dtype=np.int64) if self._emit_sparse_freq else None
        )
        item_int_bucket = (
            np.zeros_like(item_int, dtype=np.int64) if self._emit_sparse_bucket else None
        )
        for ci, dim, offset, raw_vs, eff_vs, field_key in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                missing = col.is_null().to_numpy(zero_copy_only=False).astype(bool)
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                present = np.ones(arr.shape, dtype=bool)
                if raw_vs > 0:
                    oob = self._record_oob('item_int', ci, arr, raw_vs)
                    present = present & ~oob
                else:
                    arr[:] = 0
                    present[:] = False
                arr = self._encode_sparse_values(
                    arr, raw_vs, present_mask=present, missing_mask=missing)
                arr, freq, bucket = self._prepare_sparse_ids(field_key, arr, eff_vs)
                item_int[:, offset] = arr
                if item_int_freq is not None:
                    item_int_freq[:, offset] = freq
                if item_int_bucket is not None:
                    item_int_bucket[:, offset] = bucket
            else:
                padded, lengths = self._pad_varlen_int_column(col, dim, B)
                present = self._present_mask_from_lengths(lengths, dim)
                if raw_vs > 0:
                    oob = self._record_oob('item_int', ci, padded, raw_vs)
                    present = present & ~oob
                else:
                    padded[:] = 0
                    present[:] = False
                padded = self._encode_sparse_values(
                    padded, raw_vs, present_mask=present)
                padded, freq, bucket = self._prepare_sparse_ids(
                    field_key, padded, eff_vs)
                item_int[:, offset:offset + dim] = padded
                if item_int_freq is not None:
                    item_int_freq[:, offset:offset + dim] = freq
                if item_int_bucket is not None:
                    item_int_bucket[:, offset:offset + dim] = bucket

        if self._item_id_hash_plan is not None:
            ci, offset, num_buckets, field_key = self._item_id_hash_plan
            raw_item_ids = (
                batch.column(ci)
                .fill_null(0)
                .to_numpy(zero_copy_only=False)
                .astype(np.int64, copy=False)
            )
            hashed = hash_id_array(raw_item_ids, 'item_id', num_buckets)
            hashed, freq, bucket = self._prepare_sparse_ids(
                field_key, hashed, num_buckets)
            item_int[:, offset] = hashed
            if item_int_freq is not None:
                item_int_freq[:, offset] = freq
            if item_int_bucket is not None:
                item_int_bucket[:, offset] = bucket

        din_item_id_hash = None
        if self.use_din_item_id_target:
            raw_item_ids = (
                batch.column(self._col_idx['item_id'])
                .fill_null(0)
                .to_numpy(zero_copy_only=False)
                .astype(np.int64, copy=False)
            )
            din_item_id_hash = self._buf_din_item_id_hash[:B]
            din_item_id_hash[:] = hash_id_array(
                raw_item_ids,
                'din_item_id',
                self.din_item_id_hash_buckets,
            )

        # ---- user_dense ----
        user_dense = self._buf_user_dense[:B]
        user_dense_mask = self._buf_user_dense_mask[:B]
        user_dense[:] = 0
        user_dense_mask[:] = 0
        for ci, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            padded, valid_mask = self._pad_varlen_float_column(col, dim, B)
            user_dense[:, offset:offset + dim] = padded
            user_dense_mask[:, offset:offset + dim] = valid_mask
        for ci, offset, _fid in self._user_numeric_plan:
            value, present = self._numeric_pair_from_scalar(batch.column(ci))
            user_dense[:, offset] = value
            user_dense[:, offset + 1] = present
            user_dense_mask[:, offset:offset + 2] = present.reshape(-1, 1)
        seq_side_debug = []
        if self.use_item_seq_match_feats:
            offset, dim = self.user_dense_schema.get_offset_length(
                ITEM_SEQ_MATCH_DENSE_FID)
            feats, debug = build_item_seq_match_dense(
                batch=batch,
                timestamps=timestamps,
                col_idx=self._col_idx,
                match_plan=self._seq_match_plan,
                match_domains=self.seq_match_domains,
                output_dim=self.item_seq_match_dim,
                recent_windows=self.seq_match_recent_windows,
                batch_size=B,
            )
            user_dense[:, offset:offset + dim] = feats
            user_dense_mask[:, offset:offset + dim] = 1.0
            seq_side_debug.append(debug)
        if self.use_profile_seq_cross_feats:
            offset, dim = self.user_dense_schema.get_offset_length(
                PROFILE_SEQ_CROSS_DENSE_FID)
            feats, debug = build_profile_seq_cross_dense(
                batch=batch,
                timestamps=timestamps,
                plan=self._profile_seq_cross_plan,
                aggregate_domains=self.profile_seq_cross_domains,
                output_dim=self.profile_seq_cross_dim,
                recent_windows=self.profile_seq_cross_recent_windows,
                batch_size=B,
            )
            user_dense[:, offset:offset + dim] = feats
            user_dense_mask[:, offset:offset + dim] = 1.0
            seq_side_debug.append(debug)
        if self.use_long_history_summary:
            offset, dim = self.user_dense_schema.get_offset_length(
                LONG_HISTORY_SUMMARY_DENSE_FID)
            feats, debug = build_long_history_summary_dense(
                batch=batch,
                timestamps=timestamps,
                seq_domains=self.seq_domains,
                seq_plan=self._seq_plan,
                output_dim=self.long_history_summary_dim,
                windows=self.long_history_windows,
                batch_size=B,
                include_v2=self.use_long_history_summary_v2,
                v2_windows=self.long_history_v2_windows,
            )
            user_dense[:, offset:offset + dim] = feats
            user_dense_mask[:, offset:offset + dim] = 1.0
            seq_side_debug.append(debug)
        if self.use_seq_activity_feats:
            offset, dim = self.user_dense_schema.get_offset_length(
                SEQ_ACTIVITY_DENSE_FID)
            feats, debug = build_seq_activity_dense(
                batch=batch,
                seq_domains=self.seq_domains,
                seq_plan=self._seq_plan,
                output_dim=self.seq_activity_dim,
                batch_size=B,
                log_scale=self.seq_activity_log_scale,
            )
            user_dense[:, offset:offset + dim] = feats
            user_dense_mask[:, offset:offset + dim] = 1.0
            seq_side_debug.append(debug)
        if seq_side_debug and not self._logged_seq_side_features:
            logging.info("Sequence side dense first batch: %s", " | ".join(seq_side_debug))
            self._logged_seq_side_features = True
        user_dense[:] = self._apply_user_dense_norm(user_dense, user_dense_mask)

        item_dense = self._buf_item_dense[:B]
        item_dense[:] = 0.0
        for ci, offset, _fid in self._item_numeric_plan:
            value, present = self._numeric_pair_from_scalar(batch.column(ci))
            item_dense[:, offset] = value
            item_dense[:, offset + 1] = present

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'user_dense_valid_mask': torch.from_numpy(user_dense_mask.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.from_numpy(item_dense.copy()),
            'label': torch.from_numpy(labels),
            'timestamp': torch.from_numpy(timestamps),
            'user_id': user_ids,
            '_seq_domains': self.seq_domains,
        }
        if din_item_id_hash is not None:
            result['din_item_id_hash'] = torch.from_numpy(din_item_id_hash.copy())
        if user_int_freq is not None:
            result['user_int_freq'] = torch.from_numpy(user_int_freq.copy())
        if item_int_freq is not None:
            result['item_int_freq'] = torch.from_numpy(item_int_freq.copy())
        if user_int_bucket is not None:
            result['user_int_freq_bucket'] = torch.from_numpy(user_int_bucket.copy())
        if item_int_bucket is not None:
            result['item_int_freq_bucket'] = torch.from_numpy(item_int_bucket.copy())

        # ---- Sequence features: fused padding directly into the 3D buffer ----
        seq_freq_by_domain: Dict[str, torch.Tensor] = {}
        seq_freq_bucket_by_domain: Dict[str, torch.Tensor] = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # Write directly into the pre-allocated 3D buffer.
            out = self._buf_seq[domain][:B]
            out[:] = 0
            out_freq = (
                np.zeros_like(out, dtype=np.int64) if self._emit_sparse_freq else None
            )
            out_bucket = (
                np.zeros_like(out, dtype=np.int64) if self._emit_sparse_bucket else None
            )
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # Fused path: first collect (offsets, values, vocab_size, col_idx)
            # for every side-info column, then fill the buffer in a single pass.
            col_data = []
            for ci, slot, raw_vs, eff_vs, field_key in side_plan:
                col = batch.column(ci)
                col_data.append((
                    col.offsets.to_numpy(),
                    col.values.to_numpy(),
                    raw_vs,
                    eff_vs,
                    ci,
                    field_key,
                ))

            seq_scatter_plan = None
            if col_data:
                base_offsets = col_data[0][0]
                seq_scatter_plan = self._varlen_scatter_indices(
                    base_offsets,
                    max_len,
                    B,
                    strategy=self.seq_sampling_strategy,
                    recent_len=self.seq_recent_len,
                )
                lengths[:] = seq_scatter_plan[0]

            for c, (offs, vals, raw_vs, eff_vs, ci, field_key) in enumerate(col_data):
                use_lengths = self._fill_varlen_int_padded(
                    offs, vals, out[:, c, :], max_len, B,
                    scatter_plan=seq_scatter_plan,
                    strategy=self.seq_sampling_strategy,
                    recent_len=self.seq_recent_len)
                if seq_scatter_plan is None:
                    np.maximum(lengths, use_lengths, out=lengths)

            # Check out-of-bound values per feature's vocab_size.
            # vs==0 means no vocab info; force the whole slice to 0 so that
            # the model's 1-slot Embedding is never indexed out of range.
            base_present = self._present_mask_from_lengths(lengths, max_len)
            for c, (_, _, raw_vs, eff_vs, ci, field_key) in enumerate(col_data):
                slice_c = out[:, c, :]
                if raw_vs > 0:
                    oob = self._record_oob(f'seq_{domain}', ci, slice_c, raw_vs)
                    present = base_present & ~oob
                else:
                    slice_c[:] = 0
                    present = np.zeros_like(base_present, dtype=bool)
                slice_c = self._encode_sparse_values(
                    slice_c, raw_vs, present_mask=present)
                slice_c, freq, bucket = self._prepare_sparse_ids(
                    field_key, slice_c, eff_vs)
                out[:, c, :] = slice_c
                if out_freq is not None:
                    out_freq[:, c, :] = freq
                if out_bucket is not None:
                    out_bucket[:, c, :] = bucket

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())
            if out_freq is not None:
                seq_freq_by_domain[domain] = torch.from_numpy(out_freq.copy())
                result[f'{domain}_freq'] = seq_freq_by_domain[domain]
            if out_bucket is not None:
                seq_freq_bucket_by_domain[domain] = torch.from_numpy(out_bucket.copy())
                result[f'{domain}_freq_bucket'] = seq_freq_bucket_by_domain[domain]

            if domain in self._buf_seq_numeric:
                numeric = self._buf_seq_numeric[domain][:B]
                numeric_mask = self._buf_seq_numeric_mask[domain][:B]
                numeric[:] = 0.0
                numeric_mask[:] = 0.0
                for ci, slot, _fid in self._seq_numeric_plan.get(domain, []):
                    col = batch.column(ci)
                    raw = np.zeros((B, max_len), dtype=np.int64)
                    if seq_scatter_plan is None:
                        seq_scatter_plan = self._varlen_scatter_indices(
                            col.offsets.to_numpy(),
                            max_len,
                            B,
                            strategy=self.seq_sampling_strategy,
                            recent_len=self.seq_recent_len,
                        )
                        lengths[:] = seq_scatter_plan[0]
                    use_lengths = self._fill_varlen_int_padded(
                        col.offsets.to_numpy(),
                        col.values.to_numpy(),
                        raw,
                        max_len,
                        B,
                        scatter_plan=seq_scatter_plan,
                        strategy=self.seq_sampling_strategy,
                        recent_len=self.seq_recent_len,
                    )
                    if int(lengths.max(initial=0)) == 0:
                        lengths[:] = use_lengths
                    present = self._present_mask_from_lengths(use_lengths, max_len)
                    numeric[:, :, slot] = self.feature_semantics.transform_numeric_array(
                        raw.astype(np.float32, copy=False),
                        present,
                    )
                    numeric_mask[:, :, slot] = present.astype(np.float32)
                result[f'{domain}_numeric_feats'] = torch.from_numpy(numeric.copy())
                result[f'{domain}_numeric_mask'] = torch.from_numpy(numeric_mask.copy())

            # Time bucketing.
            time_bucket = self._buf_seq_tb[domain][:B]
            time_bucket[:] = 0
            ts_padded = np.zeros((B, max_len), dtype=np.int64)
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_offs = ts_col.offsets.to_numpy()
                ts_vals = ts_col.values.to_numpy()
                # Pad timestamps into shape (B, max_len).
                if seq_scatter_plan is None:
                    seq_scatter_plan = self._varlen_scatter_indices(
                        ts_offs,
                        max_len,
                        B,
                        strategy=self.seq_sampling_strategy,
                        recent_len=self.seq_recent_len,
                    )
                    lengths[:] = seq_scatter_plan[0]
                self._fill_varlen_int_padded(
                    ts_offs, ts_vals, ts_padded, max_len, B,
                    scatter_plan=seq_scatter_plan,
                    strategy=self.seq_sampling_strategy,
                    recent_len=self.seq_recent_len)

                ts_expanded = timestamps.reshape(-1, 1)
                time_diff = np.maximum(ts_expanded - ts_padded, 0)
                # np.searchsorted returns values in [0, len(BUCKET_BOUNDARIES)].
                # After +1 the nominal range is [1, len(BUCKET_BOUNDARIES)+1];
                # the upper bound only appears when time_diff exceeds the
                # largest boundary (~1 year) and would index past
                # nn.Embedding(NUM_TIME_BUCKETS=len(BUCKET_BOUNDARIES)+1).
                # Clip raw result to [0, len(BUCKET_BOUNDARIES)-1] so the final
                # bucket id (after +1) stays within [1, len(BUCKET_BOUNDARIES)]
                # and is always a valid Embedding index. Time-diffs beyond the
                # largest boundary collapse into the last bucket.
                raw_buckets = np.clip(
                    np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                    0, len(BUCKET_BOUNDARIES) - 1,
                )
                buckets = raw_buckets.reshape(B, max_len) + 1
                buckets[ts_padded == 0] = 0
                time_bucket[:] = buckets

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            if self.use_cont_time_feats:
                rel_time = self._buf_seq_rel_time[domain][:B]
                rel_time[:] = self._build_rel_time_feats(
                    timestamps,
                    ts_padded,
                    lengths,
                )
                result[f'{domain}_rel_time_feats'] = torch.from_numpy(rel_time.copy())

        if seq_freq_by_domain:
            result['seq_freq_by_domain'] = seq_freq_by_domain
        if seq_freq_bucket_by_domain:
            result['seq_freq_bucket_by_domain'] = seq_freq_bucket_by_domain

        return result


def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    distributed_rank: int = 0,
    distributed_world_size: int = 1,
    split_strategy: str = 'row_group_tail',
    split_time_col: str = 'timestamp',
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    The legacy strategy ``row_group_tail`` selects physical Row Groups.
    ``time_tail`` computes a sample-level timestamp cutoff and applies it
    inside every Row Group, so it remains valid when Parquet Row Groups are
    time-mixed.

    Returns:
        A tuple ``(train_loader, valid_loader, train_dataset)``. The third
        element is returned so the caller can access the feature schema
        (``user_int_schema``, ``item_int_schema``, ...) needed to construct
        the model.
    """
    random.seed(seed)

    train_rgs, valid_rgs, split_summary = split_row_groups(
        data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
    )
    train_row_filter = make_split_row_filter(split_summary, 'train')
    valid_row_filter = make_split_row_filter(split_summary, 'valid')
    train_rows = int(split_summary['selected_train_rows'])
    full_train_rows = int(split_summary['full_train_rows'])
    valid_rows = int(split_summary['valid_rows'])

    logging.info(
        "Data split: "
        f"strategy={split_summary['split_strategy']}, "
        f"selected_train={split_summary['selected_train_row_groups']} "
        f"({train_rows} rows), "
        f"full_train={split_summary['full_train_row_groups']} "
        f"({full_train_rows} rows), "
        f"valid={split_summary['valid_row_groups']} ({valid_rows} rows), "
        f"purged={split_summary['purged_row_groups']} "
        f"({split_summary['purged_rows']} rows)")
    if split_summary['split_strategy'] == 'time_tail':
        logging.info(
            "Time split ranges: "
            f"row_level={split_summary.get('row_level_time_split')}, "
            f"cutoff_ts={split_summary.get('split_cutoff_ts')}, "
            f"train=[{split_summary.get('train_time_min')}, "
            f"{split_summary.get('train_time_max')}], "
            f"valid=[{split_summary.get('valid_time_min')}, "
            f"{split_summary.get('valid_time_max')}], "
            f"gap_sec={split_summary.get('temporal_gap_sec')}, "
            f"scanned_row_groups={split_summary.get('scanned_time_row_groups')}")

    sparse_dataset_kwargs = {
        'sparse_frequency_state': kwargs.get('sparse_frequency_state'),
        'sparse_policy': kwargs.get('sparse_policy', 'table_reset'),
        'use_lowfreq_dropout': kwargs.get('use_lowfreq_dropout', False),
        'lowfreq_dropout_count1': kwargs.get('lowfreq_dropout_count1', 0.30),
        'lowfreq_dropout_count5': kwargs.get('lowfreq_dropout_count5', 0.20),
        'lowfreq_dropout_count20': kwargs.get('lowfreq_dropout_count20', 0.10),
        'lowfreq_dropout_high': kwargs.get('lowfreq_dropout_high', 0.02),
        'use_freq_bucket_embedding': kwargs.get('use_freq_bucket_embedding', False),
        'freq_bucket_boundaries': kwargs.get('freq_bucket_boundaries', '1,5,20,100,1000'),
        'multi_value_pool': kwargs.get('multi_value_pool', 'mean'),
        'lowfreq_remap': kwargs.get('lowfreq_remap', 'none'),
        'sparse_min_id_freq': kwargs.get('sparse_min_id_freq', 3),
        'lowfreq_hash_buckets': kwargs.get('lowfreq_hash_buckets', 1024),
        'feature_semantics': kwargs.get('feature_semantics'),
    }

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        row_groups=train_rgs,
        row_filter=train_row_filter,
        clip_vocab=clip_vocab,
        dense_stats_path=kwargs.get('dense_stats_path'),
        dense_norm_type=kwargs.get('dense_norm_type', 'none'),
        seq_sampling_strategy=kwargs.get('seq_sampling_strategy', 'recent'),
        seq_recent_len=kwargs.get('seq_recent_len', 128),
        use_item_seq_match_feats=kwargs.get('use_item_seq_match_feats', False),
        seq_match_fids=kwargs.get('seq_match_fids', ''),
        seq_match_recent_windows=kwargs.get('seq_match_recent_windows', '50,200'),
        use_long_history_summary=kwargs.get('use_long_history_summary', False),
        use_long_history_summary_v2=kwargs.get('use_long_history_summary_v2', False),
        long_history_windows=kwargs.get('long_history_windows', '86400,604800,2592000'),
        long_history_v2_short_windows=kwargs.get(
            'long_history_v2_short_windows', '3600,21600'),
        use_seq_activity_feats=kwargs.get('use_seq_activity_feats', False),
        seq_activity_log_scale=kwargs.get('seq_activity_log_scale', 10.0),
        use_profile_seq_cross_feats=kwargs.get('use_profile_seq_cross_feats', False),
        profile_seq_cross_preset=kwargs.get('profile_seq_cross_preset', 'min'),
        profile_seq_cross_pairs=kwargs.get('profile_seq_cross_pairs', ''),
        profile_seq_cross_recent_windows=kwargs.get(
            'profile_seq_cross_recent_windows', '16,64,256'),
        use_abs_time_user_int_feats=kwargs.get('use_abs_time_user_int_feats', False),
        abs_time_timezone=kwargs.get('abs_time_timezone', 'utc'),
        use_cont_time_feats=kwargs.get('use_cont_time_feats', False),
        rel_time_feat_dim=kwargs.get('rel_time_feat_dim', 4),
        use_din_item_id_target=kwargs.get('use_din_item_id_target', False),
        din_item_id_hash_buckets=kwargs.get('din_item_id_hash_buckets', 262144),
        distributed_rank=distributed_rank,
        distributed_world_size=distributed_world_size,
        shard_row_groups=distributed_world_size > 1,
        **sparse_dataset_kwargs,
    )

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['prefetch_factor'] = 2
        if distributed_world_size <= 1:
            _train_kw['persistent_workers'] = True

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )
    train_dataset._loader_num_workers = num_workers

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_groups=valid_rgs,
        row_filter=valid_row_filter,
        clip_vocab=clip_vocab,
        dense_stats_path=kwargs.get('dense_stats_path'),
        dense_norm_type=kwargs.get('dense_norm_type', 'none'),
        seq_sampling_strategy=kwargs.get('seq_sampling_strategy', 'recent'),
        seq_recent_len=kwargs.get('seq_recent_len', 128),
        use_item_seq_match_feats=kwargs.get('use_item_seq_match_feats', False),
        seq_match_fids=kwargs.get('seq_match_fids', ''),
        seq_match_recent_windows=kwargs.get('seq_match_recent_windows', '50,200'),
        use_long_history_summary=kwargs.get('use_long_history_summary', False),
        use_long_history_summary_v2=kwargs.get('use_long_history_summary_v2', False),
        long_history_windows=kwargs.get('long_history_windows', '86400,604800,2592000'),
        long_history_v2_short_windows=kwargs.get(
            'long_history_v2_short_windows', '3600,21600'),
        use_seq_activity_feats=kwargs.get('use_seq_activity_feats', False),
        seq_activity_log_scale=kwargs.get('seq_activity_log_scale', 10.0),
        use_profile_seq_cross_feats=kwargs.get('use_profile_seq_cross_feats', False),
        profile_seq_cross_preset=kwargs.get('profile_seq_cross_preset', 'min'),
        profile_seq_cross_pairs=kwargs.get('profile_seq_cross_pairs', ''),
        profile_seq_cross_recent_windows=kwargs.get(
            'profile_seq_cross_recent_windows', '16,64,256'),
        use_abs_time_user_int_feats=kwargs.get('use_abs_time_user_int_feats', False),
        abs_time_timezone=kwargs.get('abs_time_timezone', 'utc'),
        use_cont_time_feats=kwargs.get('use_cont_time_feats', False),
        rel_time_feat_dim=kwargs.get('rel_time_feat_dim', 4),
        use_din_item_id_target=kwargs.get('use_din_item_id_target', False),
        din_item_id_hash_buckets=kwargs.get('din_item_id_hash_buckets', 262144),
        distributed_rank=0,
        distributed_world_size=1,
        shard_row_groups=False,
        **sparse_dataset_kwargs,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=0, pin_memory=use_cuda,
    )
    valid_dataset._loader_num_workers = 0

    logging.info(f"Parquet train: selected_train_rows={train_rows}, "
                 f"full_train_rows={full_train_rows}, valid_rows={valid_rows}, "
                 f"split_strategy={split_summary['split_strategy']}, "
                 f"batch_size={batch_size}, buffer_batches={buffer_batches}, "
                 f"distributed_rank={distributed_rank}, "
                 f"distributed_world_size={distributed_world_size}, "
                 f"local_train_rows={train_dataset.num_rows}")

    return train_loader, valid_loader, train_dataset
