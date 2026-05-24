"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Optional log directory; defaults to TRAIN_CKPT_PATH/logs
    TRAIN_TF_EVENTS_PATH  Optional TensorBoard event directory
"""

import os
import sys
import json
import argparse
import logging
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.distributed as dist
import numpy as np
from torch.nn.parallel import DistributedDataParallel

from utils import set_seed, EarlyStopping, create_logger
from dataset import FeatureSchema, get_pcvr_data, NUM_TIME_BUCKETS
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer
from sparse_frequency import (
    build_sparse_frequency_state,
    compute_schema_hash,
    expand_state_for_lowfreq_remap,
    load_sparse_frequency_state,
    parse_seq_max_lens,
    save_sparse_frequency_state,
    sparse_state_summary,
)
from synthetic_features import (
    ABS_TIME_HOUR_USER_INT_FID,
    ABS_TIME_SPARSE_MODE,
    ABS_TIME_USER_INT_FEATURES,
    ABS_TIME_WEEKDAY_USER_INT_FID,
    abs_time_user_int_num_embeddings,
    abs_time_user_int_vocab_size,
    normalize_abs_time_timezone,
)
from feature_semantics import FeatureSemantics
from data_split import normalize_split_strategy
from sequence_sampling import normalize_seq_sampling_strategy


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def _arg_was_provided(arg_name: str) -> bool:
    prefix = f"{arg_name}="
    return any(arg == arg_name or arg.startswith(prefix) for arg in sys.argv[1:])


def _next_compatible_d_model(
    start: int,
    token_count: int,
    num_heads: int,
    use_rope: bool,
) -> int:
    """Return the smallest model width satisfying RankMixer/attention constraints."""
    candidate = max(1, int(start))
    token_count = max(1, int(token_count))
    num_heads = max(1, int(num_heads))
    while True:
        if candidate % token_count == 0 and candidate % num_heads == 0:
            head_dim = candidate // num_heads
            if (not use_rope) or head_dim % 2 == 0:
                return candidate
        candidate += 1


def _parse_pair_token_groups(groups_str: str) -> List[List[int]]:
    groups: List[List[int]] = []
    if groups_str:
        for group_text in str(groups_str).split(';'):
            group = [int(v.strip()) for v in group_text.split(',') if v.strip()]
            if group:
                groups.append(group)
    return groups


def _valid_pair_fids_and_groups(
    args: argparse.Namespace,
    pcvr_dataset: Any,
) -> Tuple[set[int], List[List[int]]]:
    if not getattr(args, 'use_pair_tokens', False):
        return set(), []
    requested_fids = [
        int(v.strip()) for v in str(args.pair_user_fids or '').split(',')
        if v.strip()
    ]
    if not requested_fids:
        requested_fids = [62, 63, 64, 65, 66, 89, 90, 91]
    requested = set(requested_fids)
    user_int_lens = {
        int(fid): int(length)
        for fid, _offset, length in pcvr_dataset.user_int_schema.entries
    }
    user_dense_lens = {
        int(fid): int(length)
        for fid, _offset, length in pcvr_dataset.user_dense_schema.entries
    }
    valid = {
        fid for fid in requested
        if fid in user_int_lens
        and fid in user_dense_lens
        and user_int_lens[fid] == user_dense_lens[fid]
    }
    requested_groups = _parse_pair_token_groups(args.pair_token_groups)
    if not requested_groups:
        raise ValueError(
            "--use_pair_tokens requires explicit non-empty --pair_token_groups, "
            'for example "62,63,64,65,66;89,90,91".')
    groups = [
        [int(fid) for fid in group if int(fid) in valid]
        for group in requested_groups
    ]
    groups = [group for group in groups if group]
    if not groups:
        raise ValueError(
            "--use_pair_tokens was given --pair_token_groups, but no valid "
            "aligned user int/dense pair fids remained after schema filtering.")
    grouped = {fid for group in groups for fid in group}
    return grouped, groups


def _count_ordinary_user_ns_groups(
    args: argparse.Namespace,
    pcvr_dataset: Any,
    user_ns_groups: List[List[int]],
) -> int:
    if getattr(args, 'pair_keep_user_int_path', False):
        return len(user_ns_groups)
    excluded_fids, _groups = _valid_pair_fids_and_groups(args, pcvr_dataset)
    if not excluded_fids:
        return len(user_ns_groups)
    fid_to_idx = {
        int(fid): idx
        for idx, (fid, _offset, _length) in enumerate(pcvr_dataset.user_int_schema.entries)
    }
    excluded_indices = {
        fid_to_idx[fid] for fid in excluded_fids if fid in fid_to_idx
    }
    return sum(
        1 for group in user_ns_groups
        if any(idx not in excluded_indices for idx in group)
    )


def _count_pair_tokens(args: argparse.Namespace, pcvr_dataset: Any) -> int:
    _excluded_fids, groups = _valid_pair_fids_and_groups(args, pcvr_dataset)
    if not groups:
        return 0
    if getattr(args, 'pair_fuse_with_user_dense', False):
        if len(groups) > 1 and not getattr(args, 'pair_merge_groups', False):
            raise ValueError(
                "--pair_fuse_with_user_dense requires exactly one pair token; "
                "use --pair_merge_groups with multi-group --pair_token_groups.")
        return 0
    if getattr(args, 'pair_merge_groups', False) and len(groups) > 1:
        return 1
    return len(groups)


def _resolve_rank_mixer_width(
    args: argparse.Namespace,
    pcvr_dataset: Any,
    user_ns_groups: List[List[int]],
    item_ns_groups: List[List[int]],
) -> None:
    """Resolve or validate d_model before constructing PCVRHyFormer.

    Full RankMixer requires ``d_model % T == 0``. Numeric item-int features can
    add an item-dense token and change T, so when the user did not explicitly set
    ``--d_model`` we bump the default width to the smallest compatible value.
    """
    if args.ns_tokenizer_type == 'rankmixer':
        num_user_ns = (
            args.user_ns_tokens
            if args.user_ns_tokens > 0
            else _count_ordinary_user_ns_groups(args, pcvr_dataset, user_ns_groups)
        )
        num_item_ns = args.item_ns_tokens if args.item_ns_tokens > 0 else len(item_ns_groups)
    else:
        num_user_ns = _count_ordinary_user_ns_groups(
            args, pcvr_dataset, user_ns_groups)
        num_item_ns = len(item_ns_groups)

    has_user_dense = pcvr_dataset.user_dense_schema.total_dim > 0
    has_item_dense = pcvr_dataset.item_dense_schema.total_dim > 0
    num_ns = (
        num_user_ns
        + _count_pair_tokens(args, pcvr_dataset)
        + (1 if has_user_dense else 0)
        + num_item_ns
        + (1 if has_item_dense else 0)
        + (1 if getattr(args, 'use_global_context_token', False) else 0)
        + (
            1
            if getattr(args, 'use_ue_item_cross', False)
            and getattr(args, 'ue_item_cross_mode', 'residual') == 'token'
            else 0
        )
    )
    num_sequences = len(pcvr_dataset.seq_domains)
    token_count = args.num_queries * num_sequences + num_ns
    args.rank_mixer_token_count = token_count
    args.rank_mixer_num_ns = num_ns
    args.rank_mixer_auto_d_model_applied = False

    reasons: List[str] = []
    if args.d_model % args.num_heads != 0:
        reasons.append(
            f"d_model={args.d_model} is not divisible by num_heads={args.num_heads}")
    else:
        head_dim = args.d_model // args.num_heads
        if args.use_rope and head_dim % 2 != 0:
            reasons.append(
                f"RoPE requires an even head_dim, got d_model/num_heads="
                f"{args.d_model}/{args.num_heads}={head_dim}")

    if args.rank_mixer_mode == 'full' and args.d_model % token_count != 0:
        reasons.append(
            f"full RankMixer requires d_model % T == 0, got "
            f"d_model={args.d_model}, T={token_count}")

    if not reasons:
        return

    if (
        args.rank_mixer_auto_d_model
        and not args.d_model_was_explicit
        and args.rank_mixer_mode == 'full'
    ):
        old_d_model = args.d_model
        args.d_model = _next_compatible_d_model(
            old_d_model,
            token_count,
            args.num_heads,
            args.use_rope,
        )
        args.rank_mixer_auto_d_model_applied = True
        logging.warning(
            "Auto-adjusted d_model from %d to %d for RankMixer compatibility "
            "(T=%d, num_ns=%d, num_sequences=%d, num_queries=%d, "
            "num_heads=%d, use_rope=%s). Reasons: %s. "
            "Pass --d_model explicitly or --no_rank_mixer_auto_d_model to "
            "disable this behavior.",
            old_d_model,
            args.d_model,
            token_count,
            num_ns,
            num_sequences,
            args.num_queries,
            args.num_heads,
            args.use_rope,
            "; ".join(reasons),
        )
        return

    raise ValueError(
        "Incompatible model width: "
        + "; ".join(reasons)
        + ". Either set a compatible --d_model, adjust --user_ns_tokens/"
        "--item_ns_tokens/--num_queries, or use --rank_mixer_mode ffn_only."
    )


def _sparse_cache_matches(
    state: Mapping[str, Any],
    schema_path: str,
    seq_max_lens: Mapping[str, int],
    valid_ratio: float,
    train_ratio: float,
    split_strategy: str = 'row_group_tail',
    split_time_col: str = 'timestamp',
    seq_sampling_strategy: str = 'recent',
    seq_recent_len: int = 128,
    use_abs_time_user_int_feats: bool = False,
    abs_time_timezone: str = 'utc+8',
    lowfreq_remap: str = 'none',
    lowfreq_hash_buckets: int = 1024,
    feature_semantics: FeatureSemantics = None,
) -> Tuple[bool, str]:
    """Return whether an on-disk sparse frequency cache matches this run."""
    manifest = state.get('manifest') or {}
    policy = state.get('policy') or {}

    if manifest.get('schema_hash') != compute_schema_hash(schema_path):
        return False, 'schema_hash mismatch'

    expected_seq = parse_seq_max_lens(seq_max_lens)
    cached_seq = parse_seq_max_lens(manifest.get('seq_max_lens', {}))
    if cached_seq != expected_seq:
        return False, f'seq_max_lens mismatch: cached={cached_seq}, current={expected_seq}'

    if abs(float(manifest.get('valid_ratio', -1.0)) - float(valid_ratio)) > 1e-12:
        return False, 'valid_ratio mismatch'
    if abs(float(manifest.get('train_ratio', -1.0)) - float(train_ratio)) > 1e-12:
        return False, 'train_ratio mismatch'

    expected_strategy = normalize_split_strategy(split_strategy)
    cached_strategy = normalize_split_strategy(
        manifest.get('split_strategy', 'row_group_tail'))
    if cached_strategy != expected_strategy:
        return False, (
            f'split_strategy mismatch: cached={cached_strategy}, '
            f'current={expected_strategy}')
    if expected_strategy == 'time_tail':
        cached_time_col = str(manifest.get('split_time_col', 'timestamp') or 'timestamp')
        expected_time_col = str(split_time_col or 'timestamp')
        if cached_time_col != expected_time_col:
            return False, (
                f'split_time_col mismatch: cached={cached_time_col}, '
                f'current={expected_time_col}')
        train_split = manifest.get('train_split') or {}
        if not bool(train_split.get('row_level_time_split', False)):
            return False, 'time_tail cache was built with deprecated Row Group-level split'

    expected_seq_sampling = normalize_seq_sampling_strategy(seq_sampling_strategy)
    cached_seq_sampling = normalize_seq_sampling_strategy(
        manifest.get('seq_sampling_strategy', 'recent'))
    if cached_seq_sampling != expected_seq_sampling:
        return False, (
            f'seq_sampling_strategy mismatch: cached={cached_seq_sampling}, '
            f'current={expected_seq_sampling}')
    if int(manifest.get('seq_recent_len', 128)) != int(seq_recent_len):
        return False, 'seq_recent_len mismatch'

    cached_abs_time = bool(manifest.get('use_abs_time_user_int_feats', False))
    if cached_abs_time != bool(use_abs_time_user_int_feats):
        return False, 'use_abs_time_user_int_feats mismatch'
    if bool(use_abs_time_user_int_feats):
        state_path = os.path.basename(str(state.get('path') or ''))
        if '_timeact' in state_path and '_timeact_v2' not in state_path:
            return False, 'deprecated abs-time sparse cache tag'
        if manifest.get('abs_time_sparse_mode') != ABS_TIME_SPARSE_MODE:
            return False, 'abs_time_sparse_mode mismatch'
        cached_tz = normalize_abs_time_timezone(
            manifest.get('abs_time_timezone', 'utc'))
        expected_tz = normalize_abs_time_timezone(abs_time_timezone)
        if cached_tz != expected_tz:
            return False, (
                f'abs_time_timezone mismatch: cached={cached_tz}, '
                f'current={expected_tz}')
        manifest_fields = manifest.get('fields') or {}
        policy_fields = policy.get('fields') or {}
        counts = state.get('counts') or {}
        for fid, _ in ABS_TIME_USER_INT_FEATURES:
            field_key = f'user_int_feats_{int(fid)}'
            meta = manifest_fields.get(field_key)
            if not meta:
                return False, f'abs-time field missing from cache: {field_key}'
            canonical_vocab = abs_time_user_int_vocab_size(field_key)
            canonical_rows = abs_time_user_int_num_embeddings(field_key)
            if canonical_vocab is None or canonical_rows is None:
                return False, f'unknown abs-time field: {field_key}'
            if meta.get('abs_time_sparse_mode') != ABS_TIME_SPARSE_MODE:
                return False, f'abs_time_sparse_mode mismatch for {field_key}'
            field_policy = (policy_fields.get(field_key) or {}).get('policy')
            if field_policy != 'protected_fixed':
                return False, f'abs-time policy mismatch for {field_key}'
            if not bool(meta.get('is_abs_time', False)):
                return False, f'is_abs_time marker missing for {field_key}'
            if int(meta.get('vocab_size', -1)) != int(canonical_vocab):
                return False, f'abs-time vocab_size mismatch for {field_key}'
            if int(meta.get('num_embeddings', -1)) != int(canonical_rows):
                return False, f'abs-time num_embeddings mismatch for {field_key}'
            if list(meta.get('count_shape', [])) != [int(canonical_rows)]:
                return False, f'abs-time count_shape mismatch for {field_key}'
            arr = counts.get(field_key)
            if arr is None:
                return False, f'abs-time counts missing for {field_key}'
            if int(arr.shape[0]) != int(canonical_rows):
                return False, f'abs-time count array shape mismatch for {field_key}'
            if not bool(arr[1:].any()):
                return False, f'abs-time counts are empty for {field_key}'

    if feature_semantics is not None:
        cached_fp = manifest.get('feature_semantics_fingerprint')
        current_fp = feature_semantics.fingerprint()
        if cached_fp != current_fp:
            return False, 'feature_semantics mismatch'

    expected_remap = str(lowfreq_remap or 'none').lower()
    cached_remap = str(policy.get('lowfreq_remap', 'none') or 'none').lower()
    if expected_remap == 'none':
        if cached_remap != 'none':
            return False, f'lowfreq_remap mismatch: cached={cached_remap}, current=none'
    else:
        if cached_remap != expected_remap:
            return False, f'lowfreq_remap mismatch: cached={cached_remap}, current={expected_remap}'
        if expected_remap == 'hash':
            cached_rows = int(policy.get('effective_remap_rows', -1))
            if cached_rows != int(lowfreq_hash_buckets):
                return False, 'lowfreq_hash_buckets mismatch'

    return True, 'matched'


def _abs_time_value_label(fid: int, ids: np.ndarray) -> List[int]:
    values = ids.astype(np.int64, copy=False)
    if int(fid) == ABS_TIME_HOUR_USER_INT_FID:
        return [int(x) - 1 for x in values.tolist()]
    return [int(x) for x in values.tolist()]


def _log_abs_time_coverage(
    sparse_frequency_state: Optional[Mapping[str, Any]],
) -> None:
    """Log train-split absolute-time coverage from sparse sidecar counts."""
    if not sparse_frequency_state:
        logging.warning(
            "Abs-time coverage unavailable: sparse frequency state is disabled.")
        return
    counts = sparse_frequency_state.get('counts') or {}
    for fid, _ in ABS_TIME_USER_INT_FEATURES:
        field_key = f'user_int_feats_{int(fid)}'
        arr = counts.get(field_key)
        vocab_size = abs_time_user_int_vocab_size(field_key)
        if arr is None or vocab_size is None:
            logging.warning("Abs-time coverage missing for %s", field_key)
            continue
        arr = np.asarray(arr)
        valid_counts = arr[1:int(vocab_size) + 1]
        observed_ids = np.flatnonzero(valid_counts > 0) + 1
        missing_ids = np.flatnonzero(valid_counts == 0) + 1
        coverage = float(observed_ids.size / max(int(vocab_size), 1))
        total = int(valid_counts.astype(np.int64, copy=False).sum())
        name = (
            'hour'
            if int(fid) == ABS_TIME_HOUR_USER_INT_FID
            else 'weekday'
            if int(fid) == ABS_TIME_WEEKDAY_USER_INT_FID
            else str(fid)
        )
        logging.info(
            "Abs-time %s coverage: observed=%d/%d (%.3f), capped_total=%d, "
            "observed_values=%s, missing_values=%s",
            name,
            int(observed_ids.size),
            int(vocab_size),
            coverage,
            total,
            _abs_time_value_label(int(fid), observed_ids),
            _abs_time_value_label(int(fid), missing_ids),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH; defaults to '
                             '<ckpt_dir>/logs when unset)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--dense_weight_decay', type=float, default=0.01,
                        help='AdamW weight decay for dense parameters; '
                             'bias and 1D norm parameters are excluded')
    parser.add_argument('--dense_lr_schedule', type=str, default='constant',
                        choices=['constant', 'cosine'],
                        help='Dense-parameter LR schedule after warmup')
    parser.add_argument('--dense_min_lr_ratio', type=float, default=0.1,
                        help='Minimum dense LR as a fraction of --lr for '
                             'cosine schedule')
    parser.add_argument('--dense_lr_decay_epochs', type=float, default=0.0,
                        help='Cosine horizon in epochs for dense LR '
                             '(0 = use --num_epochs)')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--best_checkpoint_mode', type=str, default='auc',
                        choices=['auc', 'last_epoch'],
                        help='Which epoch-level checkpoint is exported as '
                             '*.best_model. auc keeps the highest validation '
                             'AUC; last_epoch exports the latest completed epoch.')
    parser.add_argument('--resume_from', type=str, default='',
                        help='Resume full training state from a checkpoint dir, '
                             'model.pt sibling, training_state.pt, or '
                             'latest_training_state.pt. Restores model, dense/'
                             'sparse optimizers, AMP scaler, early-stopping, '
                             'global_step, LR schedule progress, and RNG. '
                             'Supported for single-GPU fixed-epoch runs with '
                             '--best_checkpoint_mode last_epoch.')
    parser.add_argument('--resume_missing_ok', action='store_true', default=False,
                        help='If --resume_from is set but the training state is '
                             'missing, log the miss and fall back to scratch '
                             'training instead of failing. Only FileNotFoundError '
                             'is swallowed; corrupt or incompatible states still fail.')
    parser.add_argument('--no_resume_missing_ok', dest='resume_missing_ok',
                        action='store_false',
                        help='Fail when --resume_from cannot be found.')
    parser.add_argument('--save_training_state', action='store_true', default=True,
                        help='Save full training_state.pt files for true resume.')
    parser.add_argument('--no_save_training_state', dest='save_training_state',
                        action='store_false',
                        help='Disable full training-state saves. This reduces '
                             'checkpoint size but prevents true resume.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of selected training Row Groups to use '
                             '(debug/local subsampling; keep 1.0 for full runs)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Validation fraction. row_group_tail applies it to Row Groups; '
                             'time_tail applies it to samples by timestamp.')
    parser.add_argument('--split_strategy', type=str, default='row_group_tail',
                        choices=['row_group_tail', 'time_tail'],
                        help='Train/validation split strategy. row_group_tail '
                             'keeps the legacy file-order Row Group tail; '
                             'time_tail uses a sample-level timestamp cutoff '
                             'inside mixed Row Groups.')
    parser.add_argument('--split_time_col', type=str, default='timestamp',
                        help='Timestamp column used by --split_strategy time_tail')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--progress_update_every', type=int, default=50,
                        help='Minimum batch interval between tqdm refreshes '
                             '(larger values reduce remote-console line spam)')
    parser.add_argument('--progress_min_interval', type=float, default=10.0,
                        help='Minimum seconds between tqdm refreshes')
    parser.add_argument('--progress_bar', type=str, default='auto',
                        choices=['auto', 'always', 'never'],
                        help='Progress display mode. auto uses tqdm only for '
                             'interactive terminals and compact log lines for '
                             'line-oriented server logs.')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')
    parser.add_argument('--seq_sampling_strategy', type=str, default='recent',
                        choices=['recent', 'short_long_uniform', 'short_long_log'],
                        help='Sequence token sampling before padding. recent keeps '
                             'the newest max_len tokens; short_long_* keeps a '
                             'recent prefix and samples older history.')
    parser.add_argument('--seq_recent_len', type=int, default=128,
                        help='Recent-prefix length used by short_long_* sequence sampling.')
    parser.add_argument('--use_item_seq_match_feats', action='store_true', default=False,
                        help='Append synthetic user_dense features that summarize '
                             'exact matches between current item_id and configured '
                             'sequence id channels.')
    parser.add_argument('--seq_match_fids', type=str, default='',
                        help='Sequence id candidates for item match, e.g. '
                             'seq_a:38;seq_b:69;seq_c:29,47. Only used with '
                             '--use_item_seq_match_feats.')
    parser.add_argument('--seq_match_recent_windows', type=str, default='50,200',
                        help='Comma-separated recent-position windows for item-seq '
                             'match counts.')
    parser.add_argument('--use_long_history_summary', action='store_true', default=False,
                        help='Append synthetic user_dense features summarizing full '
                             'raw sequence length/time span/window counts.')
    parser.add_argument('--use_long_history_summary_v2', action='store_true', default=False,
                        help='Append short-window, ratio, burst, and dormant '
                             'features to --use_long_history_summary.')
    parser.add_argument('--long_history_windows', type=str, default='86400,604800,2592000',
                        help='Comma-separated second windows for long-history counts.')
    parser.add_argument('--long_history_v2_short_windows', type=str,
                        default='3600,21600',
                        help='Two comma-separated short anchor windows for v2 '
                             'long-history features. The remaining three '
                             'anchors reuse --long_history_windows.')
    parser.add_argument('--use_seq_activity_feats', action='store_true', default=False,
                        help='Append synthetic user_dense features with per-domain '
                             'raw sequence lengths transformed as log1p(length)/scale.')
    parser.add_argument('--seq_activity_log_scale', type=float, default=10.0,
                        help='Scale denominator for --use_seq_activity_feats.')
    parser.add_argument('--use_profile_seq_cross_feats', action='store_true', default=False,
                        help='Append synthetic user_dense features for exact overlap '
                             'between configured user_int profile lists and full '
                             'sequence side-info channels.')
    parser.add_argument('--profile_seq_cross_preset', type=str, default='min',
                        choices=['min', 'audit', 'all'],
                        help='Curated profile-sequence pair preset from the local '
                             'cross-match audit. all is an alias of audit.')
    parser.add_argument('--profile_seq_cross_pairs', type=str, default='',
                        help='Optional explicit pair list, e.g. '
                             '66:seq_b:70;15:seq_a:42. Overrides the preset.')
    parser.add_argument('--profile_seq_cross_recent_windows', type=str,
                        default='16,64,256',
                        help='Comma-separated recent-position windows for '
                             'profile-sequence cross match counts.')
    parser.add_argument('--use_abs_time_user_int_feats', action='store_true', default=False,
                        help='Append synthetic user_int hour and weekday features '
                             'derived from the sample timestamp.')
    parser.add_argument('--abs_time_timezone', type=str, default='utc+8',
                        choices=['utc', 'utc+8'],
                        help='Timezone for absolute time features.')
    parser.add_argument('--dense_stats_path', type=str, default='',
                        help='feature_stats.json path for user dense robust normalization')
    parser.add_argument('--dense_norm_type', type=str, default='none',
                        choices=['none', 'robust_zscore'],
                        help='User dense normalization applied in the dataset')
    parser.add_argument('--use_cont_time_feats', action='store_true', default=False,
                        help='Add continuous relative-time features to sequence tokens')
    parser.add_argument('--no_cont_time_feats', dest='use_cont_time_feats',
                        action='store_false',
                        help='Disable continuous relative-time features, useful '
                             'to override run.sh defaults for ablation.')
    parser.add_argument('--time_feat_dim', type=int, default=4,
                        help='Number of continuous relative-time channels')
    parser.add_argument('--feature_semantics_preset', type=str, default='none',
                        choices=['none', 'sample_audit'],
                        help='Curated feature semantics preset. sample_audit '
                             'marks known numeric int fields from the local audit.')
    parser.add_argument('--feature_semantics_config', type=str, default='',
                        help='Optional JSON file overriding feature semantics.')
    parser.add_argument('--sparse_value_encoding', type=str, default='legacy',
                        choices=['legacy', 'zero_missing'],
                        help='Sparse id encoding. legacy maps <=0 to padding; '
                             'zero_missing gives missing/raw0/negative distinct buckets.')
    parser.add_argument('--numeric_int_mode', type=str, default='off',
                        choices=['off', 'dense', 'dual'],
                        help='Scalar int numeric handling. off keeps sparse only; '
                             'dense moves configured fids out of sparse and appends '
                             'log-scaled value+present dense channels; dual keeps '
                             'sparse and also appends those dense channels.')
    parser.add_argument('--numeric_user_int_fids', type=str, default='',
                        help='Comma-separated user_int fids treated as numeric scalars.')
    parser.add_argument('--numeric_item_int_fids', type=str, default='',
                        help='Comma-separated item_int fids treated as numeric scalars.')
    parser.add_argument('--seq_numeric_mode', type=str, default='off',
                        choices=['off', 'dense'],
                        help='Move configured seq side-info fids to numeric sequence projections.')
    parser.add_argument('--seq_numeric_fids', type=str, default='',
                        help='Sequence numeric fids, format domain_b:12,13;domain_c:34. '
                             'Domain names and fids must match schema.json.')
    parser.add_argument('--use_item_id_hash', action='store_true', default=False,
                        help='Append raw item_id as a hashed item sparse feature.')
    parser.add_argument('--no_item_id_hash', dest='use_item_id_hash', action='store_false',
                        help='Disable item_id hash feature, useful to override run.sh.')
    parser.add_argument('--item_id_hash_buckets', type=int, default=4096,
                        help='Hash bucket count for --use_item_id_hash.')
    parser.add_argument('--item_id_feature_id', type=int, default=1000000,
                        help='Synthetic item feature id used for item_id hash.')
    parser.add_argument('--numeric_log_scale', type=float, default=16.0,
                        help='Denominator for signed log1p numeric int transform.')
    parser.add_argument('--numeric_clip_value', type=float, default=8.0,
                        help='Absolute clip value after numeric log scaling.')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--ffn_type', type=str, default='gelu',
                        choices=['gelu', 'swiglu'],
                        help='FFN activation/gating style shared by Transformer, '
                             'LongerEncoder, and RankMixer blocks')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_recent_side', type=str, default='head',
                        choices=['head', 'tail'],
                        help='Which side of the padded sequence LongerEncoder treats '
                             'as recent. TAAC raw sequences use head=index 0 as newest; '
                             'tail preserves the legacy behavior.')
    parser.add_argument('--longer_topk_mode', type=str, default='recent',
                        choices=['recent', 'q_attention'],
                        help='Top-k selector used by LongerEncoder. recent keeps '
                             'the existing newest-token selector; q_attention uses '
                             'the current HyFormer Q tokens to score sequence tokens.')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--rank_mixer_auto_d_model', action='store_true',
                        default=True,
                        help='When --d_model is not explicitly set and full '
                             'RankMixer T changes, raise d_model to the '
                             'smallest compatible width automatically.')
    parser.add_argument('--no_rank_mixer_auto_d_model',
                        dest='rank_mixer_auto_d_model',
                        action='store_false',
                        help='Disable automatic d_model adjustment for full '
                             'RankMixer compatibility.')
    parser.add_argument('--use_user_dense_mask', action='store_true', default=False,
                        help='Concatenate a valid-value mask to user dense features '
                             'before projecting them into a dense NS token')
    parser.add_argument('--dense_encoder_type', type=str, default='linear',
                        choices=['linear', 'per_fid'],
                        help='User dense tokenizer: one linear projection or per-fid encoder')
    parser.add_argument('--aligned_user_fids', type=str, default='',
                        help='Comma-separated shared user fids to fuse between '
                             'user_int and user_dense; requires --dense_encoder_type per_fid')
    parser.add_argument('--aligned_hidden', type=int, default=32,
                        help='Hidden dimension for aligned dense-int fusion gates')
    parser.add_argument('--aligned_fusion_type', type=str, default='field',
                        choices=[
                            'field', 'element', 'elementwise', 'value_residual',
                            'simple_weighted', 'simple_gate', 'weighted',
                            'gated', 'simple', 'simple_gated',
                        ],
                        help='field = legacy fuse pooled int/dense fid vectors; '
                             'element = fuse aligned int[i]/dense[i] pairs before pooling; '
                             'value_residual = preserve sparse pooling and add a '
                             'dense-value-weighted residual; simple_weighted/simple_gate '
                             '= low-capacity pair correction added to the sparse base')
    parser.add_argument('--aligned_log_value_fids', type=str, default='',
                        help='Comma-separated aligned fids whose dense values use '
                             'signed log1p scaling before element-wise/residual fusion')
    parser.add_argument('--aligned_value_log_scale', type=float, default=16.0,
                        help='Denominator for signed log1p aligned dense values')
    parser.add_argument('--aligned_value_clip', type=float, default=8.0,
                        help='Absolute clip after aligned dense value transform')
    parser.add_argument('--aligned_pooling', type=str, default='attention',
                        choices=['attention', 'mean', 'freq_weighted'],
                        help='Pooling used by element-wise or value-residual aligned fusion')
    parser.add_argument('--aligned_simple_scale', type=float, default=0.2,
                        help='Fixed residual scale for simple_weighted/simple_gate aligned fusion')
    parser.add_argument('--aligned_dense_token_mode', type=str, default='all',
                        choices=['all', 'exclude_aligned'],
                        help='all = keep aligned dense fids in the normal user dense token; '
                             'exclude_aligned = remove --aligned_user_fids from the '
                             'user dense token so they are used only by aligned pair fusion')
    parser.add_argument('--use_pair_tokens', action='store_true', default=False,
                        help='Route official aligned user int/dense fids into compact '
                             'pair tokens. By default pair fids are removed from '
                             'ordinary user sparse/dense tokens; '
                             '--pair_keep_user_int_path keeps the sparse path.')
    parser.add_argument('--pair_user_fids', type=str,
                        default='62,63,64,65,66,89,90,91',
                        help='Comma-separated user fids used by --use_pair_tokens')
    parser.add_argument('--pair_token_groups', type=str,
                        default='62,63,64,65,66;89,90,91',
                        help='Semicolon-separated pair token groups, e.g. '
                             '"62,63,64,65,66;89,90,91". Must be non-empty '
                             'when --use_pair_tokens is enabled.')
    parser.add_argument('--pair_pooling', type=str, default='freq_weighted',
                        choices=['mean', 'freq_weighted'],
                        help='Base sparse pooling for pair-token fids')
    parser.add_argument('--pair_value_log_scale', type=float, default=16.0,
                        help='Denominator for log1p(max(value, 0)) pair weights')
    parser.add_argument('--pair_value_clip', type=float, default=8.0,
                        help='Upper clip after pair dense value log scaling')
    parser.add_argument('--pair_value_weight_mode', type=str, default='log_norm',
                        choices=['log_norm', 'rank_decay', 'rank_log_mix'],
                        help='How pair dense values weight aligned int elements: '
                             'log_norm = normalize log1p values; '
                             'rank_decay = fixed position/rank decay; '
                             'rank_log_mix = average log_norm and rank_decay')
    parser.add_argument('--pair_gate_init', type=float, default=-2.0,
                        help='Initial scalar gate logit for pair value reweighting')
    parser.add_argument('--pair_merge_groups', action='store_true', default=False,
                        help='First build each --pair_token_groups group token, then '
                             'merge all pair group tokens into one pair token')
    parser.add_argument('--pair_keep_user_int_path', action='store_true', default=False,
                        help='Keep pair fids in the ordinary user sparse tokenizer '
                             'and let pair pooling reuse those embeddings instead of '
                             'creating duplicate pair embedding tables')
    parser.add_argument('--pair_fuse_with_user_dense', action='store_true', default=False,
                        help='Do not append pair as an independent NS token; fuse the '
                             'single pair token with the user dense token')
    parser.add_argument('--pair_dense_fusion_beta', type=float, default=0.2,
                        help='Pair weight for --pair_fuse_with_user_dense: '
                             'aux = (1 - beta) * user_dense + beta * pair')
    parser.add_argument('--use_din_aux', action='store_true', default=False,
                        help='Enable DIN-style item-target sequence pooling and '
                             'gated residual fusion into per-domain Q tokens')
    parser.add_argument('--din_hidden_mult', type=int, default=2,
                        help='Hidden multiplier for the DIN auxiliary score MLP')
    parser.add_argument('--use_new_din', action='store_true', default=False,
                        help='Enable the standalone target-aware DIN interest tower')
    parser.add_argument('--new_din_fusion', type=str, default='output',
                        choices=['output', 'q', 'both'],
                        help='Where to fuse the new DIN branch: final output, '
                             'initial Q tokens, or both')
    parser.add_argument('--new_din_hidden_mult', type=int, default=2,
                        help='Hidden multiplier for the new DIN score MLP')
    parser.set_defaults(new_din_domain_gate=True)
    parser.add_argument('--new_din_domain_gate',
                        dest='new_din_domain_gate',
                        action='store_true',
                        help='Enable sample-wise domain gating for new DIN interests')
    parser.add_argument('--no_new_din_domain_gate',
                        dest='new_din_domain_gate',
                        action='store_false',
                        help='Disable domain gating and average valid DIN domains')
    parser.add_argument('--new_din_detach_target', action='store_true', default=False,
                        help='Detach item target before feeding the new DIN branch')
    parser.add_argument('--use_din_item_id_target', action='store_true', default=False,
                        help='Use a raw item_id hash embedding as the DIN target/query '
                             'without adding item_id to the main item sparse path.')
    parser.add_argument('--din_item_id_hash_buckets', type=int, default=262144,
                        help='Hash buckets for --use_din_item_id_target.')
    parser.add_argument('--din_item_id_target_mode', type=str, default='residual',
                        choices=['only', 'residual'],
                        help='How the DIN-only item_id target is combined with the '
                             'legacy item target: only or gated residual.')
    parser.add_argument('--din_item_id_target_gate_init', type=float, default=-2.0,
                        help='Initial logit for gated residual DIN item_id target.')
    parser.add_argument('--use_global_context_residual', action='store_true', default=False,
                        help='Inject an MLP-transformed mean NS context back into '
                             'all NS tokens as a gated residual.')
    parser.add_argument('--use_global_context_token', action='store_true', default=False,
                        help='Append an explicit global context NS token. This '
                             'changes RankMixer token count T.')
    parser.add_argument('--global_context_gate_init', type=float, default=-3.0,
                        help='Initial logit for --use_global_context_residual.')
    parser.add_argument('--use_ue_item_cross', action='store_true', default=False,
                        help='Fuse selected UE user_dense fids with the item target '
                             'as either a residual or an explicit NS token.')
    parser.add_argument('--ue_item_cross_mode', type=str, default='residual',
                        choices=['residual', 'token'],
                        help='residual = add gated UE-item cross vector to the '
                             'user dense token; token = append it as an NS token.')
    parser.add_argument('--ue_item_cross_formula', type=str, default='rich',
                        choices=['rich', 'hadamard'],
                        help='UE-item cross formula. rich uses '
                             '[ue,item,ue*item,ue-item] with a small MLP; '
                             'hadamard uses Proj(ue*item), closer to RankUp.')
    parser.add_argument('--ue_item_cross_user_dense_fids', type=str, default='61,87',
                        help='Comma-separated user_dense fid list used as UE inputs '
                             'for --use_ue_item_cross.')
    parser.add_argument('--ue_item_cross_gate_init', type=float, default=-2.0,
                        help='Initial gate logit for UE-item cross residual mode.')
    parser.add_argument('--use_ns_output_fusion', action='store_true', default=False,
                        help='Fuse final NS tokens into the classifier output '
                             'representation as a gated residual.')
    parser.add_argument('--ns_output_fusion_gate_init', type=float, default=-2.0,
                        help='Initial gate logit for --use_ns_output_fusion.')
    parser.add_argument('--use_item_target_in_qgen', action='store_true', default=False,
                        help='Explicitly concatenate the pooled item target into '
                             'MultiSeqQueryGenerator inputs.')
    parser.add_argument('--use_ns_self_attn', action='store_true', default=False,
                        help='Enable self-attention among NS tokens inside each '
                             'HyFormer block before RankMixer.')
    parser.add_argument('--num_cross_layers', type=int, default=0,
                        help='Number of DCN-v2 CrossNet layers applied to the '
                             'flattened NS token set before query generation.')
    parser.add_argument('--cross_low_rank', type=int, default=64,
                        help='Low-rank dimension for NS CrossNet. Use 0 for a '
                             'full-rank cross layer.')
    parser.add_argument('--cross_dropout', type=float, default=0.1,
                        help='Dropout rate inside NS CrossNet layers.')
    parser.add_argument('--use_se_net', action='store_true', default=False,
                        help='Enable identity-safe SE gating over NS tokens '
                             'before query generation.')
    parser.add_argument('--se_reduction', type=int, default=2,
                        help='Reduction factor for NS SE gating.')
    parser.add_argument('--se_gate_init', type=float, default=-2.0,
                        help='Initial residual gate logit for NS SE gating.')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')

    # Diagnostics.
    parser.add_argument('--erank_log_every', type=int, default=0,
                        help='Log effective-rank diagnostics every N train steps '
                             '(0 = disabled).')
    parser.add_argument('--erank_sample_size', type=int, default=128,
                        help='Maximum batch rows used per effective-rank SVD capture.')
    parser.add_argument('--erank_log_valid_batches', type=int, default=0,
                        help='Number of validation batches to include in erank '
                             'diagnostics per evaluation call.')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--warmup_steps', type=int, default=0,
                        help='Linearly warm up dense AdamW learning rate for '
                             'the first N optimizer steps (0 = disabled). '
                             'Sparse Adagrad uses --sparse_warmup_steps.')
    parser.add_argument('--dense_clip_norm', type=float, default=1.0,
                        help='Gradient clipping max norm for dense parameters '
                             '(0 = disabled)')
    parser.add_argument('--sparse_clip_norm', type=float, default=1.0,
                        help='Gradient clipping max norm for sparse embedding '
                             'parameters (0 = disabled)')
    parser.add_argument('--amp_dtype', type=str, default='none',
                        choices=['none', 'fp16'],
                        help='Mixed precision mode. Use fp16 on CUDA GPUs that '
                             'do not support bf16; default keeps full FP32.')
    parser.add_argument('--ema_decay', type=float, default=0.0,
                        help='Dense-only exponential moving average decay for '
                             'validation/export weights (0 = disabled).')
    parser.add_argument('--ema_scope', type=str, default='dense',
                        choices=['dense'],
                        help='EMA parameter scope. Only dense AdamW parameters '
                             'are supported to avoid sparse row-reset conflicts.')
    parser.add_argument('--use_compile', action='store_true', default=False,
                        help='Wrap the training forward model with torch.compile. '
                             'Checkpoints and optimizers still use the original model.')
    parser.add_argument('--compile_mode', type=str, default='default',
                        choices=['default', 'reduce-overhead', 'max-autotune'],
                        help='torch.compile mode when --use_compile is enabled')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_warmup_steps', type=int, default=0,
                        help='Linearly warm up sparse Adagrad learning rate for '
                             'the first N optimizer steps (0 = keep sparse LR '
                             'constant from step 1)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end. Matches the master baseline: '
                             '0 resets every existing Embedding with vocab_size > 0.')
    parser.add_argument('--sparse_policy', type=str, default='table_reset',
                        choices=['off', 'stats', 'table_reset', 'row_reset', 'full'],
                        help='Sparse regularization policy. table_reset keeps the '
                             'current vocab-level reset baseline; row_reset resets '
                             'low-frequency rows using auto-built train-split stats.')
    parser.add_argument('--row_reset_max_count', type=int, default=5,
                        help='For --sparse_policy row_reset/full, reset rows with '
                             '0 < train frequency <= this value.')
    parser.add_argument('--row_reset_period', type=int, default=1,
                        help='For row reset, reset every N eligible epochs.')
    parser.add_argument('--sparse_freq_state_path', type=str, default='',
                        help='Optional sparse_freq_state.npz path. When sparse stats '
                             'are needed and this is empty, train.py writes it under '
                             '--ckpt_dir automatically.')
    parser.add_argument('--sparse_policy_path', type=str, default='',
                        help='Optional sparse_policy.json path. Defaults under --ckpt_dir.')
    parser.add_argument('--train_log_mode', type=str, default='compact',
                        choices=['compact', 'debug'],
                        help='compact prints only key training lines; debug keeps '
                             'full diagnostics.')
    parser.add_argument('--use_lowfreq_dropout', action='store_true',
                        help='Apply frequency-aware ID dropout in the training dataset only.')
    parser.add_argument('--lowfreq_dropout_count1', type=float, default=0.30)
    parser.add_argument('--lowfreq_dropout_count5', type=float, default=0.20)
    parser.add_argument('--lowfreq_dropout_count20', type=float, default=0.10)
    parser.add_argument('--lowfreq_dropout_high', type=float, default=0.02)
    parser.add_argument('--use_sparse_row_norm_clip', action='store_true',
                        help='Clip low-frequency sparse row norms after Adagrad step.')
    parser.add_argument('--row_norm_count5', type=float, default=0.5,
                        help='Max row norm for rows with 0 < count <= 5.')
    parser.add_argument('--row_norm_count20', type=float, default=0.8,
                        help='Max row norm for rows with 5 < count <= 20.')
    parser.add_argument('--multi_value_pool', type=str, default='mean',
                        choices=['mean', 'freq_weighted'],
                        help='Pooling for multi-valued user/item int features.')
    parser.add_argument('--use_freq_bucket_embedding', action='store_true',
                        help='Add frequency bucket embeddings to sparse ID embeddings.')
    parser.add_argument('--freq_bucket_boundaries', type=str, default='1,5,20,100,1000')
    parser.add_argument('--freq_bucket_dim', type=int, default=8)
    parser.add_argument('--lowfreq_remap', type=str, default='none',
                        choices=['none', 'hash', 'oov'],
                        help='Deterministically remap low-frequency IDs to appended rows.')
    parser.add_argument('--sparse_min_id_freq', type=int, default=3,
                        help='IDs with train frequency below this threshold are remapped.')
    parser.add_argument('--lowfreq_hash_buckets', type=int, default=1024,
                        help='Per-field hash bucket count for --lowfreq_remap hash.')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')

    args = parser.parse_args()
    args.d_model_was_explicit = _arg_was_provided('--d_model')

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get(
        'TRAIN_LOG_PATH',
        args.log_dir or (
            os.path.join(args.ckpt_dir, 'logs') if args.ckpt_dir else None
        ),
    )
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    return args


def init_distributed(args: argparse.Namespace) -> Tuple[bool, int, int, int]:
    """Initialize torch.distributed when launched by torchrun."""
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP mode requires CUDA GPUs in this training script")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', timeout=timedelta(hours=6))
        args.device = f'cuda:{local_rank}'

    return distributed, rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def validate_required_paths(args: argparse.Namespace) -> None:
    missing = []
    for attr, env_name in [
        ('data_dir', 'TRAIN_DATA_PATH'),
        ('ckpt_dir', 'TRAIN_CKPT_PATH'),
    ]:
        if not getattr(args, attr):
            missing.append(f"--{attr} or env {env_name}")
    if missing:
        raise ValueError("Missing required path argument(s): " + ", ".join(missing))
    if args.dense_norm_type == 'robust_zscore' and not args.dense_stats_path:
        raise ValueError(
            "--dense_norm_type robust_zscore requires --dense_stats_path. "
            "Build it with build_feature_stats.py using the same split args.")
    if args.use_new_din and args.use_din_aux:
        raise ValueError("--use_new_din and --use_din_aux are mutually exclusive")
    if args.use_new_din and args.seq_encoder_type == 'longer':
        raise ValueError("--use_new_din does not support --seq_encoder_type=longer")
    if args.use_din_item_id_target and not (args.use_new_din or args.use_din_aux):
        raise ValueError(
            "--use_din_item_id_target only affects DIN and requires "
            "--use_new_din or --use_din_aux")


def main() -> None:
    args = parse_args()
    validate_required_paths(args)
    distributed, rank, local_rank, world_size = init_distributed(args)
    is_main_process = rank == 0

    if args.tf_events_dir is None:
        args.tf_events_dir = os.path.join(args.log_dir, 'tf_events')

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    if is_main_process:
        Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed + rank)
    log_name = 'train.log' if is_main_process else f'train.rank{rank}.log'
    create_logger(os.path.join(args.log_dir, log_name))
    logging.info(
        f"Distributed: enabled={distributed}, rank={rank}, "
        f"local_rank={local_rank}, world_size={world_size}, device={args.device}")
    if args.train_log_mode == 'debug':
        logging.info(f"Args: {vars(args)}")
    else:
        logging.info(
            "Config summary: "
            f"sparse_policy={args.sparse_policy}, batch_size={args.batch_size}, "
            f"num_epochs={args.num_epochs}, lr={args.lr}, "
            f"sparse_lr={args.sparse_lr}, device={args.device}")
    if args.resume_from:
        if distributed:
            raise ValueError(
                "True resume is only supported for single-GPU training. "
                "Unset --resume_from for DDP/multi-GPU runs.")
        if args.best_checkpoint_mode != 'last_epoch':
            raise ValueError(
                "True resume is intended for fixed-epoch runs with "
                "--best_checkpoint_mode last_epoch. For AUC early-stopping "
                "runs, let early stopping choose the checkpoint instead of "
                "manually extending training with --resume_from.")

    feature_semantics = FeatureSemantics.from_sources(
        preset=args.feature_semantics_preset,
        config_path=args.feature_semantics_config,
        sparse_value_encoding=args.sparse_value_encoding,
        numeric_int_mode=args.numeric_int_mode,
        numeric_user_int_fids=args.numeric_user_int_fids,
        numeric_item_int_fids=args.numeric_item_int_fids,
        seq_numeric_mode=args.seq_numeric_mode,
        seq_numeric_fids=args.seq_numeric_fids,
        use_item_id_hash=args.use_item_id_hash,
        item_id_hash_buckets=args.item_id_hash_buckets,
        item_id_feature_id=args.item_id_feature_id,
        numeric_log_scale=args.numeric_log_scale,
        numeric_clip_value=args.numeric_clip_value,
    )
    args.feature_semantics_fingerprint = feature_semantics.fingerprint()
    logging.info(
        "Feature semantics: %s",
        json.dumps(feature_semantics.to_manifest(), sort_keys=True),
    )

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir) if is_main_process else None

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens: Dict[str, int] = {}
    if args.seq_max_lens:
        seq_max_lens = parse_seq_max_lens(args.seq_max_lens)
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    needs_sparse_frequency = (
        args.sparse_policy in {'stats', 'row_reset', 'full'}
        or args.use_lowfreq_dropout
        or args.use_sparse_row_norm_clip
        or args.use_freq_bucket_embedding
        or args.multi_value_pool == 'freq_weighted'
        or args.lowfreq_remap != 'none'
    )
    sparse_frequency_state = None
    if needs_sparse_frequency:
        if not args.sparse_freq_state_path:
            args.sparse_freq_state_path = os.path.join(args.ckpt_dir, 'sparse_freq_state.npz')
        if not args.sparse_policy_path:
            args.sparse_policy_path = os.path.join(args.ckpt_dir, 'sparse_policy.json')
        start = time.time()
        if is_main_process:
            state = None
            cache_ok = (
                bool(args.sparse_freq_state_path)
                and os.path.exists(args.sparse_freq_state_path)
                and bool(args.sparse_policy_path)
                and os.path.exists(args.sparse_policy_path)
            )
            if cache_ok:
                try:
                    cached_state = load_sparse_frequency_state(
                        args.sparse_freq_state_path,
                        args.sparse_policy_path,
                    )
                    matched, reason = _sparse_cache_matches(
                        cached_state,
                        schema_path=schema_path,
                        seq_max_lens=seq_max_lens,
                        valid_ratio=args.valid_ratio,
                        train_ratio=args.train_ratio,
                        split_strategy=args.split_strategy,
                        split_time_col=args.split_time_col,
                        seq_sampling_strategy=args.seq_sampling_strategy,
                        seq_recent_len=args.seq_recent_len,
                        use_abs_time_user_int_feats=args.use_abs_time_user_int_feats,
                        abs_time_timezone=args.abs_time_timezone,
                        lowfreq_remap=args.lowfreq_remap,
                        lowfreq_hash_buckets=args.lowfreq_hash_buckets,
                        feature_semantics=feature_semantics,
                    )
                    if matched:
                        state = cached_state
                        logging.info(
                            f"Reusing sparse frequency state cache: "
                            f"{args.sparse_freq_state_path}")
                    else:
                        logging.info(
                            f"Sparse frequency cache mismatch ({reason}); rebuilding.")
                except Exception as exc:
                    logging.info(
                        f"Failed to load sparse frequency cache: {exc}; rebuilding.")

            if state is None:
                logging.info(
                    f"Building sparse frequency state for policy={args.sparse_policy}")
                state = build_sparse_frequency_state(
                    data_dir=args.data_dir,
                    schema_path=schema_path,
                    valid_ratio=args.valid_ratio,
                    train_ratio=args.train_ratio,
                    seq_max_lens=seq_max_lens,
                    batch_size=max(int(args.batch_size), 65536),
                    feature_semantics=feature_semantics,
                    split_strategy=args.split_strategy,
                    split_time_col=args.split_time_col,
                    seq_sampling_strategy=args.seq_sampling_strategy,
                    seq_recent_len=args.seq_recent_len,
                    use_abs_time_user_int_feats=args.use_abs_time_user_int_feats,
                    abs_time_timezone=args.abs_time_timezone,
                )
                if args.lowfreq_remap != 'none':
                    state = expand_state_for_lowfreq_remap(
                        state,
                        lowfreq_remap=args.lowfreq_remap,
                        lowfreq_hash_buckets=args.lowfreq_hash_buckets,
                        sparse_min_id_freq=args.sparse_min_id_freq,
                    )
                save_sparse_frequency_state(
                    state,
                    args.sparse_freq_state_path,
                    args.sparse_policy_path,
                )
                summary = sparse_state_summary(state)
                logging.info(
                    "Sparse stats built and cached: "
                    f"fields={summary['field_count']}, "
                    f"risk_fields={summary['risk_field_count']}, "
                    f"top_risk_fields={summary['top_risk_fields']}, "
                    f"elapsed_sec={time.time() - start:.1f}")
            else:
                summary = sparse_state_summary(state)
                logging.info(
                    "Sparse stats cache ready: "
                    f"fields={summary['field_count']}, "
                    f"risk_fields={summary['risk_field_count']}, "
                    f"top_risk_fields={summary['top_risk_fields']}, "
                    f"elapsed_sec={time.time() - start:.1f}")
        if distributed and dist.is_available() and dist.is_initialized():
            dist.barrier()
        sparse_frequency_state = load_sparse_frequency_state(
            args.sparse_freq_state_path,
            args.sparse_policy_path,
        )
        summary = sparse_state_summary(sparse_frequency_state)
        logging.info(
            "Sparse stats loaded: "
            f"fields={summary['field_count']}, "
            f"risk_fields={summary['risk_field_count']}, "
            f"train_split={summary['train_split']}")

    if is_main_process and args.use_abs_time_user_int_feats:
        _log_abs_time_coverage(sparse_frequency_state)

    local_batch_size = args.batch_size
    if distributed:
        if args.batch_size % world_size != 0:
            raise ValueError(
                f"DDP expects --batch_size to mean global batch size and to be "
                f"divisible by world_size. Got batch_size={args.batch_size}, "
                f"world_size={world_size}.")
        local_batch_size = args.batch_size // world_size
        if local_batch_size <= 0:
            raise ValueError(
                f"Invalid local batch size {local_batch_size}; increase "
                f"--batch_size or reduce world_size={world_size}.")
    logging.info(
        f"Batch size: global={args.batch_size}, local_per_rank={local_batch_size}, "
        f"world_size={world_size}")

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=local_batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        split_strategy=args.split_strategy,
        split_time_col=args.split_time_col,
        seq_sampling_strategy=args.seq_sampling_strategy,
        seq_recent_len=args.seq_recent_len,
        use_item_seq_match_feats=args.use_item_seq_match_feats,
        seq_match_fids=args.seq_match_fids,
        seq_match_recent_windows=args.seq_match_recent_windows,
        use_long_history_summary=args.use_long_history_summary,
        use_long_history_summary_v2=args.use_long_history_summary_v2,
        long_history_windows=args.long_history_windows,
        long_history_v2_short_windows=args.long_history_v2_short_windows,
        use_seq_activity_feats=args.use_seq_activity_feats,
        seq_activity_log_scale=args.seq_activity_log_scale,
        use_profile_seq_cross_feats=args.use_profile_seq_cross_feats,
        profile_seq_cross_preset=args.profile_seq_cross_preset,
        profile_seq_cross_pairs=args.profile_seq_cross_pairs,
        profile_seq_cross_recent_windows=args.profile_seq_cross_recent_windows,
        use_abs_time_user_int_feats=args.use_abs_time_user_int_feats,
        abs_time_timezone=args.abs_time_timezone,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
        dense_stats_path=args.dense_stats_path or None,
        dense_norm_type=args.dense_norm_type,
        use_cont_time_feats=args.use_cont_time_feats,
        rel_time_feat_dim=args.time_feat_dim,
        use_din_item_id_target=args.use_din_item_id_target,
        din_item_id_hash_buckets=args.din_item_id_hash_buckets,
        distributed_rank=rank,
        distributed_world_size=world_size if distributed else 1,
        sparse_frequency_state=sparse_frequency_state,
        sparse_policy=args.sparse_policy,
        use_lowfreq_dropout=args.use_lowfreq_dropout,
        lowfreq_dropout_count1=args.lowfreq_dropout_count1,
        lowfreq_dropout_count5=args.lowfreq_dropout_count5,
        lowfreq_dropout_count20=args.lowfreq_dropout_count20,
        lowfreq_dropout_high=args.lowfreq_dropout_high,
        use_freq_bucket_embedding=args.use_freq_bucket_embedding,
        freq_bucket_boundaries=args.freq_bucket_boundaries,
        multi_value_pool=args.multi_value_pool,
        lowfreq_remap=args.lowfreq_remap,
        sparse_min_id_freq=args.sparse_min_id_freq,
        lowfreq_hash_buckets=args.lowfreq_hash_buckets,
        feature_semantics=feature_semantics,
    )

    # ---- NS groups ----
    user_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)
    }
    item_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)
    }
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]
    if args.use_abs_time_user_int_feats:
        grouped = {idx for group in user_ns_groups for idx in group}
        appended = []
        for fid, _ in ABS_TIME_USER_INT_FEATURES:
            idx = user_fid_to_idx.get(fid)
            if idx is not None and idx not in grouped:
                user_ns_groups.append([idx])
                grouped.add(idx)
                appended.append(fid)
        if appended:
            logging.info("Appended abs-time user_int singleton NS groups: %s", appended)

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)

    _resolve_rank_mixer_width(args, pcvr_dataset, user_ns_groups, item_ns_groups)

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "user_int_feature_ids": pcvr_dataset.user_int_schema.feature_ids,
        "item_int_feature_ids": pcvr_dataset.item_int_schema.feature_ids,
        "seq_feature_ids": pcvr_dataset.sideinfo_fids,
        "seq_field_prefixes": pcvr_dataset._seq_prefix,
        "seq_numeric_dims": pcvr_dataset.seq_numeric_dims,
        "user_dense_feature_specs": pcvr_dataset.user_dense_schema.entries,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "ffn_type": args.ffn_type,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_recent_side": args.seq_recent_side,
        "longer_topk_mode": args.longer_topk_mode,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_user_dense_mask": args.use_user_dense_mask,
        "dense_encoder_type": args.dense_encoder_type,
        "aligned_user_fids": args.aligned_user_fids,
        "aligned_hidden": args.aligned_hidden,
        "aligned_fusion_type": args.aligned_fusion_type,
        "aligned_log_value_fids": args.aligned_log_value_fids,
        "aligned_value_log_scale": args.aligned_value_log_scale,
        "aligned_value_clip": args.aligned_value_clip,
        "aligned_pooling": args.aligned_pooling,
        "aligned_simple_scale": args.aligned_simple_scale,
        "aligned_dense_token_mode": args.aligned_dense_token_mode,
        "use_pair_tokens": args.use_pair_tokens,
        "pair_user_fids": args.pair_user_fids,
        "pair_token_groups": args.pair_token_groups,
        "pair_pooling": args.pair_pooling,
        "pair_value_log_scale": args.pair_value_log_scale,
        "pair_value_clip": args.pair_value_clip,
        "pair_value_weight_mode": args.pair_value_weight_mode,
        "pair_gate_init": args.pair_gate_init,
        "pair_merge_groups": args.pair_merge_groups,
        "pair_keep_user_int_path": args.pair_keep_user_int_path,
        "pair_fuse_with_user_dense": args.pair_fuse_with_user_dense,
        "pair_dense_fusion_beta": args.pair_dense_fusion_beta,
        "use_cont_time_feats": args.use_cont_time_feats,
        "time_feat_dim": args.time_feat_dim,
        "use_din_aux": args.use_din_aux,
        "din_hidden_mult": args.din_hidden_mult,
        "use_new_din": args.use_new_din,
        "new_din_fusion": args.new_din_fusion,
        "new_din_hidden_mult": args.new_din_hidden_mult,
        "new_din_domain_gate": args.new_din_domain_gate,
        "new_din_detach_target": args.new_din_detach_target,
        "use_din_item_id_target": args.use_din_item_id_target,
        "din_item_id_hash_buckets": args.din_item_id_hash_buckets,
        "din_item_id_target_mode": args.din_item_id_target_mode,
        "din_item_id_target_gate_init": args.din_item_id_target_gate_init,
        "use_global_context_residual": args.use_global_context_residual,
        "use_global_context_token": args.use_global_context_token,
        "global_context_gate_init": args.global_context_gate_init,
        "use_ue_item_cross": args.use_ue_item_cross,
        "ue_item_cross_mode": args.ue_item_cross_mode,
        "ue_item_cross_formula": args.ue_item_cross_formula,
        "ue_item_cross_user_dense_fids": args.ue_item_cross_user_dense_fids,
        "ue_item_cross_gate_init": args.ue_item_cross_gate_init,
        "use_ns_output_fusion": args.use_ns_output_fusion,
        "ns_output_fusion_gate_init": args.ns_output_fusion_gate_init,
        "use_item_target_in_qgen": args.use_item_target_in_qgen,
        "use_ns_self_attn": args.use_ns_self_attn,
        "num_cross_layers": args.num_cross_layers,
        "cross_low_rank": args.cross_low_rank,
        "cross_dropout": args.cross_dropout,
        "use_se_net": args.use_se_net,
        "se_reduction": args.se_reduction,
        "se_gate_init": args.se_gate_init,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "multi_value_pool": args.multi_value_pool,
        "use_freq_bucket_embedding": args.use_freq_bucket_embedding,
        "freq_bucket_boundaries": args.freq_bucket_boundaries,
        "freq_bucket_dim": args.freq_bucket_dim,
    }

    base_model = PCVRHyFormer(**model_args).to(args.device)
    if sparse_frequency_state is not None:
        validation = base_model.validate_sparse_frequency_state(
            sparse_frequency_state,
            schema_hash=compute_schema_hash(schema_path),
            seq_max_lens=seq_max_lens,
        )
        logging.info(
            "Sparse registry validation passed: "
            f"checked_fields={validation['checked_fields']}, "
            f"extra_fields={len(validation['extra_fields'])}")
    model = base_model
    if distributed:
        model = DistributedDataParallel(
            base_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=args.seq_encoder_type == 'longer',
        )
    forward_model = model
    if args.use_compile:
        if not hasattr(torch, 'compile'):
            logging.warning("torch.compile is not available in this PyTorch build; "
                            "continuing with eager forward")
        else:
            try:
                torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
                logging.info("torch.compile: skip CUDAGraph capture for dynamic shapes")
            except (AttributeError, RuntimeError):
                logging.info("torch.compile: dynamic CUDAGraph skip config is unavailable")
            logging.info(f"Compiling training forward with torch.compile(mode={args.compile_mode})")
            forward_model = torch.compile(model, mode=args.compile_mode)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = base_model.num_ns
    T = args.num_queries * num_sequences + num_ns
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in base_model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        forward_model=forward_model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        warmup_steps=args.warmup_steps,
        dense_weight_decay=args.dense_weight_decay,
        dense_lr_schedule=args.dense_lr_schedule,
        dense_min_lr_ratio=args.dense_min_lr_ratio,
        dense_lr_decay_epochs=args.dense_lr_decay_epochs,
        sparse_lr=args.sparse_lr,
        sparse_warmup_steps=args.sparse_warmup_steps,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        sparse_policy=args.sparse_policy,
        row_reset_max_count=args.row_reset_max_count,
        row_reset_period=args.row_reset_period,
        sparse_frequency_state=sparse_frequency_state,
        sparse_freq_state_path=args.sparse_freq_state_path or None,
        sparse_policy_path=args.sparse_policy_path or None,
        dense_clip_norm=args.dense_clip_norm,
        sparse_clip_norm=args.sparse_clip_norm,
        use_sparse_row_norm_clip=args.use_sparse_row_norm_clip,
        row_norm_count5=args.row_norm_count5,
        row_norm_count20=args.row_norm_count20,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        progress_update_every=args.progress_update_every,
        progress_min_interval=args.progress_min_interval,
        progress_bar=args.progress_bar,
        train_log_mode=args.train_log_mode,
        best_checkpoint_mode=args.best_checkpoint_mode,
        train_config=vars(args),
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        amp_dtype=args.amp_dtype,
        save_training_state=args.save_training_state,
        erank_log_every=args.erank_log_every,
        erank_sample_size=args.erank_sample_size,
        erank_log_valid_batches=args.erank_log_valid_batches,
        ema_decay=args.ema_decay,
        ema_scope=args.ema_scope,
    )

    try:
        if args.resume_from:
            try:
                loaded_resume_path = trainer.load_training_state(args.resume_from)
                logging.info(
                    "Training initialization: restored full training state "
                    f"from {loaded_resume_path} (requested resume_from="
                    f"{args.resume_from!r}).")
            except FileNotFoundError as exc:
                if not args.resume_missing_ok:
                    raise
                logging.warning(
                    "Training initialization: resume requested but no full "
                    "training state was found; falling back to scratch "
                    f"initialization because --resume_missing_ok is set. "
                    f"resume_from={args.resume_from!r}; error={exc}")
            finally:
                if distributed and dist.is_available() and dist.is_initialized():
                    dist.barrier()
        else:
            logging.info(
                "Training initialization: no resume_from provided; "
                "starting from scratch initialized weights.")
        trainer.train()
    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
