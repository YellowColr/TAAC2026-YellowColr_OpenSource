"""PCVRHyFormer inference script (uploaded by the contestant into the
evaluation container).

Model construction mirrors ``train.py``: we rebuild the model from
``schema.json`` + ``ns_groups.json`` + ``train_config.json``. All model
hyperparameters are resolved first from the ckpt directory's
``train_config.json`` (written by ``trainer.py`` when saving a checkpoint),
falling back to ``_FALLBACK_MODEL_CFG`` below (which must stay consistent
with the CLI defaults in ``train.py``).

Only the Parquet data format is supported.

Environment variables:
    MODEL_OUTPUT_PATH  Checkpoint directory (points at the ``global_step``
                       sub-directory containing ``model.pt`` / ``train_config.json``).
    EVAL_DATA_PATH     Test data directory (*.parquet + schema.json).
    EVAL_RESULT_PATH   Directory for the generated ``predictions.json``.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FeatureSchema, PCVRParquetDataset, NUM_TIME_BUCKETS
from model import PCVRHyFormer, ModelInput
from sparse_frequency import (
    compute_schema_hash,
    load_sparse_frequency_state,
    parse_seq_max_lens,
)
from feature_semantics import FeatureSemantics
from synthetic_features import (
    ABS_TIME_HOUR_USER_INT_FID,
    ABS_TIME_USER_INT_FEATURES,
    ABS_TIME_WEEKDAY_USER_INT_FID,
    abs_time_user_int_vocab_size,
    build_abs_time_user_int_matrix,
)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)


# Fallback values used only when ``train_config.json`` is missing from the
# ckpt directory.
#
# These MUST match the argparse defaults in ``train.py``; otherwise once the
# fallback path is actually taken the built model will shape-mismatch the
# saved state_dict.
#
# Special note on ``num_time_buckets``: this value is strictly determined by
# ``dataset.BUCKET_BOUNDARIES`` and is NOT an independent hyperparameter.
# When the feature is enabled we therefore use the constant exposed by the
# dataset module; ``0`` means disabled.
_FALLBACK_MODEL_CFG = {
    'd_model': 64,
    'emb_dim': 64,
    'num_queries': 1,
    'num_hyformer_blocks': 2,
    'num_heads': 4,
    'seq_encoder_type': 'transformer',
    'hidden_mult': 4,
    'ffn_type': 'gelu',
    'dropout_rate': 0.01,
    'seq_top_k': 50,
    'seq_recent_side': 'head',
    'longer_topk_mode': 'recent',
    'seq_causal': False,
    'action_num': 1,
    'num_time_buckets': NUM_TIME_BUCKETS,
    'rank_mixer_mode': 'full',
    'use_user_dense_mask': False,
    'use_rope': False,
    'rope_base': 10000.0,
    'emb_skip_threshold': 0,
    'seq_id_threshold': 10000,
    'ns_tokenizer_type': 'rankmixer',
    'user_ns_tokens': 0,
    'item_ns_tokens': 0,
    'dense_encoder_type': 'linear',
    'aligned_user_fids': '',
    'aligned_hidden': 32,
    'aligned_fusion_type': 'field',
    'aligned_log_value_fids': '',
    'aligned_value_log_scale': 16.0,
    'aligned_value_clip': 8.0,
    'aligned_pooling': 'attention',
    'aligned_simple_scale': 0.2,
    'aligned_dense_token_mode': 'all',
    'use_pair_tokens': False,
    'pair_user_fids': '62,63,64,65,66,89,90,91',
    'pair_token_groups': '62,63,64,65,66;89,90,91',
    'pair_pooling': 'freq_weighted',
    'pair_value_log_scale': 16.0,
    'pair_value_clip': 8.0,
    'pair_value_weight_mode': 'log_norm',
    'pair_gate_init': -2.0,
    'pair_merge_groups': False,
    'pair_keep_user_int_path': False,
    'pair_fuse_with_user_dense': False,
    'pair_dense_fusion_beta': 0.2,
    'use_cont_time_feats': False,
    'time_feat_dim': 4,
    'use_din_aux': False,
    'din_hidden_mult': 2,
    'use_new_din': False,
    'new_din_fusion': 'output',
    'new_din_hidden_mult': 2,
    'new_din_domain_gate': True,
    'new_din_detach_target': False,
    'use_din_item_id_target': False,
    'din_item_id_hash_buckets': 262144,
    'din_item_id_target_mode': 'residual',
    'din_item_id_target_gate_init': -2.0,
    'use_global_context_residual': False,
    'use_global_context_token': False,
    'global_context_gate_init': -3.0,
    'use_ue_item_cross': False,
    'ue_item_cross_mode': 'residual',
    'ue_item_cross_formula': 'rich',
    'ue_item_cross_user_dense_fids': '61,87',
    'ue_item_cross_gate_init': -2.0,
    'use_ns_output_fusion': False,
    'ns_output_fusion_gate_init': -2.0,
    'use_item_target_in_qgen': False,
    'use_ns_self_attn': False,
    'num_cross_layers': 0,
    'cross_low_rank': 64,
    'cross_dropout': 0.1,
    'use_se_net': False,
    'se_reduction': 2,
    'se_gate_init': -2.0,
    'multi_value_pool': 'mean',
    'use_freq_bucket_embedding': False,
    'freq_bucket_boundaries': '1,5,20,100,1000',
    'freq_bucket_dim': 8,
}

_FALLBACK_SEQ_MAX_LENS = 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'
_FALLBACK_BATCH_SIZE = 256
_FALLBACK_NUM_WORKERS = 16


# Hyperparameter keys used to build the model. Everything else in
# ``train_config.json`` is ignored when constructing ``PCVRHyFormer``.
_MODEL_CFG_KEYS = list(_FALLBACK_MODEL_CFG.keys())


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build ``feature_specs = [(vocab_size, offset, length), ...]`` in the
    order of ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def _parse_seq_max_lens(sml_str: str) -> Dict[str, int]:
    """Parse a string like ``'seq_a:256,seq_b:256,...'`` into a dict."""
    seq_max_lens: Dict[str, int] = {}
    for pair in sml_str.split(','):
        k, v = pair.split(':')
        seq_max_lens[k.strip()] = int(v.strip())
    return seq_max_lens


def load_train_config(model_dir: str) -> Dict[str, Any]:
    """Load ``train_config.json`` from the ckpt directory.

    Returns an empty dict (which triggers fallback resolution) if the file is
    not present.
    """
    train_config_path = os.path.join(model_dir, 'train_config.json')
    if os.path.exists(train_config_path):
        with open(train_config_path, 'r') as f:
            cfg = json.load(f)
        logging.info(f"Loaded train_config from {train_config_path}")
        return cfg
    logging.warning(
        f"train_config.json not found in {model_dir}, "
        f"falling back to hardcoded defaults. "
        f"Shape mismatch may occur if training used non-default hyperparameters.")
    return {}


def _resolve_sidecar_path(path_value: Optional[str], model_dir: str) -> Optional[str]:
    if not path_value:
        return None
    local_candidate = os.path.join(model_dir, os.path.basename(path_value))
    if os.path.exists(local_candidate):
        return local_candidate
    return path_value


def resolve_model_cfg(train_config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract model hyperparameters from ``train_config``; missing keys fall
    back to ``_FALLBACK_MODEL_CFG``.

    Special handling for ``num_time_buckets``: it is not exposed on the CLI
    as an independent hyperparameter; the bucket count is uniquely determined
    by the length of ``dataset.BUCKET_BOUNDARIES``. Resolution order:

      1) ``train_config`` contains ``num_time_buckets`` directly (legacy ckpt)
         -> use that value;
      2) ``train_config`` contains ``use_time_buckets`` (new-style training)
         -> derive as ``NUM_TIME_BUCKETS`` or ``0``;
      3) neither is present -> fall back to ``_FALLBACK_MODEL_CFG[...]``.
    """
    cfg: Dict[str, Any] = {}
    for key in _MODEL_CFG_KEYS:
        if key == 'num_time_buckets':
            if 'num_time_buckets' in train_config:
                cfg[key] = train_config['num_time_buckets']
            elif 'use_time_buckets' in train_config:
                cfg[key] = NUM_TIME_BUCKETS if train_config['use_time_buckets'] else 0
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
                logging.warning(
                    f"train_config missing both 'num_time_buckets' and 'use_time_buckets', "
                    f"using fallback = {cfg[key]}")
            continue

        if key in train_config:
            cfg[key] = train_config[key]
        else:
            cfg[key] = _FALLBACK_MODEL_CFG[key]
            logging.warning(
                f"train_config missing '{key}', using fallback = {cfg[key]}")
    return cfg


def build_model(
    dataset: PCVRParquetDataset,
    model_cfg: Dict[str, Any],
    ns_groups_json: Optional[str] = None,
    device: str = 'cpu',
) -> PCVRHyFormer:
    """Construct a ``PCVRHyFormer`` from the dataset schema, an NS-groups JSON,
    and a resolved ``model_cfg`` dict.

    Args:
        dataset: a ``PCVRParquetDataset`` providing the feature schema.
        model_cfg: resolved model hyperparameters, typically the output of
            ``resolve_model_cfg``.
        ns_groups_json: path to the NS-groups JSON file, or ``None`` / empty
            string to disable it (each feature becomes its own singleton group).
        device: torch device.
    """
    # NS grouping. The JSON schema uses *fid* (feature id) values; convert
    # them to positional indices into ``user_int_schema.entries`` /
    # ``item_int_schema.entries`` so ``GroupNSTokenizer`` /
    # ``RankMixerNSTokenizer`` can index ``feature_specs`` directly. This is
    # the same conversion ``train.py`` performs when loading the JSON; doing
    # it here keeps infer.py symmetric with training.
    user_ns_groups: List[List[int]]
    item_ns_groups: List[List[int]]
    if ns_groups_json and os.path.exists(ns_groups_json):
        logging.info(f"Loading NS groups from {ns_groups_json}")
        with open(ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
        }
        item_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)
        }
        try:
            user_ns_groups = [
                [user_fid_to_idx[f] for f in fids]
                for fids in ns_groups_cfg['user_ns_groups'].values()
            ]
            item_ns_groups = [
                [item_fid_to_idx[f] for f in fids]
                for fids in ns_groups_cfg['item_ns_groups'].values()
            ]
        except KeyError as exc:
            raise KeyError(
                f"NS-groups JSON references fid {exc.args[0]} which is not "
                f"present in the checkpoint's schema.json. The ns_groups.json "
                f"and schema.json must come from the same training run."
            ) from exc
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]
    user_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
    }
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

    # Feature specs.
    user_int_feature_specs = build_feature_specs(
        dataset.user_int_schema, dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        dataset.item_int_schema, dataset.item_int_vocab_sizes)

    logging.info(f"Building PCVRHyFormer with cfg: {model_cfg}")
    model = PCVRHyFormer(
        user_int_feature_specs=user_int_feature_specs,
        item_int_feature_specs=item_int_feature_specs,
        user_dense_dim=dataset.user_dense_schema.total_dim,
        item_dense_dim=dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=dataset.seq_domain_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        user_int_feature_ids=dataset.user_int_schema.feature_ids,
        item_int_feature_ids=dataset.item_int_schema.feature_ids,
        seq_feature_ids=dataset.sideinfo_fids,
        seq_field_prefixes=dataset._seq_prefix,
        seq_numeric_dims=dataset.seq_numeric_dims,
        user_dense_feature_specs=dataset.user_dense_schema.entries,
        **model_cfg,
    ).to(device)

    return model


def load_model_state_strict(
    model: nn.Module,
    ckpt_path: str,
    device: str,
) -> None:
    """Strictly load ``state_dict``; any missing/unexpected key fails fast
    with a diagnostic message.
    """
    state_dict = torch.load(ckpt_path, map_location=device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        logging.error(
            "Failed to load state_dict in strict mode. This usually means the "
            "model constructed by build_model does NOT match the checkpoint. "
            "Check that train_config.json in the ckpt dir is present and matches "
            "the training hyperparameters.")
        raise e


def _abs_time_value_label(fid: int, ids: np.ndarray) -> List[int]:
    values = ids.astype(np.int64, copy=False)
    if int(fid) == ABS_TIME_HOUR_USER_INT_FID:
        return [int(x) - 1 for x in values.tolist()]
    if int(fid) == ABS_TIME_WEEKDAY_USER_INT_FID:
        return [int(x) for x in values.tolist()]
    return [int(x) for x in values.tolist()]


def _abs_time_name(fid: int) -> str:
    if int(fid) == ABS_TIME_HOUR_USER_INT_FID:
        return 'hour'
    if int(fid) == ABS_TIME_WEEKDAY_USER_INT_FID:
        return 'weekday'
    return str(fid)


def _empty_abs_time_counts() -> Dict[str, np.ndarray]:
    counts: Dict[str, np.ndarray] = {}
    for fid, vocab_size in ABS_TIME_USER_INT_FEATURES:
        counts[f'user_int_feats_{int(fid)}'] = np.zeros(
            int(vocab_size) + 1, dtype=np.int64)
    return counts


def _update_abs_time_counts(
    counts: Dict[str, np.ndarray],
    timestamps: Any,
    timezone: str,
) -> None:
    if timestamps is None:
        return
    if isinstance(timestamps, torch.Tensor):
        ts = timestamps.detach().cpu().numpy()
    else:
        ts = np.asarray(timestamps)
    if ts.size == 0:
        return
    features = build_abs_time_user_int_matrix(
        ts.reshape(-1).astype(np.int64, copy=False),
        timezone,
    )
    for col, (fid, vocab_size) in enumerate(ABS_TIME_USER_INT_FEATURES):
        field_key = f'user_int_feats_{int(fid)}'
        ids = features[:, col]
        valid = ids[(ids >= 1) & (ids <= int(vocab_size))]
        if valid.size == 0:
            continue
        bincount = np.bincount(valid, minlength=int(vocab_size) + 1)
        counts[field_key][:int(vocab_size) + 1] += bincount[:int(vocab_size) + 1]


def _log_abs_time_coverage(
    label: str,
    counts_by_field: Optional[Dict[str, Any]],
    reference_counts_by_field: Optional[Dict[str, Any]] = None,
) -> None:
    if not counts_by_field:
        logging.info("Abs-time %s coverage unavailable.", label)
        return

    for fid, _ in ABS_TIME_USER_INT_FEATURES:
        field_key = f'user_int_feats_{int(fid)}'
        vocab_size = abs_time_user_int_vocab_size(field_key)
        arr = counts_by_field.get(field_key) if counts_by_field is not None else None
        if arr is None or vocab_size is None:
            logging.info("Abs-time %s %s coverage unavailable.", label, field_key)
            continue

        arr = np.asarray(arr)
        valid_counts = arr[1:int(vocab_size) + 1]
        observed_ids = np.flatnonzero(valid_counts > 0) + 1
        missing_ids = np.flatnonzero(valid_counts == 0) + 1
        total = int(valid_counts.astype(np.int64, copy=False).sum())
        coverage = float(observed_ids.size / max(int(vocab_size), 1))

        eval_only_ids = np.empty(0, dtype=np.int64)
        if reference_counts_by_field:
            ref_arr = reference_counts_by_field.get(field_key)
            if ref_arr is not None:
                ref_arr = np.asarray(ref_arr)
                ref_counts = ref_arr[1:int(vocab_size) + 1]
                ref_observed = ref_counts > 0
                eval_only_ids = np.flatnonzero((valid_counts > 0) & ~ref_observed) + 1

        logging.info(
            "Abs-time %s %s coverage: observed=%d/%d (%.3f), total=%d, "
            "observed_values=%s, missing_values=%s, eval_only_values=%s",
            label,
            _abs_time_name(int(fid)),
            int(observed_ids.size),
            int(vocab_size),
            coverage,
            total,
            _abs_time_value_label(int(fid), observed_ids),
            _abs_time_value_label(int(fid), missing_ids),
            _abs_time_value_label(int(fid), eval_only_ids),
        )


def get_ckpt_path() -> Optional[str]:
    """Locate the model state_dict inside ``$MODEL_OUTPUT_PATH``.

    Resume state files also use ``.pt`` and may live next to ``model.pt``.
    Inference must load the exported model weights, not the full training
    state that contains optimizer/scaler metadata.
    """
    ckpt_path = os.environ.get("MODEL_OUTPUT_PATH")
    if not ckpt_path:
        return None
    model_path = os.path.join(ckpt_path, "model.pt")
    if os.path.exists(model_path):
        return model_path
    ignored = {"training_state.pt", "latest_training_state.pt"}
    for item in os.listdir(ckpt_path):
        if item.endswith(".pt") and item not in ignored:
            return os.path.join(ckpt_path, item)
    return None


def _batch_to_model_input(
    batch: Dict[str, Any],
    device: str,
) -> ModelInput:
    """Convert a batch dict to ``ModelInput``, handling dynamic seq domains."""
    device_batch: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            device_batch[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            device_batch[k] = {
                sub_k: (
                    sub_v.to(device, non_blocking=True)
                    if isinstance(sub_v, torch.Tensor) else sub_v
                )
                for sub_k, sub_v in v.items()
            }
        else:
            device_batch[k] = v

    seq_domains = device_batch['_seq_domains']
    seq_data: Dict[str, torch.Tensor] = {}
    seq_lens: Dict[str, torch.Tensor] = {}
    seq_time_buckets: Dict[str, torch.Tensor] = {}
    seq_rel_time_feats: Dict[str, torch.Tensor] = {}
    seq_freq_by_domain: Dict[str, torch.Tensor] = {}
    seq_freq_bucket_by_domain: Dict[str, torch.Tensor] = {}
    seq_numeric_feats: Dict[str, torch.Tensor] = {}
    seq_numeric_masks: Dict[str, torch.Tensor] = {}
    for domain in seq_domains:
        seq_data[domain] = device_batch[domain]
        seq_lens[domain] = device_batch[f'{domain}_len']
        B, _, L = device_batch[domain].shape
        seq_time_buckets[domain] = device_batch.get(
            f'{domain}_time_bucket',
            torch.zeros(B, L, dtype=torch.long, device=device))
        if f'{domain}_rel_time_feats' in device_batch:
            seq_rel_time_feats[domain] = device_batch[f'{domain}_rel_time_feats']
        if f'{domain}_freq' in device_batch:
            seq_freq_by_domain[domain] = device_batch[f'{domain}_freq']
        if f'{domain}_freq_bucket' in device_batch:
            seq_freq_bucket_by_domain[domain] = device_batch[f'{domain}_freq_bucket']
        if f'{domain}_numeric_feats' in device_batch:
            seq_numeric_feats[domain] = device_batch[f'{domain}_numeric_feats']
        if f'{domain}_numeric_mask' in device_batch:
            seq_numeric_masks[domain] = device_batch[f'{domain}_numeric_mask']
    if not seq_freq_by_domain and isinstance(device_batch.get('seq_freq_by_domain'), dict):
        seq_freq_by_domain = device_batch['seq_freq_by_domain']
    if (
        not seq_freq_bucket_by_domain
        and isinstance(device_batch.get('seq_freq_bucket_by_domain'), dict)
    ):
        seq_freq_bucket_by_domain = device_batch['seq_freq_bucket_by_domain']

    return ModelInput(
        user_int_feats=device_batch['user_int_feats'],
        item_int_feats=device_batch['item_int_feats'],
        user_dense_feats=device_batch['user_dense_feats'],
        user_dense_valid_mask=device_batch.get(
            'user_dense_valid_mask',
            torch.ones_like(device_batch['user_dense_feats'])),
        item_dense_feats=device_batch['item_dense_feats'],
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_time_buckets,
        seq_rel_time_feats=seq_rel_time_feats or None,
        user_int_freq=device_batch.get('user_int_freq'),
        item_int_freq=device_batch.get('item_int_freq'),
        seq_freq_by_domain=seq_freq_by_domain or None,
        user_int_freq_bucket=device_batch.get('user_int_freq_bucket'),
        item_int_freq_bucket=device_batch.get('item_int_freq_bucket'),
        seq_freq_bucket_by_domain=seq_freq_bucket_by_domain or None,
        seq_numeric_feats=seq_numeric_feats or None,
        seq_numeric_masks=seq_numeric_masks or None,
        din_item_id_hash=device_batch.get('din_item_id_hash'),
    )


def main() -> None:
    # ---- Read environment variables ----
    model_dir = os.environ.get('MODEL_OUTPUT_PATH')
    data_dir = os.environ.get('EVAL_DATA_PATH')
    result_dir = os.environ.get('EVAL_RESULT_PATH')

    os.makedirs(result_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- Schema: prefer the one from model_dir (to exactly match training);
    #      fall back to the one in data_dir if missing. ----
    schema_path = os.path.join(model_dir, 'schema.json')
    if not os.path.exists(schema_path):
        schema_path = os.path.join(data_dir, 'schema.json')
    logging.info(f"Using schema: {schema_path}")

    # ---- Load train_config.json (single source of truth for all hyperparams) ----
    train_config = load_train_config(model_dir)

    # ---- Parse seq_max_lens ----
    sml_str = train_config.get('seq_max_lens', _FALLBACK_SEQ_MAX_LENS)
    seq_max_lens = _parse_seq_max_lens(sml_str)
    logging.info(f"seq_max_lens: {seq_max_lens}")

    feature_semantics = FeatureSemantics.from_sources(
        preset=train_config.get('feature_semantics_preset', 'none'),
        config_path=_resolve_sidecar_path(
            train_config.get('feature_semantics_config', ''), model_dir) or '',
        sparse_value_encoding=train_config.get('sparse_value_encoding', 'legacy'),
        numeric_int_mode=train_config.get('numeric_int_mode', 'off'),
        numeric_user_int_fids=train_config.get('numeric_user_int_fids', ''),
        numeric_item_int_fids=train_config.get('numeric_item_int_fids', ''),
        seq_numeric_mode=train_config.get('seq_numeric_mode', 'off'),
        seq_numeric_fids=train_config.get('seq_numeric_fids', ''),
        use_item_id_hash=train_config.get('use_item_id_hash', False),
        item_id_hash_buckets=int(train_config.get('item_id_hash_buckets', 262144)),
        item_id_feature_id=int(train_config.get('item_id_feature_id', 1000000)),
        numeric_log_scale=float(train_config.get('numeric_log_scale', 16.0)),
        numeric_clip_value=float(train_config.get('numeric_clip_value', 8.0)),
    )
    logging.info(
        "Feature semantics: %s",
        json.dumps(feature_semantics.to_manifest(), sort_keys=True),
    )

    sparse_policy = train_config.get('sparse_policy', 'table_reset')
    needs_sparse_frequency = (
        sparse_policy in {'stats', 'row_reset', 'full'}
        or train_config.get('use_lowfreq_dropout', False)
        or train_config.get('use_sparse_row_norm_clip', False)
        or train_config.get('use_freq_bucket_embedding', False)
        or train_config.get('multi_value_pool', 'mean') == 'freq_weighted'
        or train_config.get('lowfreq_remap', 'none') != 'none'
    )
    sparse_state = None
    if needs_sparse_frequency:
        sparse_freq_path = _resolve_sidecar_path(
            train_config.get('sparse_freq_state_path'), model_dir)
        sparse_policy_path = _resolve_sidecar_path(
            train_config.get('sparse_policy_path'), model_dir)
        if not sparse_freq_path:
            raise FileNotFoundError(
                "Sparse frequency sidecar is required by checkpoint config")
        sparse_state = load_sparse_frequency_state(
            sparse_freq_path,
            sparse_policy_path,
        )

    # ---- Data loading: reuse batch_size / num_workers from training config ----
    batch_size = int(train_config.get('batch_size', _FALLBACK_BATCH_SIZE))
    num_workers = int(train_config.get('num_workers', _FALLBACK_NUM_WORKERS))
    dense_stats_path = _resolve_sidecar_path(
        train_config.get('dense_stats_path'), model_dir)

    test_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        dense_stats_path=dense_stats_path,
        dense_norm_type=train_config.get('dense_norm_type', 'none'),
        seq_sampling_strategy=train_config.get('seq_sampling_strategy', 'recent'),
        seq_recent_len=int(train_config.get('seq_recent_len', 128)),
        use_item_seq_match_feats=train_config.get('use_item_seq_match_feats', False),
        seq_match_fids=train_config.get('seq_match_fids', ''),
        seq_match_recent_windows=train_config.get('seq_match_recent_windows', '50,200'),
        use_long_history_summary=train_config.get('use_long_history_summary', False),
        use_long_history_summary_v2=train_config.get('use_long_history_summary_v2', False),
        long_history_windows=train_config.get('long_history_windows', '86400,604800,2592000'),
        long_history_v2_short_windows=train_config.get(
            'long_history_v2_short_windows', '3600,21600'),
        use_seq_activity_feats=train_config.get('use_seq_activity_feats', False),
        seq_activity_log_scale=float(train_config.get('seq_activity_log_scale', 10.0)),
        use_profile_seq_cross_feats=train_config.get('use_profile_seq_cross_feats', False),
        profile_seq_cross_preset=train_config.get('profile_seq_cross_preset', 'min'),
        profile_seq_cross_pairs=train_config.get('profile_seq_cross_pairs', ''),
        profile_seq_cross_recent_windows=train_config.get(
            'profile_seq_cross_recent_windows', '16,64,256'),
        use_abs_time_user_int_feats=train_config.get('use_abs_time_user_int_feats', False),
        abs_time_timezone=train_config.get('abs_time_timezone', 'utc'),
        use_cont_time_feats=train_config.get('use_cont_time_feats', False),
        rel_time_feat_dim=int(train_config.get('time_feat_dim', 4)),
        use_din_item_id_target=train_config.get('use_din_item_id_target', False),
        din_item_id_hash_buckets=int(
            train_config.get('din_item_id_hash_buckets', 262144)),
        is_training=False,
        sparse_frequency_state=sparse_state,
        sparse_policy=sparse_policy,
        use_lowfreq_dropout=train_config.get('use_lowfreq_dropout', False),
        lowfreq_dropout_count1=float(train_config.get('lowfreq_dropout_count1', 0.30)),
        lowfreq_dropout_count5=float(train_config.get('lowfreq_dropout_count5', 0.20)),
        lowfreq_dropout_count20=float(train_config.get('lowfreq_dropout_count20', 0.10)),
        lowfreq_dropout_high=float(train_config.get('lowfreq_dropout_high', 0.02)),
        use_freq_bucket_embedding=train_config.get('use_freq_bucket_embedding', False),
        freq_bucket_boundaries=train_config.get('freq_bucket_boundaries', '1,5,20,100,1000'),
        multi_value_pool=train_config.get('multi_value_pool', 'mean'),
        lowfreq_remap=train_config.get('lowfreq_remap', 'none'),
        sparse_min_id_freq=int(train_config.get('sparse_min_id_freq', 3)),
        lowfreq_hash_buckets=int(train_config.get('lowfreq_hash_buckets', 1024)),
        feature_semantics=feature_semantics,
    )
    total_test_samples = test_dataset.num_rows
    logging.info(f"Total test samples: {total_test_samples}")

    use_abs_time_user_int_feats = bool(
        train_config.get('use_abs_time_user_int_feats', False))
    abs_time_timezone = train_config.get('abs_time_timezone', 'utc')
    abs_time_eval_counts = (
        _empty_abs_time_counts() if use_abs_time_user_int_feats else None)

    # ---- Build model: every structural hyperparameter is resolved from train_config ----
    model_cfg = resolve_model_cfg(train_config)

    # ns_groups_json also comes from training config (e.g. run.sh may have
    # passed an empty string to disable it). When trainer.py has copied the
    # JSON into the ckpt dir, train_config records just the basename, so try
    # resolving against ``model_dir`` first before honoring the raw (possibly
    # absolute) path as a fallback.
    ns_groups_json = train_config.get('ns_groups_json', None)
    ns_groups_json = _resolve_sidecar_path(ns_groups_json, model_dir)

    model = build_model(
        test_dataset,
        model_cfg=model_cfg,
        ns_groups_json=ns_groups_json,
        device=device,
    )

    if sparse_state is not None:
        validation = model.validate_sparse_frequency_state(
            sparse_state,
            schema_hash=compute_schema_hash(schema_path),
            seq_max_lens=parse_seq_max_lens(seq_max_lens),
        )
        logging.info(
            "Sparse registry validation passed: "
            f"checked_fields={validation['checked_fields']}, "
            f"extra_fields={len(validation['extra_fields'])}")

    if use_abs_time_user_int_feats:
        train_counts = (sparse_state or {}).get('counts') if sparse_state else None
        _log_abs_time_coverage("Train(sidecar)", train_counts)

    # ---- Strictly load weights ----
    ckpt_path = get_ckpt_path()
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No *.pt file found under MODEL_OUTPUT_PATH={model_dir!r}. "
            f"The directory contains: {os.listdir(model_dir) if model_dir and os.path.isdir(model_dir) else 'N/A'}. "
            "This typically means the training job wrote only the sidecar "
            "files (schema.json / train_config.json) for this step but did "
            "not persist model.pt — a symptom of a race between "
            "_remove_old_best_dirs and EarlyStopping.save_checkpoint."
        )
    logging.info(f"Loading checkpoint from {ckpt_path}")
    load_model_state_strict(model, ckpt_path, device)
    model.eval()
    logging.info("Model loaded successfully")

    test_loader = DataLoader(
        test_dataset,
        batch_size=None,
        num_workers=num_workers,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available(),
    )

    all_probs = []
    all_user_ids = []
    logging.info("Starting inference...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if abs_time_eval_counts is not None:
                _update_abs_time_counts(
                    abs_time_eval_counts,
                    batch.get('timestamp'),
                    abs_time_timezone,
                )
            model_input = _batch_to_model_input(batch, device)
            user_ids = batch.get('user_id', [])

            logits, _ = model.predict(model_input)
            logits = logits.squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_user_ids.extend(user_ids)

            if (batch_idx + 1) % 100 == 0:
                logging.info(f"  Processed {(batch_idx + 1) * batch_size} samples")

    logging.info(f"Inference complete: {len(all_probs)} predictions")
    if abs_time_eval_counts is not None:
        train_counts = (sparse_state or {}).get('counts') if sparse_state else None
        _log_abs_time_coverage(
            "Eval",
            abs_time_eval_counts,
            reference_counts_by_field=train_counts,
        )

    predictions = {
        "predictions": dict(zip(all_user_ids, all_probs)),
    }

    # ---- Save predictions.json ----
    output_path = os.path.join(result_dir, 'predictions.json')
    with open(output_path, 'w') as f:
        json.dump(predictions, f)
    logging.info(f"Saved {len(all_probs)} predictions to {output_path}")


if __name__ == "__main__":
    main()
