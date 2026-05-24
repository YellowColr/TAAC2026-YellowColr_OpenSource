#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

LAUNCHER=(python3 -u)
if [[ -n "${NPROC_PER_NODE:-}" && "${NPROC_PER_NODE}" != "1" && -z "${WORLD_SIZE:-}" ]]; then
    LAUNCHER=(torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}")
fi

if [[ -n "${SPARSE_SIDECAR_DIR:-}" ]]; then
    SIDECAR_DIR="${SPARSE_SIDECAR_DIR}"
elif [[ -n "${USER_CACHE_PATH:-}" ]]; then
    SIDECAR_DIR="${USER_CACHE_PATH}/sidecars"
elif [[ -n "${TRAIN_CKPT_PATH:-}" ]]; then
    SIDECAR_DIR="${TRAIN_CKPT_PATH}/sidecars"
else
    SIDECAR_DIR="${SCRIPT_DIR}/sidecars"
fi
mkdir -p "${SIDECAR_DIR}"

# Default experiment: full_hash + zero_missing + abs-time features.
# Item hash is controlled by USE_ITEM_ID_HASH below so cache tags stay
# consistent with the actual args.
# Override with e.g.:
#   SPARSE_PRESET=full_bucket bash run.sh
#   SPARSE_PRESET=full_pool bash run.sh
#   SPARSE_PRESET=baseline bash run.sh
# ---- Edit these defaults before uploading to the remote platform ----
SPARSE_PRESET_DEFAULT="full_hash"
NUM_WORKERS_DEFAULT="2"
NUM_EPOCHS_DEFAULT="5"
EXPERIMENT_DEFAULT="time_activity_full_advanced"
RESUME_FROM_DEFAULT=""
RESUME_MISSING_OK_DEFAULT="true"
SAVE_TRAINING_STATE_DEFAULT="true"
FEATURE_SEMANTICS_PRESET_DEFAULT="sample_audit"
SPARSE_VALUE_ENCODING_DEFAULT="zero_missing"
USE_ITEM_ID_HASH_DEFAULT="false"
ITEM_ID_HASH_BUCKETS_DEFAULT="4096"

normalize_bool() {
    case "$1" in
        1|true|TRUE|yes|YES|on|ON)
            echo "true"
            ;;
        0|false|FALSE|no|NO|off|OFF)
            echo "false"
            ;;
        *)
            echo "Invalid $2=$1; expected true/false" >&2
            exit 2
            ;;
    esac
}

# Environment variables may still override the defaults for local debugging.
SPARSE_PRESET="${SPARSE_PRESET:-${SPARSE_PRESET_DEFAULT}}"
NUM_WORKERS="${NUM_WORKERS:-${NUM_WORKERS_DEFAULT}}"
NUM_EPOCHS="${NUM_EPOCHS:-${NUM_EPOCHS_DEFAULT}}"
EXPERIMENT="${EXPERIMENT:-${EXPERIMENT_DEFAULT}}"
RESUME_FROM="${RESUME_FROM:-${RESUME_FROM_DEFAULT}}"
RESUME_MISSING_OK="$(normalize_bool "${RESUME_MISSING_OK:-${RESUME_MISSING_OK_DEFAULT}}" "RESUME_MISSING_OK")"
SAVE_TRAINING_STATE="$(normalize_bool "${SAVE_TRAINING_STATE:-${SAVE_TRAINING_STATE_DEFAULT}}" "SAVE_TRAINING_STATE")"
FEATURE_SEMANTICS_PRESET="${FEATURE_SEMANTICS_PRESET:-${FEATURE_SEMANTICS_PRESET_DEFAULT}}"
SPARSE_VALUE_ENCODING="${SPARSE_VALUE_ENCODING:-${SPARSE_VALUE_ENCODING_DEFAULT}}"
USE_ITEM_ID_HASH="$(normalize_bool "${USE_ITEM_ID_HASH:-${USE_ITEM_ID_HASH_DEFAULT}}" "USE_ITEM_ID_HASH")"
ITEM_ID_HASH_BUCKETS="${ITEM_ID_HASH_BUCKETS:-${ITEM_ID_HASH_BUCKETS_DEFAULT}}"

SPLIT_STRATEGY="${SPLIT_STRATEGY:-row_group_tail}"
SPLIT_TIME_COL="${SPLIT_TIME_COL:-timestamp}"
case "${SPLIT_STRATEGY}" in
    time_tail)
        SPLIT_CACHE_TAG="time"
        ;;
    row_group_tail)
        SPLIT_CACHE_TAG="rg"
        ;;
    *)
        echo "Unknown SPLIT_STRATEGY=${SPLIT_STRATEGY}" >&2
        echo "Valid values: time_tail, row_group_tail" >&2
        exit 2
        ;;
esac

# Experiment values:
#   default                    current main experiment
#   arch_v9_nsattn             pure architecture ablation: NS self-attention.
#   arch_v9_cross              pure architecture ablation: pre-query NS CrossNet/DCN.
#   arch_v9_se                 pure architecture ablation: NS SENet-style gating.
#   arch_v9_cross_se           NS CrossNet + SE gating.
#   arch_v9_nsattn_cross       NS self-attention + NS CrossNet.
#   arch_v9_*_nsfusion         matching arch ablation plus NS output fusion.
#   numeric_user54_dense       move only user_int 54 to dense;
#                              item_int 16/85 stay sparse, so T/d_model stay unchanged.
#   numeric_user54_dual        keep user_int 54 sparse and add numeric dense clone;
#                              recommended first numeric ablation.
#   aligned_field_all          legacy field-level dense-int fusion for 62-66/89-91.
#   aligned_899091             element-wise dense-int fusion for fixed 10-slot fids.
#   aligned_6266               element-wise dense-int fusion for large-value top-k fids.
#   aligned_all                element-wise dense-int fusion for 62-66/89-91.
#   aligned_value_residual_66  base-preserving value-weighted residual for fid 66.
#   aligned_value_residual_6566
#                              base-preserving value-weighted residual for fids 65/66.
#   din_aux                    sf-compatible: time_activity_full + DIN auxiliary Q fusion
#                              + long-history summary; keep Transformer encoder.
#   new_din_output             sf-compatible standalone DIN tower fused only at classifier input.
#   new_din_q                  sf-compatible standalone DIN tower fused only into initial Q tokens.
#   new_din_both               sf-compatible standalone DIN tower fused into Q and classifier input.
#   seq_longer_recent          LongerEncoder with TAAC-correct recent=head query side.
#   seq_longer_qattn           sf-compatible LongerEncoder top-k selected by current Q attention.
#   seq_longer_qattn_din       sf-compatible q-attention Longer plus DIN auxiliary Q fusion.
#   seq_short_long_log_longer  keep recent prefix + log-spaced long history, then Longer.
#   seq_short_long_uniform_longer
#                              keep recent prefix + uniform long history, then Longer.
#   item_seq_match             append item_id vs sequence exact-match dense features.
#   long_history_summary       append full raw sequence summary dense features.
#   time_activity_int          append utc+8 hour/weekday user_int features.
#   time_activity_seqact       append sequence length activity user_dense features.
#   time_activity_full         append utc+8 hour/weekday + sequence activity.
#   time_activity_lhsummary    append utc+8 hour/weekday + long history summary.
#   time_activity_full_advanced_v2
#                              current strong base + long-history v2 dense extras.
#   time_activity_full_advanced_ema
#                              current strong base + dense-only EMA validation/export.
#   time_activity_full_advanced_nsfusion
#                              current strong base + gated final NS-token output residual.
#   time_activity_full_advanced_itemq
#                              current strong base + item-conditioned Q generation.
#   time_activity_full_advanced_nsfusion_itemq
#                              current strong base + both NS output fusion and item-conditioned Q.
#   time_activity_full_advanced_ema_nsfusion_itemq
#                              current strong base + EMA + both structure ablations.
#   time_activity_full_advanced_v9arch_ema_nsfusion
#                              current strong base + NS self-attn + NS CrossNet
#                              + NS SE gating + NS output fusion + itemQ + EMA.
#   time_activity_full_advanced_v2_v9arch_ema_nsfusion
#                              v2 history summary base + the same arch-v9 stack.
#   time_activity_full_advanced_v2_ema
#                              v2 base + dense-only EMA validation/export.
#   time_activity_full_advanced_v2_nsfusion
#                              v2 base + gated final NS-token output residual.
#   time_activity_full_advanced_v2_itemq
#                              v2 base + item-conditioned Q generation.
#   time_activity_full_advanced_v2_nsfusion_itemq
#                              v2 base + both NS output fusion and item-conditioned Q.
#   time_activity_full_advanced_v2_ema_nsfusion_itemq
#                              v2 base + EMA + both structure ablations.
#   time_activity_full_advanced_erank
#                              current strong base + ERank diagnostics only.
#   time_activity_full_advanced_globalres
#                              current strong base + global context residual.
#   time_activity_full_advanced_uecross
#                              current strong base + UE x item cross residual.
#   time_activity_full_advanced_rankup_tokens_d72
#                              current strong base + explicit global/cross tokens;
#                              T changes 16 -> 18, so d_model is set to 72.
#   time_activity_full_advanced_v2_rankup_tokens_d72
#                              long-history summary v2 + explicit global/cross
#                              tokens; T changes 16 -> 18, d_model=72.
#   time_activity_full_advanced_rankup_tokens_rich_d72
#                              same as rankup_tokens_d72 but use rich UE-item
#                              cross MLP instead of Hadamard projection.
#   time_activity_full_advanced_v2_rankup_tokens_rich_d72
#                              long-history summary v2 + explicit tokens + rich
#                              UE-item cross MLP.
#   time_activity_full_advanced_v2_rankup_tokens_rich_d72_ema
#                              above + dense-only EMA validation/export.
#   time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion
#                              above + gated final NS-token output residual.
#   time_activity_full_advanced_v2_rankup_tokens_rich_d72_itemq
#                              above + item-conditioned Q generation.
#   time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion_itemq
#                              above + both NS output fusion and item-conditioned Q.
#   time_activity_full_advanced_din_aux
#                              current strong base + DIN auxiliary Q fusion.
#   time_activity_full_advanced_newdin_output
#                              current strong base + standalone DIN output fusion.
#   time_activity_full_advanced_newdin_output_itemidtarget
#                              current strong base + standalone DIN output fusion
#                              with DIN-only raw item_id hash query residual.
#   time_activity_full_advanced_newdin_output_itemidtarget_only
#                              same, but replace the legacy item target with
#                              the DIN-only raw item_id hash query.
#   time_activity_full_advanced_newdin_q
#                              current strong base + standalone DIN Q fusion.
#   time_activity_full_advanced_newdin_both
#                              current strong base + standalone DIN Q/output fusion.
#   time_activity_full_advanced_aligned_value_residual_66
#                              current strong base + value residual for fid 66.
#   time_activity_full_advanced_aligned_value_residual_6566
#                              current strong base + value residual for fids 65/66.
#   time_activity_full_advanced_aligned_value_residual_6566_freq
#                              same as above, but deterministic value*frequency
#                              pooling for lower-variance pair embedding.
#   time_activity_full_advanced_aligned_routed_weighted
#                              current baseline + route official aligned dense
#                              fids out of the dense token, then add a simple
#                              value-weighted pair correction to their sparse fids.
#   time_activity_full_advanced_aligned_routed_gated
#                              same routed setup, with a scalar summary gate.
#   time_activity_full_advanced_aligned_routed_residual
#                              same routed setup, using the existing complex
#                              value_residual module.
#   time_activity_full_advanced_pairtok_compact_s3p2
#                              current strong base + official user int/dense
#                              pair-only compact tokens: 3 ordinary user sparse
#                              tokens + 2 pair tokens, using rank_log_mix pair
#                              value weights.
#   time_activity_full_advanced_pairtok_compact_s4p1
#                              same pair-only routing, but 4 ordinary user
#                              sparse tokens + one two-stage merged pair token;
#                              num_ns/T stay identical to the strong baseline;
#                              using rank_log_mix pair value weights.
#   time_activity_full_advanced_pairdense_aux_keepint_s5a1
#                              keep the strong baseline's 5 user sparse tokens,
#                              route aligned dense out of the dense token, then
#                              fuse one merged pair token with the 61/87 user
#                              dense token as a single aux token.
#   time_activity_full_advanced_pairtok_additive_s5p2_d72
#                              keep 5 baseline user sparse tokens and add two
#                              independent pair tokens; T becomes 18, so d_model
#                              is explicitly set to 72.
#   seq_side_dense_all         item_seq_match + long_history_summary.
#   profile_seq_cross_min      append top-6 profile-list x sequence overlap features.
#   profile_seq_cross_all      append all audited profile-list x sequence overlap features.
#   numeric_int_dense          move sample_audit numeric ints to dense;
#                              full RankMixer T changes 16 -> 17, and
#                              train.py auto-adjusts d_model 64 -> 68.
#   numeric_int_dual           keep sample_audit numeric ints sparse and add
#                              dense clones; item 16/85 still add item_dense token.
#   numeric_int_dense_itemns1  same numeric features, but item_ns_tokens 2 -> 1
#                              so T stays 16 and d_model stays 64.
EXPERIMENT_ARGS=()
EXPERIMENT_CACHE_SUFFIX=""
SPARSE_CACHE_TAG="${SPARSE_CACHE_TAG:-}"
case "${EXPERIMENT}" in
    default)
        ;;

    arch_v9_nsattn)
        EXPERIMENT_CACHE_SUFFIX="_archv9_nsattn"
        EXPERIMENT_ARGS=(
            --use_ns_self_attn
        )
        ;;

    arch_v9_nsattn_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_archv9_nsattn_nsfusion"
        EXPERIMENT_ARGS=(
            --use_ns_self_attn
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    arch_v9_cross)
        EXPERIMENT_CACHE_SUFFIX="_archv9_cross"
        EXPERIMENT_ARGS=(
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
        )
        ;;

    arch_v9_cross_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_archv9_cross_nsfusion"
        EXPERIMENT_ARGS=(
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    arch_v9_se)
        EXPERIMENT_CACHE_SUFFIX="_archv9_se"
        EXPERIMENT_ARGS=(
            --use_se_net
        )
        ;;

    arch_v9_se_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_archv9_se_nsfusion"
        EXPERIMENT_ARGS=(
            --use_se_net
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    arch_v9_cross_se)
        EXPERIMENT_CACHE_SUFFIX="_archv9_cross_se"
        EXPERIMENT_ARGS=(
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_se_net
        )
        ;;

    arch_v9_cross_se_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_archv9_cross_se_nsfusion"
        EXPERIMENT_ARGS=(
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_se_net
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    arch_v9_nsattn_cross)
        EXPERIMENT_CACHE_SUFFIX="_archv9_nsattn_cross"
        EXPERIMENT_ARGS=(
            --use_ns_self_attn
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
        )
        ;;

    arch_v9_nsattn_cross_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_archv9_nsattn_cross_nsfusion"
        EXPERIMENT_ARGS=(
            --use_ns_self_attn
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    numeric_user54_dense)
        FEATURE_SEMANTICS_PRESET="none"
        EXPERIMENT_CACHE_SUFFIX="_numuser54"
        EXPERIMENT_ARGS=(
            --numeric_int_mode dense
            --numeric_user_int_fids 54
        )
        ;;

    numeric_user54_dual)
        FEATURE_SEMANTICS_PRESET="none"
        EXPERIMENT_CACHE_SUFFIX="_numuser54dual"
        EXPERIMENT_ARGS=(
            --numeric_int_mode dual
            --numeric_user_int_fids 54
        )
        ;;

    aligned_field_all)
        EXPERIMENT_CACHE_SUFFIX="_alignfieldall"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 62,63,64,65,66,89,90,91
            --aligned_fusion_type field
        )
        ;;

    aligned_899091)
        EXPERIMENT_CACHE_SUFFIX="_alignelem899091"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 89,90,91
            --aligned_fusion_type element
            --aligned_pooling attention
        )
        ;;

    aligned_6266)
        EXPERIMENT_CACHE_SUFFIX="_alignelem6266"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 62,63,64,65,66
            --aligned_fusion_type element
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
        )
        ;;

    aligned_all)
        EXPERIMENT_CACHE_SUFFIX="_alignelemall"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 62,63,64,65,66,89,90,91
            --aligned_fusion_type element
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
        )
        ;;

    aligned_value_residual_66)
        EXPERIMENT_CACHE_SUFFIX="_alignvres66"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 66
            --aligned_pooling attention
        )
        ;;

    aligned_value_residual_6566)
        EXPERIMENT_CACHE_SUFFIX="_alignvres6566"
        EXPERIMENT_ARGS=(
            --aligned_user_fids 65,66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 65,66
            --aligned_pooling attention
        )
        ;;

    din_aux)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_seqact_din_lhsummary"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_seq_activity_feats
            --use_din_aux
            --din_hidden_mult 2
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
        )
        ;;

    new_din_output)
        EXPERIMENT_CACHE_SUFFIX="_newdin_output"
        EXPERIMENT_ARGS=(
            --use_new_din
            --new_din_fusion output
        )
        ;;

    new_din_q)
        EXPERIMENT_CACHE_SUFFIX="_newdin_q"
        EXPERIMENT_ARGS=(
            --use_new_din
            --new_din_fusion q
        )
        ;;

    new_din_both)
        EXPERIMENT_CACHE_SUFFIX="_newdin_both"
        EXPERIMENT_ARGS=(
            --use_new_din
            --new_din_fusion both
        )
        ;;

    seq_longer_recent)
        EXPERIMENT_CACHE_SUFFIX="_longer_recent"
        EXPERIMENT_ARGS=(
            --seq_encoder_type longer
            --seq_top_k 64
            --seq_recent_side head
        )
        ;;

    seq_longer_qattn)
        EXPERIMENT_CACHE_SUFFIX="_longer_qattn"
        EXPERIMENT_ARGS=(
            --seq_encoder_type longer
            --seq_top_k 64
            --seq_recent_side head
            --longer_topk_mode q_attention
        )
        ;;

    seq_longer_qattn_din)
        EXPERIMENT_CACHE_SUFFIX="_longer_qattn_din"
        EXPERIMENT_ARGS=(
            --seq_encoder_type longer
            --seq_top_k 64
            --seq_recent_side head
            --longer_topk_mode q_attention
            --use_din_aux
            --din_hidden_mult 2
        )
        ;;

    seq_short_long_log_longer)
        EXPERIMENT_CACHE_SUFFIX="_seqsl_log_longer"
        EXPERIMENT_ARGS=(
            --seq_encoder_type longer
            --seq_top_k 64
            --seq_recent_side head
            --seq_sampling_strategy short_long_log
            --seq_recent_len 128
            --seq_max_lens seq_a:512,seq_b:512,seq_c:1024,seq_d:1024
        )
        ;;

    seq_short_long_uniform_longer)
        EXPERIMENT_CACHE_SUFFIX="_seqsl_uniform_longer"
        EXPERIMENT_ARGS=(
            --seq_encoder_type longer
            --seq_top_k 64
            --seq_recent_side head
            --seq_sampling_strategy short_long_uniform
            --seq_recent_len 128
            --seq_max_lens seq_a:512,seq_b:512,seq_c:1024,seq_d:1024
        )
        ;;

    item_seq_match)
        EXPERIMENT_CACHE_SUFFIX="_match"
        EXPERIMENT_ARGS=(
            --use_item_seq_match_feats
            --seq_match_fids "seq_a:38;seq_b:69;seq_c:29,47"
            --seq_match_recent_windows 50,200
        )
        ;;

    long_history_summary)
        EXPERIMENT_CACHE_SUFFIX="_lhsummary"
        EXPERIMENT_ARGS=(
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
        )
        ;;

    time_activity_int)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
        )
        ;;

    time_activity_seqact)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_seqact"
        EXPERIMENT_ARGS=(
            --use_seq_activity_feats
        )
        ;;

    time_activity_full)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_seqact"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_seq_activity_feats
        )
        ;;
    
    time_activity_lhsummary|time_activity_full_advanced)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
        )
        ;;

    time_activity_full_advanced_ema)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_ema999"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --ema_decay 0.999
            --ema_scope dense
        )
        ;;

    time_activity_full_advanced_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_nsfusion"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    time_activity_full_advanced_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_ema_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_ema999_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --ema_decay 0.999
            --ema_scope dense
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_v9arch_ema_nsfusion|time_activity_full_advanced_v9arch_ema_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v9arch_ema999_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_ns_self_attn
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_se_net
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
            --ema_decay 0.999
            --ema_scope dense
        )
        ;;

    time_activity_full_advanced_v2)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
        )
        ;;

    time_activity_full_advanced_v2_ema)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_ema999"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --ema_decay 0.999
            --ema_scope dense
        )
        ;;

    time_activity_full_advanced_v2_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_nsfusion"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
        )
        ;;

    time_activity_full_advanced_v2_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_v2_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_v2_ema_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_ema999_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --ema_decay 0.999
            --ema_scope dense
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
        )
        ;;

    time_activity_full_advanced_v2_v9arch_ema_nsfusion|time_activity_full_advanced_v2_v9arch_ema_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_v9arch_ema999_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_ns_self_attn
            --num_cross_layers 2
            --cross_low_rank 64
            --cross_dropout 0.1
            --use_se_net
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
            --ema_decay 0.999
            --ema_scope dense
        )
        ;;

    time_activity_full_advanced_erank)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --erank_log_every 200
            --erank_sample_size 128
        )
        ;;

    time_activity_full_advanced_globalres)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_globalres"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_global_context_residual
            --global_context_gate_init -3.0
        )
        ;;

    time_activity_full_advanced_uecross)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_uecross"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_ue_item_cross
            --ue_item_cross_mode residual
            --ue_item_cross_user_dense_fids 61,87
            --ue_item_cross_gate_init -2.0
        )
        ;;

    time_activity_full_advanced_globalres_uecross)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_globalres_uecross"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_global_context_residual
            --global_context_gate_init -3.0
            --use_ue_item_cross
            --ue_item_cross_mode residual
            --ue_item_cross_user_dense_fids 61,87
            --ue_item_cross_gate_init -2.0
        )
        ;;

    time_activity_full_advanced_rankup_tokens_d72)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_rankup_tokens_d72"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula hadamard
            --ue_item_cross_user_dense_fids 61,87
            --d_model 72
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_d72)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_d72"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula hadamard
            --ue_item_cross_user_dense_fids 61,87
            --d_model 72
        )
        ;;

    time_activity_full_advanced_rankup_tokens_rich_d72)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_rankup_tokens_rich_d72"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --d_model 72
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_rich_d72)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_rich_d72"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --d_model 72
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_rich_d72_ema)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_rich_d72_ema999"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --d_model 72
            --ema_decay 0.999
            --ema_scope dense
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_rich_d72_nsfusion"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --d_model 72
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_rich_d72_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_rich_d72_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --use_item_target_in_qgen
            --d_model 72
        )
        ;;

    time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion_itemq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_v2_rankup_tokens_rich_d72_nsfusion_itemq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --use_long_history_summary_v2
            --long_history_windows 86400,604800,2592000
            --long_history_v2_short_windows 3600,21600
            --use_global_context_token
            --use_ue_item_cross
            --ue_item_cross_mode token
            --ue_item_cross_formula rich
            --ue_item_cross_user_dense_fids 61,87
            --use_ns_output_fusion
            --ns_output_fusion_gate_init -2.0
            --use_item_target_in_qgen
            --d_model 72
        )
        ;;

    time_activity_full_advanced_pairtok_compact_s3p2)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_pairtok_compact_s3p2"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_pair_tokens
            --pair_user_fids 62,63,64,65,66,89,90,91
            --pair_token_groups "62,63,64,65,66;89,90,91"
            --pair_pooling freq_weighted
            --pair_value_log_scale 16.0
            --pair_value_clip 8.0
            --pair_value_weight_mode rank_log_mix
            --pair_gate_init -2.0
            --user_ns_tokens 3
        )
        ;;

    time_activity_full_advanced_pairtok_compact_s4p1)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_pairtok_compact_s4p1"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_pair_tokens
            --pair_user_fids 62,63,64,65,66,89,90,91
            --pair_token_groups "62,63,64,65,66;89,90,91"
            --pair_merge_groups
            --pair_pooling freq_weighted
            --pair_value_log_scale 16.0
            --pair_value_clip 8.0
            --pair_value_weight_mode rank_log_mix
            --pair_gate_init -2.0
            --user_ns_tokens 4
        )
        ;;

    time_activity_full_advanced_pairdense_aux_keepint_s5a1)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_pairdense_aux_keepint_s5a1_b${PAIR_DENSE_FUSION_BETA:-0.2}"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_pair_tokens
            --pair_keep_user_int_path
            --pair_fuse_with_user_dense
            --pair_user_fids 62,63,64,65,66,89,90,91
            --pair_token_groups "62,63,64,65,66;89,90,91"
            --pair_merge_groups
            --pair_pooling freq_weighted
            --pair_value_log_scale 16.0
            --pair_value_clip 8.0
            --pair_value_weight_mode rank_log_mix
            --pair_gate_init -2.0
            --pair_dense_fusion_beta "${PAIR_DENSE_FUSION_BETA:-0.3}"
            --user_ns_tokens 5
        )
        ;;

    time_activity_full_advanced_pairtok_additive_s5p2_d72)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_pairtok_additive_s5p2_d72"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_pair_tokens
            --pair_keep_user_int_path
            --pair_user_fids 62,63,64,65,66,89,90,91
            --pair_token_groups "62,63,64,65,66;89,90,91"
            --pair_pooling freq_weighted
            --pair_value_log_scale 16.0
            --pair_value_clip 8.0
            --pair_value_weight_mode rank_log_mix
            --pair_gate_init -2.0
            --user_ns_tokens 5
            --d_model 72
        )
        ;;

    time_activity_full_advanced_din_aux)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_din"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_din_aux
            --din_hidden_mult 2
        )
        ;;

    time_activity_full_advanced_newdin_output)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_newdin_output"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_new_din
            --new_din_fusion output
        )
        ;;

    time_activity_full_advanced_newdin_output_itemidtarget)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_newdin_output_itemidtarget"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_new_din
            --new_din_fusion output
            --use_din_item_id_target
            --din_item_id_target_mode residual
            --din_item_id_hash_buckets 262144
        )
        ;;

    time_activity_full_advanced_newdin_output_itemidtarget_only)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_newdin_output_itemidtarget_only"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_new_din
            --new_din_fusion output
            --use_din_item_id_target
            --din_item_id_target_mode only
            --din_item_id_hash_buckets 262144
        )
        ;;

    time_activity_full_advanced_newdin_q)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_newdin_q"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_new_din
            --new_din_fusion q
        )
        ;;

    time_activity_full_advanced_newdin_both)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_newdin_both"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_new_din
            --new_din_fusion both
        )
        ;;

    time_activity_lhsummary_aligned6266|time_activity_full_advanced_aligned6266)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 62,63,64,65,66
            --aligned_fusion_type element
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
        )
        ;;

    time_activity_lhsummary_aligned_value_residual_66|time_activity_full_advanced_aligned_value_residual_66)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignvres66"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 66
            --aligned_pooling attention
        )
        ;;

    time_activity_lhsummary_aligned_value_residual_6566|time_activity_full_advanced_aligned_value_residual_6566)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignvres6566"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 65,66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 65,66
            --aligned_pooling attention
        )
        ;;

    time_activity_lhsummary_aligned_value_residual_6566_freq|time_activity_full_advanced_aligned_value_residual_6566_freq)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignvres6566_freq"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 65,66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 65,66
            --aligned_pooling freq_weighted
        )
        ;;

    time_activity_lhsummary_aligned_routed_weighted|time_activity_full_advanced_aligned_routed_weighted)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignroute_weighted"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 62,63,64,65,66
            --aligned_fusion_type simple_weighted
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
            --aligned_simple_scale 0.2
            --aligned_dense_token_mode exclude_aligned
        )
        ;;

    time_activity_lhsummary_aligned_routed_gated|time_activity_full_advanced_aligned_routed_gated)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignroute_gated"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 62,63,64,65,66
            --aligned_fusion_type simple_gate
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
            --aligned_simple_scale 0.2
            --aligned_dense_token_mode exclude_aligned
        )
        ;;

    time_activity_lhsummary_aligned_routed_residual|time_activity_full_advanced_aligned_routed_residual)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary_alignroute_residual"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --aligned_user_fids 62,63,64,65,66
            --aligned_fusion_type value_residual
            --aligned_log_value_fids 62,63,64,65,66
            --aligned_pooling attention
            --aligned_dense_token_mode exclude_aligned
        )
        ;;

    time_activity_lhsummary_seqcrossmin|time_activity_full_advanced_seqcrossmin)
        EXPERIMENT_CACHE_SUFFIX="_time_utc8_zinit_int_lhsummary"
        EXPERIMENT_ARGS=(
            --use_abs_time_user_int_feats
            --abs_time_timezone utc+8
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
            --use_profile_seq_cross_feats
            --profile_seq_cross_preset min
            --profile_seq_cross_recent_windows 16,64,256
        )
        ;;

    seq_side_dense_all)
        EXPERIMENT_CACHE_SUFFIX="_match_lhsummary"
        EXPERIMENT_ARGS=(
            --use_item_seq_match_feats
            --seq_match_fids "seq_a:38;seq_b:69;seq_c:29,47"
            --seq_match_recent_windows 50,200
            --use_long_history_summary
            --long_history_windows 86400,604800,2592000
        )
        ;;

    profile_seq_cross_min)
        EXPERIMENT_CACHE_SUFFIX="_pseqmin"
        EXPERIMENT_ARGS=(
            --use_profile_seq_cross_feats
            --profile_seq_cross_preset min
            --profile_seq_cross_recent_windows 16,64,256
        )
        ;;

    profile_seq_cross_all)
        EXPERIMENT_CACHE_SUFFIX="_pseqall"
        EXPERIMENT_ARGS=(
            --use_profile_seq_cross_feats
            --profile_seq_cross_preset all
            --profile_seq_cross_recent_windows 16,64,256
        )
        ;;

    numeric_int_dense)
        EXPERIMENT_CACHE_SUFFIX="_numint"
        EXPERIMENT_ARGS=(
            --numeric_int_mode dense
        )
        ;;

    numeric_int_dual)
        EXPERIMENT_CACHE_SUFFIX="_numintdual"
        EXPERIMENT_ARGS=(
            --numeric_int_mode dual
        )
        ;;

    numeric_int_dense_itemns1)
        EXPERIMENT_CACHE_SUFFIX="_numint_itemns1"
        EXPERIMENT_ARGS=(
            --numeric_int_mode dense
            --item_ns_tokens 1
        )
        ;;

    *)
        echo "Unknown EXPERIMENT=${EXPERIMENT}" >&2
        echo "Valid values: default, arch_v9_nsattn, arch_v9_nsattn_nsfusion, arch_v9_cross, arch_v9_cross_nsfusion, arch_v9_se, arch_v9_se_nsfusion, arch_v9_cross_se, arch_v9_cross_se_nsfusion, arch_v9_nsattn_cross, arch_v9_nsattn_cross_nsfusion, numeric_user54_dense, numeric_user54_dual, aligned_field_all, aligned_899091, aligned_6266, aligned_all, aligned_value_residual_66, aligned_value_residual_6566, din_aux, new_din_output, new_din_q, new_din_both, seq_longer_recent, seq_longer_qattn, seq_longer_qattn_din, seq_short_long_log_longer, seq_short_long_uniform_longer, item_seq_match, long_history_summary, time_activity_int, time_activity_seqact, time_activity_full, time_activity_lhsummary, time_activity_full_advanced, time_activity_full_advanced_ema, time_activity_full_advanced_nsfusion, time_activity_full_advanced_itemq, time_activity_full_advanced_nsfusion_itemq, time_activity_full_advanced_ema_nsfusion_itemq, time_activity_full_advanced_v9arch_ema_nsfusion, time_activity_full_advanced_v9arch_ema_nsfusion_itemq, time_activity_full_advanced_v2, time_activity_full_advanced_v2_ema, time_activity_full_advanced_v2_nsfusion, time_activity_full_advanced_v2_itemq, time_activity_full_advanced_v2_nsfusion_itemq, time_activity_full_advanced_v2_ema_nsfusion_itemq, time_activity_full_advanced_v2_v9arch_ema_nsfusion, time_activity_full_advanced_v2_v9arch_ema_nsfusion_itemq, time_activity_full_advanced_erank, time_activity_full_advanced_globalres, time_activity_full_advanced_uecross, time_activity_full_advanced_globalres_uecross, time_activity_full_advanced_rankup_tokens_d72, time_activity_full_advanced_v2_rankup_tokens_d72, time_activity_full_advanced_rankup_tokens_rich_d72, time_activity_full_advanced_v2_rankup_tokens_rich_d72, time_activity_full_advanced_v2_rankup_tokens_rich_d72_ema, time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion, time_activity_full_advanced_v2_rankup_tokens_rich_d72_itemq, time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion_itemq, time_activity_full_advanced_din_aux, time_activity_full_advanced_newdin_output, time_activity_full_advanced_newdin_output_itemidtarget, time_activity_full_advanced_newdin_output_itemidtarget_only, time_activity_full_advanced_newdin_q, time_activity_full_advanced_newdin_both, time_activity_full_advanced_aligned_value_residual_66, time_activity_full_advanced_aligned_value_residual_6566, time_activity_full_advanced_aligned_value_residual_6566_freq, time_activity_full_advanced_aligned_routed_weighted, time_activity_full_advanced_aligned_routed_gated, time_activity_full_advanced_aligned_routed_residual, time_activity_full_advanced_pairtok_compact_s3p2, time_activity_full_advanced_pairtok_compact_s4p1, time_activity_full_advanced_pairdense_aux_keepint_s5a1, time_activity_full_advanced_pairtok_additive_s5p2_d72, seq_side_dense_all, profile_seq_cross_min, profile_seq_cross_all, numeric_int_dense, numeric_int_dual, numeric_int_dense_itemns1" >&2
        exit 2
        ;;
esac

case "${SPARSE_VALUE_ENCODING}" in
    zero_missing)
        SPARSE_VALUE_CACHE_TAG="zm"
        ;;
    legacy)
        SPARSE_VALUE_CACHE_TAG="legacy"
        ;;
    *)
        echo "Unknown SPARSE_VALUE_ENCODING=${SPARSE_VALUE_ENCODING}" >&2
        echo "Valid values: zero_missing, legacy" >&2
        exit 2
        ;;
esac

case "${FEATURE_SEMANTICS_PRESET}" in
    sample_audit)
        FEATURE_SEMANTICS_CACHE_TAG="sampleaudit"
        ;;
    none)
        FEATURE_SEMANTICS_CACHE_TAG="semnone"
        ;;
    *)
        echo "Unknown FEATURE_SEMANTICS_PRESET=${FEATURE_SEMANTICS_PRESET}" >&2
        echo "Valid values: sample_audit, none" >&2
        exit 2
        ;;
esac

if [[ "${USE_ITEM_ID_HASH}" == "true" ]]; then
    if [[ "${ITEM_ID_HASH_BUCKETS}" == "262144" ]]; then
        ITEM_HASH_CACHE_TAG="itemid262k"
    else
        ITEM_HASH_CACHE_TAG="itemid${ITEM_ID_HASH_BUCKETS}"
    fi
else
    ITEM_HASH_CACHE_TAG="noitemid"
fi

SEMANTIC_ARGS=(
    --feature_semantics_preset "${FEATURE_SEMANTICS_PRESET}"
    --sparse_value_encoding "${SPARSE_VALUE_ENCODING}"
    --item_id_hash_buckets "${ITEM_ID_HASH_BUCKETS}"
)
if [[ "${USE_ITEM_ID_HASH}" == "true" ]]; then
    SEMANTIC_ARGS+=(--use_item_id_hash)
else
    SEMANTIC_ARGS+=(--no_item_id_hash)
fi

RESUME_ARGS=()
if [[ -n "${RESUME_FROM}" ]]; then
    RESUME_ARGS+=(--resume_from "${RESUME_FROM}")
    if [[ "${RESUME_MISSING_OK}" == "true" ]]; then
        RESUME_ARGS+=(--resume_missing_ok)
    else
        RESUME_ARGS+=(--no_resume_missing_ok)
    fi
fi
if [[ "${SAVE_TRAINING_STATE}" == "true" ]]; then
    RESUME_ARGS+=(--save_training_state)
else
    RESUME_ARGS+=(--no_save_training_state)
fi

SPARSE_CACHE_TAG="${SPARSE_CACHE_TAG:-${SPARSE_PRESET}_${SPLIT_CACHE_TAG}_${FEATURE_SEMANTICS_CACHE_TAG}_${SPARSE_VALUE_CACHE_TAG}_${ITEM_HASH_CACHE_TAG}${EXPERIMENT_CACHE_SUFFIX}}"
fi

SPARSE_ARGS=()
case "${SPARSE_PRESET}" in
    baseline)
        SPARSE_ARGS=(
            --sparse_policy table_reset
            --reinit_cardinality_threshold 0
        )
        ;;

    stats)
        SPARSE_ARGS=(
            --sparse_policy stats
        )
        ;;

    row_reset)
        SPARSE_ARGS=(
            --sparse_policy row_reset
            --row_reset_max_count 1001
            --row_reset_period 1
        )
        ;;

    full|full_dropout)
        SPARSE_ARGS=(
            --sparse_policy full
            --row_reset_max_count 1001
            --row_reset_period 1
            --use_lowfreq_dropout
        )
        ;;

    full_norm)
        SPARSE_ARGS=(
            --sparse_policy full
            --row_reset_max_count 1001
            --row_reset_period 1
            --use_lowfreq_dropout
            --use_sparse_row_norm_clip
            --row_norm_count5 0.3
            --row_norm_count20 0.5
        )
        ;;

    full_pool)
        SPARSE_ARGS=(
            --sparse_policy full
            --row_reset_max_count 1001
            --row_reset_period 1
            --use_lowfreq_dropout
            --use_sparse_row_norm_clip
            --row_norm_count5 0.3
            --row_norm_count20 0.5
            --multi_value_pool freq_weighted
        )
        ;;

    full_bucket)
        SPARSE_ARGS=(
            --sparse_policy full
            --row_reset_max_count 1001
            --row_reset_period 1
            --use_lowfreq_dropout
            --use_sparse_row_norm_clip
            --row_norm_count5 0.3
            --row_norm_count20 0.5
            --multi_value_pool freq_weighted
            --use_freq_bucket_embedding
            --freq_bucket_boundaries 1,5,20,100,1000
            --freq_bucket_dim 8
        )
        ;;

    full_hash)
        SPARSE_ARGS=(
            --sparse_policy full
            --row_reset_max_count 1001
            --row_reset_period 1
            --use_lowfreq_dropout
            --use_sparse_row_norm_clip
            --row_norm_count5 0.3
            --row_norm_count20 0.5
            --multi_value_pool freq_weighted
            --use_freq_bucket_embedding
            --freq_bucket_boundaries 1,5,20,100,1000
            --freq_bucket_dim 8
            --lowfreq_remap hash
            --sparse_min_id_freq 3
            --lowfreq_hash_buckets 1024
        )
        ;;

    full_hash_nobucket)
    SPARSE_ARGS=(
        --sparse_policy full
        --row_reset_max_count 1001
        --row_reset_period 1
        --use_lowfreq_dropout
        --use_sparse_row_norm_clip
        --row_norm_count5 0.3
        --row_norm_count20 0.5
        --multi_value_pool freq_weighted
        --lowfreq_remap hash
        --sparse_min_id_freq 3
        --lowfreq_hash_buckets 1024
    )
    ;;

    off)
        SPARSE_ARGS=(
            --sparse_policy off
            --reinit_sparse_after_epoch 999
            --reinit_cardinality_threshold -1
        )
        ;;

    *)
        echo "Unknown SPARSE_PRESET=${SPARSE_PRESET}" >&2
        exit 2
        ;;
esac

echo "Using EXPERIMENT=${EXPERIMENT}"
echo "Using SPARSE_PRESET=${SPARSE_PRESET}"
echo "Using NUM_EPOCHS=${NUM_EPOCHS}"
echo "Using RESUME_FROM=${RESUME_FROM:-<none>}"
echo "Using RESUME_MISSING_OK=${RESUME_MISSING_OK}"
echo "Using SAVE_TRAINING_STATE=${SAVE_TRAINING_STATE}"
echo "Using SPLIT_STRATEGY=${SPLIT_STRATEGY}"
echo "Using SPLIT_TIME_COL=${SPLIT_TIME_COL}"
echo "Using FEATURE_SEMANTICS_PRESET=${FEATURE_SEMANTICS_PRESET}"
echo "Using SPARSE_VALUE_ENCODING=${SPARSE_VALUE_ENCODING}"
echo "Using USE_ITEM_ID_HASH=${USE_ITEM_ID_HASH}"
echo "Using ITEM_ID_HASH_BUCKETS=${ITEM_ID_HASH_BUCKETS}"
echo "Using SPARSE_CACHE_TAG=${SPARSE_CACHE_TAG}"
echo "Sparse sidecar dir: ${SIDECAR_DIR}"
echo "Sparse freq state: ${SIDECAR_DIR}/sparse_freq_state_${SPARSE_CACHE_TAG}.npz"
echo "Sparse policy json: ${SIDECAR_DIR}/sparse_policy_${SPARSE_CACHE_TAG}.json"
if [[ "${#EXPERIMENT_ARGS[@]}" -gt 0 ]]; then
    echo "Using EXPERIMENT_ARGS=${EXPERIMENT_ARGS[*]}"
fi

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
"${LAUNCHER[@]}" "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    \
    --use_cont_time_feats \
    --dense_encoder_type per_fid \
    --split_strategy "${SPLIT_STRATEGY}" \
    --split_time_col "${SPLIT_TIME_COL}" \
    \
    --num_epochs "${NUM_EPOCHS}" \
    --best_checkpoint_mode last_epoch \
    --warmup_steps 1000 \
    --dense_lr_schedule cosine \
    --dense_lr_decay_epochs 8 \
    --dense_min_lr_ratio 0.1 \
    --dense_weight_decay 0.01 \
    \
    --sparse_warmup_steps 0 \
    --sparse_lr 0.02 \
    \
    --sparse_freq_state_path "${SIDECAR_DIR}/sparse_freq_state_${SPARSE_CACHE_TAG}.npz" \
    --sparse_policy_path "${SIDECAR_DIR}/sparse_policy_${SPARSE_CACHE_TAG}.json" \
    \
    --dense_clip_norm 1.0 \
    --sparse_clip_norm 1.0 \
    --num_workers "${NUM_WORKERS}" \
    --reinit_sparse_after_epoch 1 \
    "${SEMANTIC_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "${SPARSE_ARGS[@]}" \
    "${EXPERIMENT_ARGS[@]}" \
    "$@"
