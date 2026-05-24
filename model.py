"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, NamedTuple, Tuple, Optional, Sequence, Union

from sparse_frequency import num_frequency_buckets, sparse_policy_field_is_protected
from feature_semantics import (
    SEMANTIC_NEGATIVE_ID,
    should_protect_semantic_sparse_rows,
)
from synthetic_features import is_abs_time_user_int_field


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    user_dense_valid_mask: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    seq_rel_time_feats: Optional[dict] = None  # {domain: tensor [B, L, Ft]}
    user_int_freq: Optional[torch.Tensor] = None
    item_int_freq: Optional[torch.Tensor] = None
    seq_freq_by_domain: Optional[dict] = None
    user_int_freq_bucket: Optional[torch.Tensor] = None
    item_int_freq_bucket: Optional[torch.Tensor] = None
    seq_freq_bucket_by_domain: Optional[dict] = None
    seq_numeric_feats: Optional[dict] = None
    seq_numeric_masks: Optional[dict] = None
    din_item_id_hash: Optional[torch.Tensor] = None


def _parse_int_sequence(value: Union[str, Sequence[int], None]) -> List[int]:
    """Parse a comma-separated fid list used by aligned dense-int fusion."""
    if value is None:
        return []
    if isinstance(value, str):
        if not value.strip():
            return []
        return [int(v.strip()) for v in value.split(',') if v.strip()]
    return [int(v) for v in value]


def _parse_fid_groups(value: Union[str, Sequence[Sequence[int]], None]) -> List[List[int]]:
    """Parse semicolon-separated fid groups, e.g. ``"62,63;89,90"``."""
    if value is None:
        return []
    if isinstance(value, str):
        groups: List[List[int]] = []
        for group_text in value.split(';'):
            group = [int(v.strip()) for v in group_text.split(',') if v.strip()]
            if group:
                groups.append(group)
        return groups
    return [[int(fid) for fid in group] for group in value if group]


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class SwiGLUFFN(nn.Module):
    """Token-wise SwiGLU FFN that preserves the input's last dimension."""

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc1 = nn.Linear(d_model, 2 * hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout) if output_dropout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.out_dropout(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        sdpa_attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = padding
            # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
            # Convert to bool: positions that are not -inf are True
            bool_attn = (attn_mask == 0)  # (Lq, Lk)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full',  # 'full' | 'ffn_only' | 'none'
        ffn_type: str = 'gelu',
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN (shared parameters) — used by both 'full' and 'ffn_only'
        self.norm = nn.LayerNorm(d_model)
        self.ffn_type = ffn_type
        if ffn_type == 'gelu':
            self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
            self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
            self.dropout = nn.Dropout(dropout)
        elif ffn_type == 'swiglu':
            self.ffn = SwiGLUFFN(
                d_model=d_model,
                hidden_mult=hidden_mult,
                dropout=dropout,
                output_dropout=False,
            )
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        x = self.norm(Q_hat)
        if self.ffn_type == 'swiglu':
            Q_e = self.ffn(x)
        else:
            x = self.fc1(x)
            x = F.gelu(x)
            x = self.dropout(x)
            Q_e = self.fc2(x)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat([ItemTarget], F1..FM, MeanPool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4,
        use_item_target: bool = False,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.use_item_target = bool(use_item_target)

        global_info_dim = (num_ns + 1 + int(self.use_item_target)) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        item_target: Optional[torch.Tensor] = None,
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.
            item_target: optional (B, D) candidate item representation.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)
        item_part: Optional[torch.Tensor] = None
        if self.use_item_target:
            if item_target is None:
                raise ValueError(
                    "MultiSeqQueryGenerator requires item_target when "
                    "use_item_target=True")
            if item_target.ndim != 2 or item_target.shape[0] != B:
                raise ValueError(
                    "item_target must have shape (B, D) matching ns_tokens; "
                    f"got {tuple(item_target.shape)}")
            item_part = item_target.to(device=ns_tokens.device, dtype=ns_tokens.dtype)

        q_tokens_list = []
        for i in range(self.num_sequences):
            # MeanPool(Seq_i)
            valid_mask = ~seq_padding_masks[i]  # True = valid
            valid_mask_expanded = valid_mask.unsqueeze(-1).float()  # (B, L_i, 1)
            seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)  # (B, D)
            seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)  # (B, 1)
            seq_pooled = seq_sum / seq_count  # (B, D)

            # GlobalInfo_i = Concat([item_target], NS_flat, seq_pooled_i)
            if item_part is None:
                global_info = torch.cat([ns_flat, seq_pooled], dim=-1)
            else:
                global_info = torch.cat([item_part, ns_flat, seq_pooled], dim=-1)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


class DINSequenceInterest(nn.Module):
    """Target-aware DIN pooling over one sequence domain."""

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = max(d_model, int(d_model) * max(1, int(hidden_mult)))
        self.score_mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_padding_mask: Optional[torch.Tensor],
        item_target: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = seq_tokens.shape
        target = item_target.unsqueeze(1).expand(B, L, D)
        score_input = torch.cat(
            [seq_tokens, target, seq_tokens - target, seq_tokens * target],
            dim=-1,
        )
        scores = self.score_mlp(score_input).squeeze(-1)
        if seq_padding_mask is not None:
            scores = scores.masked_fill(seq_padding_mask, float('-inf'))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0).unsqueeze(-1)
        return (seq_tokens * weights).sum(dim=1)


class NewDINSequenceInterest(nn.Module):
    """Standalone target-aware sequence pooling for the new DIN branch."""

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = max(d_model, int(d_model) * max(1, int(hidden_mult)))
        self.score_mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_padding_mask: Optional[torch.Tensor],
        item_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = seq_tokens.shape
        target = item_target.unsqueeze(1).expand(B, L, D)
        score_input = torch.cat(
            [seq_tokens, target, seq_tokens - target, seq_tokens * target],
            dim=-1,
        )
        scores = self.score_mlp(score_input).squeeze(-1)
        if seq_padding_mask is not None:
            valid = ~seq_padding_mask
            scores = scores.masked_fill(seq_padding_mask, float('-inf'))
        else:
            valid = torch.ones(B, L, dtype=torch.bool, device=seq_tokens.device)
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        interest = (seq_tokens * weights.unsqueeze(-1)).sum(dim=1)
        return interest, weights


class NewDINBranch(nn.Module):
    """Independent DIN interest tower over all sequence domains."""

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
        use_domain_gate: bool = True,
    ) -> None:
        super().__init__()
        self.num_sequences = int(num_sequences)
        self.use_domain_gate = bool(use_domain_gate)
        self.interests = nn.ModuleList([
            NewDINSequenceInterest(
                d_model=d_model,
                hidden_mult=hidden_mult,
                dropout=dropout,
            )
            for _ in range(self.num_sequences)
        ])
        if self.use_domain_gate:
            self.domain_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        else:
            self.domain_gate = None

    def forward(
        self,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        item_target: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        per_domain: List[torch.Tensor] = []
        valid_domains: List[torch.Tensor] = []
        for i, scorer in enumerate(self.interests):
            mask = seq_masks_list[i]
            interest, _weights = scorer(seq_tokens_list[i], mask, item_target)
            per_domain.append(interest)
            if mask is None:
                valid = interest.new_ones(interest.shape[0], dtype=torch.bool)
            else:
                valid = (~mask).any(dim=1)
            valid_domains.append(valid)

        interests = torch.stack(per_domain, dim=1)
        valid = torch.stack(valid_domains, dim=1)

        if self.domain_gate is not None:
            B, S, D = interests.shape
            target = item_target.unsqueeze(1).expand(B, S, D)
            gate_input = torch.cat([interests, target], dim=-1)
            scores = self.domain_gate(gate_input).squeeze(-1)
            scores = scores.masked_fill(~valid, float('-inf'))
            weights = torch.softmax(scores, dim=1)
            weights = torch.nan_to_num(weights, nan=0.0)
            weights = torch.where(valid, weights, torch.zeros_like(weights))
        else:
            weights = valid.to(interests.dtype)
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            weights = weights / denom

        global_interest = (interests * weights.unsqueeze(-1)).sum(dim=1)
        return per_domain, global_interest, weights


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        ffn_type: str = 'gelu',
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        if ffn_type == 'gelu':
            self.ffn = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Dropout(dropout)
            )
        elif ffn_type == 'swiglu':
            self.ffn = SwiGLUFFN(
                d_model=d_model,
                hidden_mult=hidden_mult,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        selector_query: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.
            selector_query: Unused; accepted for LongerEncoder API symmetry.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False,
        recent_side: str = 'head',
        ffn_type: str = 'gelu',
        topk_mode: str = 'recent',
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal
        self.recent_side = str(recent_side or 'head').lower()
        if self.recent_side not in {'head', 'tail'}:
            raise ValueError(f"Unknown seq recent_side={recent_side!r}")
        self.topk_mode = str(topk_mode or 'recent').lower()
        if self.topk_mode not in {'recent', 'q_attention'}:
            raise ValueError(
                f"Unknown longer_topk_mode={topk_mode!r}; "
                "expected recent or q_attention")

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        if ffn_type == 'gelu':
            self.ffn = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Dropout(dropout)
            )
        elif ffn_type == 'swiglu':
            self.ffn = SwiGLUFFN(
                d_model=d_model,
                hidden_mult=hidden_mult,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)

        # Right-align real tokens in the top_k output. For TAAC, raw sequence
        # index 0 is newest, so recent_side='head' gathers [0, top_k). The
        # legacy behavior uses recent_side='tail'.
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        pad_count = self.top_k - actual_k  # (B,)
        data_pos = offsets - pad_count.unsqueeze(1)
        if self.recent_side == 'head':
            indices = data_pos
        else:
            start_pos = valid_len - actual_k  # (B,)
            indices = start_pos.unsqueeze(1) + data_pos
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask: first (top_k - actual_k) positions are padding.
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def _gather_q_attention_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        selector_query: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select top-k valid sequence tokens by current Q-to-sequence score."""
        if selector_query is None:
            return self._gather_top_k(x, key_padding_mask)

        B, L, D = x.shape
        device = x.device

        selector = self.norm_q(selector_query)
        kv = self.norm_kv(x)
        q_proj = self.attn.W_q(selector)
        k_proj = self.attn.W_k(kv)
        H = self.attn.num_heads
        Hd = self.attn.head_dim
        q_proj = q_proj.view(B, selector.shape[1], H, Hd).transpose(1, 2)
        k_proj = k_proj.view(B, L, H, Hd).transpose(1, 2)
        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1))
        scores = scores / math.sqrt(float(Hd))
        scores = scores.mean(dim=(1, 2))  # (B, L), averaged over heads and Q tokens
        scores = scores.masked_fill(key_padding_mask, float('-inf'))

        _top_scores, top_indices = torch.topk(scores, k=self.top_k, dim=1)
        selected_valid = ~torch.gather(key_padding_mask, 1, top_indices)
        pad_sort_key = top_indices.new_full(top_indices.shape, -1)
        sort_key = torch.where(selected_valid, top_indices, pad_sort_key)
        sort_order = torch.argsort(sort_key, dim=1)
        indices = torch.gather(top_indices, 1, sort_order)
        valid_sorted = torch.gather(selected_valid, 1, sort_order)
        indices = torch.clamp(indices, min=0, max=L - 1)

        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)
        new_padding_mask = ~valid_sorted
        top_k_tokens = top_k_tokens * valid_sorted.unsqueeze(-1).to(top_k_tokens.dtype)
        return top_k_tokens, new_padding_mask, indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        selector_query: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.
            selector_query: (B, Nq, D), current HyFormer Q tokens used only
                when ``longer_topk_mode=q_attention``.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
        """
        B, L, D = x.shape
        if key_padding_mask is None:
            key_padding_mask = torch.zeros(B, L, dtype=torch.bool, device=x.device)

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract top_k tokens as query.
            if self.topk_mode == 'q_attention':
                q, new_mask, q_pos_indices = self._gather_q_attention_top_k(
                    x, key_padding_mask, selector_query)
            else:
                q, new_mask, q_pos_indices = self._gather_top_k(
                    x, key_padding_mask)

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out
        if new_mask is not None:
            out = out * (~new_mask).unsqueeze(-1).float()

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False,
    recent_side: str = 'head',
    ffn_type: str = 'gelu',
    longer_topk_mode: str = 'recent',
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).
        ffn_type: FFN activation/gating style for attention-based encoders.

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout, ffn_type)
    elif encoder_type == 'longer':
        return LongerEncoder(
            d_model, num_heads, top_k, hidden_mult, dropout, causal,
            recent_side, ffn_type, longer_topk_mode)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        recent_side: str = 'head',
        longer_topk_mode: str = 'recent',
        rank_mixer_mode: str = 'full',
        ffn_type: str = 'gelu',
        use_ns_self_attn: bool = False,
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal,
                recent_side=recent_side,
                longer_topk_mode=longer_topk_mode,
                ffn_type=ffn_type,
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        # RankMixer: input token count = Nq * S + Nns
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode,
            ffn_type=ffn_type,
        )
        self.ns_self_attn = (
            NSSelfAttention(d_model, num_heads, dropout)
            if use_ns_self_attn else None
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.

        Returns:
            A tuple (next_q_list, next_ns, next_seq_list, next_masks), where
            next_q_list is a list of (B, Nq, D) updated query tensors,
            next_ns is (B, Nns, D) updated non-sequence tokens,
            next_seq_list is a list of (B, L_i', D) encoded sequence tensors,
            and next_masks is a list of (B, L_i') updated padding masks.
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            result = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
                selector_query=q_tokens_list[i],
            )
            next_seq_i, mask_i = result
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            decoded_qs.append(decoded_q_i)

        # 2.5. Optional feature crossing among NS tokens before RankMixer.
        if self.ns_self_attn is not None:
            ns_tokens = self.ns_self_attn(ns_tokens)

        # 3. Token Fusion: concatenate all decoded_q + ns_tokens
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)

        # 4. Query Boosting
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # 5. Split back into per-sequence Q and NS
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks


class NSSelfAttention(nn.Module):
    """Pre-LN self-attention over NS tokens."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, ns_tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm(ns_tokens)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        return ns_tokens + self.drop(attn_out)


class CrossNet(nn.Module):
    """DCN-v2 style cross network with an identity-biased output gate."""

    def __init__(
        self,
        in_features: int,
        num_layers: int,
        low_rank: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.low_rank = max(0, int(low_rank))

        if self.low_rank > 0:
            self.U = nn.ParameterList([
                nn.Parameter(torch.empty(in_features, self.low_rank))
                for _ in range(self.num_layers)
            ])
            self.V = nn.ParameterList([
                nn.Parameter(torch.empty(self.low_rank, in_features))
                for _ in range(self.num_layers)
            ])
            for u, v in zip(self.U, self.V):
                nn.init.xavier_normal_(u)
                nn.init.xavier_normal_(v)
        else:
            self.W = nn.ParameterList([
                nn.Parameter(torch.empty(in_features, in_features))
                for _ in range(self.num_layers)
            ])
            for w in self.W:
                nn.init.xavier_normal_(w)

        self.bias = nn.ParameterList([
            nn.Parameter(torch.zeros(in_features))
            for _ in range(self.num_layers)
        ])
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.gate = nn.Parameter(torch.full((in_features,), -2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for i in range(self.num_layers):
            if self.low_rank > 0:
                cross = (xl @ self.V[i].t()) @ self.U[i].t()
            else:
                cross = xl @ self.W[i].t()
            xl = x0 * (cross + self.bias[i]) + xl
            if self.drop is not None:
                xl = self.drop(xl)
        gate = torch.sigmoid(self.gate).to(device=x.device, dtype=x.dtype)
        return gate * xl + (1.0 - gate) * x0


class SENetGating(nn.Module):
    """Identity-safe squeeze/excitation over NS tokens."""

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        reduction: int = 2,
        gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        del d_model
        mid = max(int(num_tokens) // max(1, int(reduction)), 4)
        self.token_gate = nn.Sequential(
            nn.Linear(num_tokens, mid),
            nn.ReLU(),
            nn.Linear(mid, num_tokens),
            nn.Sigmoid(),
        )
        self.residual_gate_logit = nn.Parameter(
            torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_weights = self.token_gate(x.mean(dim=-1)).unsqueeze(-1)
        token_weights = token_weights.to(device=x.device, dtype=x.dtype)
        residual_gate = torch.sigmoid(self.residual_gate_logit).to(
            device=x.device,
            dtype=x.dtype,
        )
        return x + residual_gate * (x * token_weights - x)


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class PerFidDenseEncoder(nn.Module):
    """Encode each user dense fid independently, then merge to one NS token."""

    def __init__(
        self,
        dense_specs: List[Tuple[int, int, int]],
        emb_dim: int,
        d_model: int,
        use_mask: bool = True,
    ) -> None:
        super().__init__()
        self.dense_specs = dense_specs
        self.emb_dim = emb_dim
        self.use_mask = use_mask
        self.encoders = nn.ModuleDict()
        for fid, _, length in dense_specs:
            in_dim = length * (2 if use_mask else 1)
            self.encoders[str(fid)] = nn.Sequential(
                nn.Linear(in_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.SiLU(),
            )
        self.merge_score = nn.Linear(emb_dim, 1)
        self.out_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def encode_by_fid(
        self,
        dense_feats: torch.Tensor,
        dense_mask: torch.Tensor,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        encoded: Dict[int, torch.Tensor] = {}
        valid: Dict[int, torch.Tensor] = {}
        for fid, offset, length in self.dense_specs:
            values = dense_feats[:, offset:offset + length]
            mask = dense_mask[:, offset:offset + length].to(values.dtype)
            x = torch.cat([values, mask], dim=-1) if self.use_mask else values
            encoded[fid] = self.encoders[str(fid)](x)
            valid[fid] = (mask.mean(dim=1, keepdim=True) > 0).to(values.dtype)
        return encoded, valid

    def forward(
        self,
        dense_feats: torch.Tensor,
        dense_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        encoded, valid = self.encode_by_fid(dense_feats, dense_mask)
        if not encoded:
            out_dim = self.out_proj[0].out_features
            token = dense_feats.new_zeros(dense_feats.shape[0], out_dim)
            return token, encoded, valid

        fids = [fid for fid, _, _ in self.dense_specs]
        stacked = torch.stack([encoded[fid] for fid in fids], dim=1)
        valid_stacked = torch.stack(
            [valid[fid].squeeze(-1) for fid in fids], dim=1).bool()
        scores = self.merge_score(stacked).squeeze(-1)
        scores = scores.masked_fill(~valid_stacked, float('-inf'))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        pooled = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        return F.silu(self.out_proj(pooled)), encoded, valid


class AlignedDenseIntFusion(nn.Module):
    """Fuse one shared-fid sparse embedding with its dense representation."""

    def __init__(self, emb_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(emb_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(emb_dim)

    def forward(
        self,
        int_emb: torch.Tensor,
        dense_emb: torch.Tensor,
        dense_valid: torch.Tensor,
    ) -> torch.Tensor:
        gate_input = torch.cat([int_emb, dense_emb, dense_valid], dim=-1)
        gate = self.gate(gate_input)
        return self.norm(int_emb + gate * dense_emb)


class ElementWiseAlignedDenseIntFusion(nn.Module):
    """Fuse aligned ``(int_id_i, dense_value_i)`` pairs before pooling."""

    def __init__(
        self,
        emb_dim: int,
        hidden_dim: int = 32,
        log_value: bool = False,
        value_log_scale: float = 16.0,
        value_clip: float = 8.0,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.log_value = bool(log_value)
        self.value_log_scale = max(1e-6, float(value_log_scale))
        self.value_clip = max(0.0, float(value_clip))
        self.pooling = str(pooling or "attention").lower()
        if self.pooling not in {"attention", "mean", "freq_weighted"}:
            raise ValueError(f"Unknown aligned pooling={pooling!r}")
        self.value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(emb_dim * 2 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.Sigmoid(),
        )
        self.score = nn.Linear(emb_dim, 1)
        self.norm = nn.LayerNorm(emb_dim)

    def _transform_values(self, dense_values: torch.Tensor) -> torch.Tensor:
        values = dense_values.float()
        if self.log_value:
            values = torch.sign(values) * torch.log1p(torch.abs(values)) / self.value_log_scale
        if self.value_clip > 0:
            values = torch.clamp(values, -self.value_clip, self.value_clip)
        return values

    @staticmethod
    def _masked_mean(fused: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weights = valid.to(fused.dtype)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (fused * weights.unsqueeze(-1)).sum(dim=1) / denom

    def forward(
        self,
        int_emb_all: torch.Tensor,
        dense_values: torch.Tensor,
        dense_mask: torch.Tensor,
        int_values: torch.Tensor,
        freq_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        int_valid = int_values != 0
        dense_valid = int_valid & (dense_mask > 0)
        value = self._transform_values(dense_values).to(dtype=int_emb_all.dtype)
        value = torch.where(dense_valid, value, torch.zeros_like(value))
        value_emb = self.value_proj(value.unsqueeze(-1))
        dense_valid_float = dense_valid.to(dtype=int_emb_all.dtype).unsqueeze(-1)
        gate_input = torch.cat(
            [int_emb_all, value_emb, value.unsqueeze(-1), dense_valid_float],
            dim=-1,
        )
        gate = self.gate(gate_input)
        fused = self.norm(int_emb_all + gate * value_emb * dense_valid_float)

        if self.pooling == "mean":
            return self._masked_mean(fused, int_valid)

        if self.pooling == "freq_weighted":
            if freq_values is None:
                return self._masked_mean(fused, int_valid)
            weights = torch.log1p(torch.clamp(freq_values.float(), min=0.0, max=1000.0))
            weights = torch.where(int_valid, weights, torch.zeros_like(weights))
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return (fused * weights.unsqueeze(-1).to(dtype=fused.dtype)).sum(dim=1) / denom

        scores = self.score(fused).squeeze(-1)
        scores = scores.masked_fill(~int_valid, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return (fused * weights.unsqueeze(-1)).sum(dim=1)


class ValueResidualAlignedDenseIntFusion(nn.Module):
    """Add a value-weighted aligned-pair residual to the base sparse embedding.

    Unlike ``ElementWiseAlignedDenseIntFusion``, this module preserves the
    original sparse pooled embedding path and only learns an additive delta
    from aligned ``(int_id_i, dense_value_i)`` pairs.  The final delta layer is
    zero-initialized, so enabling this module starts from the same behavior as
    the base sparse feature and can learn in the residual direction.
    """

    def __init__(
        self,
        emb_dim: int,
        hidden_dim: int = 32,
        log_value: bool = False,
        value_log_scale: float = 16.0,
        value_clip: float = 8.0,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.log_value = bool(log_value)
        self.value_log_scale = max(1e-6, float(value_log_scale))
        self.value_clip = max(0.0, float(value_clip))
        self.pooling = str(pooling or "attention").lower()
        if self.pooling not in {"attention", "mean", "freq_weighted"}:
            raise ValueError(f"Unknown aligned pooling={pooling!r}")

        self.summary_proj = nn.Sequential(
            nn.Linear(4, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        fusion_dim = emb_dim * 4
        self.delta = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.constant_(self.gate[-2].bias, -2.0)

    def _transform_values(self, dense_values: torch.Tensor) -> torch.Tensor:
        values = dense_values.float()
        if self.log_value:
            values = torch.sign(values) * torch.log1p(torch.abs(values)) / self.value_log_scale
        if self.value_clip > 0:
            values = torch.clamp(values, -self.value_clip, self.value_clip)
        return values

    def _value_weights(
        self,
        value: torch.Tensor,
        valid: torch.Tensor,
        freq_values: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.pooling == "mean":
            weights = valid.to(value.dtype)
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            return weights / denom

        if self.pooling == "freq_weighted" and freq_values is not None:
            freq_w = torch.log1p(torch.clamp(freq_values.float(), min=0.0, max=1000.0))
            value_w = torch.clamp(value.float(), min=0.0) + 1e-6
            weights = torch.where(valid, value_w * freq_w, torch.zeros_like(value_w))
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return weights / denom

        scores = value.masked_fill(~valid, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return torch.where(valid, weights, torch.zeros_like(weights))

    def _value_summary(
        self,
        dense_values: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        raw_pos = torch.where(
            valid,
            torch.clamp(dense_values.float(), min=0.0),
            torch.zeros_like(dense_values.float()),
        )
        sum_raw = raw_pos.sum(dim=1, keepdim=True)
        max_raw = raw_pos.max(dim=1, keepdim=True).values
        valid_count = valid.to(raw_pos.dtype).sum(dim=1, keepdim=True)
        log_sum = torch.log1p(sum_raw) / self.value_log_scale
        max_log = torch.log1p(max_raw) / self.value_log_scale
        top1_share = max_raw / sum_raw.clamp(min=1e-6)
        len_scale = math.log1p(float(max(int(dense_values.shape[1]), 1)))
        len_log = torch.log1p(valid_count) / max(len_scale, 1e-6)
        return torch.cat([log_sum, max_log, top1_share, len_log], dim=-1)

    def forward(
        self,
        base_emb: torch.Tensor,
        int_emb_all: torch.Tensor,
        dense_values: torch.Tensor,
        dense_mask: torch.Tensor,
        int_values: torch.Tensor,
        freq_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        int_valid = int_values != 0
        dense_valid = int_valid & (dense_mask > 0)
        value = self._transform_values(dense_values).to(dtype=int_emb_all.dtype)
        value = torch.where(dense_valid, value, torch.zeros_like(value))
        weights = self._value_weights(value, dense_valid, freq_values)
        pair_emb = (int_emb_all * weights.unsqueeze(-1).to(dtype=int_emb_all.dtype)).sum(dim=1)

        summary = self._value_summary(dense_values, dense_valid)
        summary_emb = self.summary_proj(
            summary.to(device=base_emb.device, dtype=base_emb.dtype)
        )
        pair_emb = pair_emb.to(device=base_emb.device, dtype=base_emb.dtype)
        fusion_input = torch.cat(
            [base_emb, pair_emb, base_emb * pair_emb, summary_emb],
            dim=-1,
        )
        delta = self.delta(fusion_input)
        gate = self.gate(fusion_input)
        return base_emb + gate * delta


class SimpleAlignedDenseIntFusion(nn.Module):
    """Low-capacity aligned pair correction added to the base sparse embedding."""

    def __init__(
        self,
        emb_dim: int,
        log_value: bool = False,
        value_log_scale: float = 16.0,
        value_clip: float = 8.0,
        pooling: str = "attention",
        residual_scale: float = 0.2,
        use_gate: bool = False,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.log_value = bool(log_value)
        self.value_log_scale = max(1e-6, float(value_log_scale))
        self.value_clip = max(0.0, float(value_clip))
        self.pooling = str(pooling or "attention").lower()
        if self.pooling not in {"attention", "mean", "freq_weighted"}:
            raise ValueError(f"Unknown aligned pooling={pooling!r}")
        self.residual_scale = float(residual_scale)
        self.use_gate = bool(use_gate)
        self.gate = nn.Linear(4, 1) if self.use_gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def _transform_values(self, dense_values: torch.Tensor) -> torch.Tensor:
        values = dense_values.float()
        if self.log_value:
            values = torch.sign(values) * torch.log1p(torch.abs(values)) / self.value_log_scale
        if self.value_clip > 0:
            values = torch.clamp(values, -self.value_clip, self.value_clip)
        return values

    def _value_weights(
        self,
        value: torch.Tensor,
        valid: torch.Tensor,
        freq_values: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.pooling == "mean":
            weights = valid.to(value.dtype)
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            return weights / denom

        if self.pooling == "freq_weighted" and freq_values is not None:
            freq_w = torch.log1p(torch.clamp(freq_values.float(), min=0.0, max=1000.0))
            value_w = torch.clamp(value.float(), min=0.0) + 1e-6
            weights = torch.where(valid, value_w * freq_w, torch.zeros_like(value_w))
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return weights / denom

        scores = value.masked_fill(~valid, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return torch.where(valid, weights, torch.zeros_like(weights))

    def _value_summary(
        self,
        dense_values: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        raw_pos = torch.where(
            valid,
            torch.clamp(dense_values.float(), min=0.0),
            torch.zeros_like(dense_values.float()),
        )
        sum_raw = raw_pos.sum(dim=1, keepdim=True)
        max_raw = raw_pos.max(dim=1, keepdim=True).values
        valid_count = valid.to(raw_pos.dtype).sum(dim=1, keepdim=True)
        log_sum = torch.log1p(sum_raw) / self.value_log_scale
        max_log = torch.log1p(max_raw) / self.value_log_scale
        top1_share = max_raw / sum_raw.clamp(min=1e-6)
        len_scale = math.log1p(float(max(int(dense_values.shape[1]), 1)))
        len_log = torch.log1p(valid_count) / max(len_scale, 1e-6)
        return torch.cat([log_sum, max_log, top1_share, len_log], dim=-1)

    def forward(
        self,
        base_emb: torch.Tensor,
        int_emb_all: torch.Tensor,
        dense_values: torch.Tensor,
        dense_mask: torch.Tensor,
        int_values: torch.Tensor,
        freq_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        int_valid = int_values != 0
        dense_valid = int_valid & (dense_mask > 0)
        value = self._transform_values(dense_values).to(dtype=int_emb_all.dtype)
        value = torch.where(dense_valid, value, torch.zeros_like(value))
        weights = self._value_weights(value, dense_valid, freq_values)
        pair_emb = (int_emb_all * weights.unsqueeze(-1).to(dtype=int_emb_all.dtype)).sum(dim=1)
        pair_emb = pair_emb.to(device=base_emb.device, dtype=base_emb.dtype)
        has_valid = dense_valid.any(dim=1, keepdim=True).to(
            device=base_emb.device,
            dtype=base_emb.dtype,
        )
        residual = (pair_emb - base_emb) * has_valid

        scale = base_emb.new_tensor(self.residual_scale)
        if self.gate is not None:
            summary = self._value_summary(dense_values, dense_valid)
            gate = torch.sigmoid(
                self.gate(summary.to(device=base_emb.device, dtype=base_emb.dtype))
            )
            scale = scale * gate
        return base_emb + scale * residual


def _tokenizer_field_key(
    key_prefix: str,
    feature_ids: Sequence[int],
    fid_idx: int,
) -> str:
    fid = int(feature_ids[fid_idx]) if fid_idx < len(feature_ids) else int(fid_idx)
    return f"{key_prefix}_{fid}"


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0,
                 feature_ids: Optional[List[int]] = None,
                 key_prefix: str = "int_feats",
                 kind: str = "int",
                 multi_value_pool: str = "mean",
                 use_freq_bucket_embedding: bool = False,
                 freq_bucket_dim: int = 8,
                 freq_bucket_boundaries: Any = "1,5,20,100,1000") -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold
        self.feature_ids = list(feature_ids or range(len(feature_specs)))
        self.key_prefix = key_prefix
        self.kind = kind
        self.multi_value_pool = str(multi_value_pool or "mean")
        if self.multi_value_pool not in {"mean", "freq_weighted"}:
            raise ValueError(f"Unknown multi_value_pool={multi_value_pool!r}")
        self.use_freq_bucket_embedding = bool(use_freq_bucket_embedding)
        self.freq_bucket_dim = int(freq_bucket_dim)

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        if self.use_freq_bucket_embedding:
            self.freq_bucket_embedding = nn.Embedding(
                num_frequency_buckets(freq_bucket_boundaries),
                self.freq_bucket_dim,
                padding_idx=0,
            )
            self.freq_bucket_proj = (
                nn.Identity()
                if self.freq_bucket_dim == emb_dim
                else nn.Linear(self.freq_bucket_dim, emb_dim, bias=False)
            )
        else:
            self.freq_bucket_embedding = None
            self.freq_bucket_proj = None

        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def iter_sparse_embedding_entries(self, module_prefix: str):
        for fid_idx, (vs, _, _) in enumerate(self.feature_specs):
            real_idx = self._emb_index[fid_idx]
            if real_idx == -1:
                continue
            emb = self.embs[real_idx]
            field_key = _tokenizer_field_key(
                self.key_prefix, self.feature_ids, fid_idx)
            fid = int(self.feature_ids[fid_idx]) if fid_idx < len(self.feature_ids) else fid_idx
            yield field_key, {
                "field_key": field_key,
                "kind": self.kind,
                "fid": fid,
                "domain": None,
                "vocab_size": int(vs),
                "num_embeddings": int(emb.num_embeddings),
                "module_path": f"{module_prefix}.embs.{real_idx}",
                "data_ptr": int(emb.weight.data_ptr()),
                "embedding": emb,
            }

    def _add_freq_bucket_embedding(
        self,
        emb_values: torch.Tensor,
        bucket_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            not self.use_freq_bucket_embedding
            or self.freq_bucket_embedding is None
            or bucket_ids is None
        ):
            return emb_values
        bucket_emb = self.freq_bucket_embedding(bucket_ids.long())
        bucket_emb = self.freq_bucket_proj(bucket_emb).to(dtype=emb_values.dtype)
        return emb_values + bucket_emb

    @staticmethod
    def _freq_weighted_pool(
        emb_all: torch.Tensor,
        vals: torch.Tensor,
        freq_vals: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if freq_vals is None:
            mask = (vals != 0).float().unsqueeze(-1)
            count = mask.sum(dim=1).clamp(min=1)
            return (emb_all * mask).sum(dim=1) / count
        weights = torch.log1p(torch.clamp(freq_vals.float(), min=0.0, max=1000.0))
        weights = torch.where(vals != 0, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return (emb_all * weights.unsqueeze(-1)).sum(dim=1) / denom

    def _embed_one_fid(
        self,
        int_feats: torch.Tensor,
        fid_idx: int,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Embed one schema fid into a single ``emb_dim`` vector."""
        _, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        if emb_real_idx == -1:
            return int_feats.new_zeros(int_feats.shape[0], self.emb_dim, dtype=torch.float)

        field_key = _tokenizer_field_key(self.key_prefix, self.feature_ids, fid_idx)
        bypass_sparse_freq = is_abs_time_user_int_field(field_key)
        emb_layer = self.embs[emb_real_idx]
        if length == 1:
            out = emb_layer(int_feats[:, offset].long())
            bucket_vals = (
                freq_bucket_feats[:, offset]
                if freq_bucket_feats is not None and not bypass_sparse_freq else None
            )
            return self._add_freq_bucket_embedding(out, bucket_vals)

        vals = int_feats[:, offset:offset + length].long()
        emb_all = emb_layer(vals)
        bucket_vals = (
            freq_bucket_feats[:, offset:offset + length]
            if freq_bucket_feats is not None and not bypass_sparse_freq else None
        )
        emb_all = self._add_freq_bucket_embedding(emb_all, bucket_vals)
        mask = (vals != 0).float().unsqueeze(-1)
        if self.multi_value_pool == "freq_weighted" and not bypass_sparse_freq:
            freq_vals = (
                freq_feats[:, offset:offset + length]
                if freq_feats is not None else None
            )
            return self._freq_weighted_pool(emb_all, vals, freq_vals)
        count = mask.sum(dim=1).clamp(min=1)
        return (emb_all * mask).sum(dim=1) / count

    def _embed_one_fid_positions(
        self,
        int_feats: torch.Tensor,
        fid_idx: int,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return per-position ids, embeddings, and optional train frequencies."""
        _, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        field_key = _tokenizer_field_key(self.key_prefix, self.feature_ids, fid_idx)
        bypass_sparse_freq = is_abs_time_user_int_field(field_key)
        if emb_real_idx == -1:
            vals = int_feats[:, offset:offset + length].long()
            emb_all = int_feats.new_zeros(
                vals.shape[0], vals.shape[1], self.emb_dim, dtype=torch.float)
        else:
            emb_layer = self.embs[emb_real_idx]
            vals = int_feats[:, offset:offset + length].long()
            emb_all = emb_layer(vals)
            bucket_vals = (
                freq_bucket_feats[:, offset:offset + length]
                if freq_bucket_feats is not None and not bypass_sparse_freq else None
            )
            emb_all = self._add_freq_bucket_embedding(emb_all, bucket_vals)
        freq_vals = (
            freq_feats[:, offset:offset + length]
            if freq_feats is not None and not bypass_sparse_freq else None
        )
        return vals, emb_all, freq_vals

    def forward(
        self,
        int_feats: torch.Tensor,
        fid_overrides: Optional[Dict[int, torch.Tensor]] = None,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.
            fid_overrides: optional pre-fused fid embeddings keyed by fid index.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                if fid_overrides and fid_idx in fid_overrides:
                    fid_emb = fid_overrides[fid_idx]
                else:
                    fid_emb = self._embed_one_fid(
                        int_feats,
                        fid_idx,
                        freq_feats=freq_feats,
                        freq_bucket_feats=freq_bucket_feats,
                    )
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids*emb_dim)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
        feature_ids: Optional[List[int]] = None,
        key_prefix: str = "int_feats",
        kind: str = "int",
        multi_value_pool: str = "mean",
        use_freq_bucket_embedding: bool = False,
        freq_bucket_dim: int = 8,
        freq_bucket_boundaries: Any = "1,5,20,100,1000",
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold
        self.feature_ids = list(feature_ids or range(len(feature_specs)))
        self.key_prefix = key_prefix
        self.kind = kind
        self.multi_value_pool = str(multi_value_pool or "mean")
        if self.multi_value_pool not in {"mean", "freq_weighted"}:
            raise ValueError(f"Unknown multi_value_pool={multi_value_pool!r}")
        self.use_freq_bucket_embedding = bool(use_freq_bucket_embedding)
        self.freq_bucket_dim = int(freq_bucket_dim)

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        if self.use_freq_bucket_embedding:
            self.freq_bucket_embedding = nn.Embedding(
                num_frequency_buckets(freq_bucket_boundaries),
                self.freq_bucket_dim,
                padding_idx=0,
            )
            self.freq_bucket_proj = (
                nn.Identity()
                if self.freq_bucket_dim == emb_dim
                else nn.Linear(self.freq_bucket_dim, emb_dim, bias=False)
            )
        else:
            self.freq_bucket_embedding = None
            self.freq_bucket_proj = None

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def iter_sparse_embedding_entries(self, module_prefix: str):
        for fid_idx, (vs, _, _) in enumerate(self.feature_specs):
            real_idx = self._emb_index[fid_idx]
            if real_idx == -1:
                continue
            emb = self.embs[real_idx]
            field_key = _tokenizer_field_key(
                self.key_prefix, self.feature_ids, fid_idx)
            fid = int(self.feature_ids[fid_idx]) if fid_idx < len(self.feature_ids) else fid_idx
            yield field_key, {
                "field_key": field_key,
                "kind": self.kind,
                "fid": fid,
                "domain": None,
                "vocab_size": int(vs),
                "num_embeddings": int(emb.num_embeddings),
                "module_path": f"{module_prefix}.embs.{real_idx}",
                "data_ptr": int(emb.weight.data_ptr()),
                "embedding": emb,
            }

    def _add_freq_bucket_embedding(
        self,
        emb_values: torch.Tensor,
        bucket_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            not self.use_freq_bucket_embedding
            or self.freq_bucket_embedding is None
            or bucket_ids is None
        ):
            return emb_values
        bucket_emb = self.freq_bucket_embedding(bucket_ids.long())
        bucket_emb = self.freq_bucket_proj(bucket_emb).to(dtype=emb_values.dtype)
        return emb_values + bucket_emb

    @staticmethod
    def _freq_weighted_pool(
        emb_all: torch.Tensor,
        vals: torch.Tensor,
        freq_vals: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if freq_vals is None:
            mask = (vals != 0).float().unsqueeze(-1)
            count = mask.sum(dim=1).clamp(min=1)
            return (emb_all * mask).sum(dim=1) / count
        weights = torch.log1p(torch.clamp(freq_vals.float(), min=0.0, max=1000.0))
        weights = torch.where(vals != 0, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return (emb_all * weights.unsqueeze(-1)).sum(dim=1) / denom

    def _embed_one_fid(
        self,
        int_feats: torch.Tensor,
        fid_idx: int,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Embed one schema fid into a single ``emb_dim`` vector."""
        _, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        if emb_real_idx == -1:
            return int_feats.new_zeros(int_feats.shape[0], self.emb_dim, dtype=torch.float)

        field_key = _tokenizer_field_key(self.key_prefix, self.feature_ids, fid_idx)
        bypass_sparse_freq = is_abs_time_user_int_field(field_key)
        emb_layer = self.embs[emb_real_idx]
        if length == 1:
            out = emb_layer(int_feats[:, offset].long())
            bucket_vals = (
                freq_bucket_feats[:, offset]
                if freq_bucket_feats is not None and not bypass_sparse_freq else None
            )
            return self._add_freq_bucket_embedding(out, bucket_vals)

        vals = int_feats[:, offset:offset + length].long()
        emb_all = emb_layer(vals)
        bucket_vals = (
            freq_bucket_feats[:, offset:offset + length]
            if freq_bucket_feats is not None and not bypass_sparse_freq else None
        )
        emb_all = self._add_freq_bucket_embedding(emb_all, bucket_vals)
        mask = (vals != 0).float().unsqueeze(-1)
        if self.multi_value_pool == "freq_weighted" and not bypass_sparse_freq:
            freq_vals = (
                freq_feats[:, offset:offset + length]
                if freq_feats is not None else None
            )
            return self._freq_weighted_pool(emb_all, vals, freq_vals)
        count = mask.sum(dim=1).clamp(min=1)
        return (emb_all * mask).sum(dim=1) / count

    def _embed_one_fid_positions(
        self,
        int_feats: torch.Tensor,
        fid_idx: int,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return per-position ids, embeddings, and optional train frequencies."""
        _, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        field_key = _tokenizer_field_key(self.key_prefix, self.feature_ids, fid_idx)
        bypass_sparse_freq = is_abs_time_user_int_field(field_key)
        if emb_real_idx == -1:
            vals = int_feats[:, offset:offset + length].long()
            emb_all = int_feats.new_zeros(
                vals.shape[0], vals.shape[1], self.emb_dim, dtype=torch.float)
        else:
            emb_layer = self.embs[emb_real_idx]
            vals = int_feats[:, offset:offset + length].long()
            emb_all = emb_layer(vals)
            bucket_vals = (
                freq_bucket_feats[:, offset:offset + length]
                if freq_bucket_feats is not None and not bypass_sparse_freq else None
            )
            emb_all = self._add_freq_bucket_embedding(emb_all, bucket_vals)
        freq_vals = (
            freq_feats[:, offset:offset + length]
            if freq_feats is not None and not bypass_sparse_freq else None
        )
        return vals, emb_all, freq_vals

    def forward(
        self,
        int_feats: torch.Tensor,
        fid_overrides: Optional[Dict[int, torch.Tensor]] = None,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.
            fid_overrides: optional pre-fused fid embeddings keyed by fid index.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                if fid_overrides and fid_idx in fid_overrides:
                    fid_emb = fid_overrides[fid_idx]
                else:
                    fid_emb = self._embed_one_fid(
                        int_feats,
                        fid_idx,
                        freq_feats=freq_feats,
                        freq_bucket_feats=freq_bucket_feats,
                    )
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class UserPairTokenizer(nn.Module):
    """Build compact tokens from official aligned user ``(int, dense)`` pairs."""

    def __init__(
        self,
        pair_feature_specs: List[Tuple[int, int, int]],
        dense_specs_by_fid: Dict[int, Tuple[int, int]],
        group_fids: List[List[int]],
        emb_dim: int,
        d_model: int,
        feature_ids: List[int],
        key_prefix: str = "user_int_feats",
        kind: str = "user_pair",
        multi_value_pool: str = "freq_weighted",
        use_freq_bucket_embedding: bool = False,
        freq_bucket_dim: int = 8,
        freq_bucket_boundaries: Any = "1,5,20,100,1000",
        value_log_scale: float = 16.0,
        value_clip: float = 8.0,
        value_weight_mode: str = "log_norm",
        gate_init: float = -2.0,
        merge_groups: bool = False,
        use_shared_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.feature_specs = list(pair_feature_specs)
        self.dense_specs_by_fid = {
            int(fid): (int(offset), int(length))
            for fid, (offset, length) in dense_specs_by_fid.items()
        }
        self.feature_ids = [int(fid) for fid in feature_ids]
        self.fid_to_local_idx = {
            int(fid): idx for idx, fid in enumerate(self.feature_ids)
        }
        self.group_fids = [
            [int(fid) for fid in group if int(fid) in self.fid_to_local_idx]
            for group in group_fids
        ]
        self.group_fids = [group for group in self.group_fids if group]
        self.emb_dim = int(emb_dim)
        self.d_model = int(d_model)
        self.key_prefix = key_prefix
        self.kind = kind
        self.multi_value_pool = str(multi_value_pool or "freq_weighted")
        if self.multi_value_pool not in {"mean", "freq_weighted"}:
            raise ValueError(f"Unknown pair multi_value_pool={multi_value_pool!r}")
        self.use_freq_bucket_embedding = bool(use_freq_bucket_embedding)
        self.freq_bucket_dim = int(freq_bucket_dim)
        self.value_log_scale = max(1e-6, float(value_log_scale))
        self.value_clip = max(0.0, float(value_clip))
        self.value_weight_mode = str(value_weight_mode or "log_norm").lower()
        if self.value_weight_mode not in {"log_norm", "rank_decay", "rank_log_mix"}:
            raise ValueError(
                f"Unknown pair value_weight_mode={value_weight_mode!r}; "
                "expected 'log_norm', 'rank_decay', or 'rank_log_mix'.")
        self.merge_groups = bool(merge_groups) and len(self.group_fids) > 1
        self.use_shared_embeddings = bool(use_shared_embeddings)

        embs = []
        for vs, _offset, _length in self.feature_specs:
            if self.use_shared_embeddings or int(vs) <= 0:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, self.emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        self._emb_index: List[int] = []
        real_idx = 0
        for e in embs:
            if e is None:
                self._emb_index.append(-1)
            else:
                self._emb_index.append(real_idx)
                real_idx += 1

        if self.use_freq_bucket_embedding:
            self.freq_bucket_embedding = nn.Embedding(
                num_frequency_buckets(freq_bucket_boundaries),
                self.freq_bucket_dim,
                padding_idx=0,
            )
            self.freq_bucket_proj = (
                nn.Identity()
                if self.freq_bucket_dim == self.emb_dim
                else nn.Linear(self.freq_bucket_dim, self.emb_dim, bias=False)
            )
        else:
            self.freq_bucket_embedding = None
            self.freq_bucket_proj = None

        self.gates = nn.ModuleDict()
        self.fid_norms = nn.ModuleDict()
        for fid in self.feature_ids:
            gate = nn.Linear(6, 1)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, float(gate_init))
            self.gates[str(fid)] = gate
            self.fid_norms[str(fid)] = nn.LayerNorm(self.emb_dim)

        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * self.emb_dim, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            for group in self.group_fids
        ])
        self.group_merge_proj = (
            nn.Sequential(
                nn.Linear(len(self.group_fids) * self.d_model, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            if self.merge_groups else None
        )

    @property
    def num_tokens(self) -> int:
        if self.merge_groups and self.group_fids:
            return 1
        return len(self.group_fids)

    def iter_sparse_embedding_entries(self, module_prefix: str):
        for fid_idx, (vs, _, _) in enumerate(self.feature_specs):
            real_idx = self._emb_index[fid_idx]
            if real_idx == -1:
                continue
            emb = self.embs[real_idx]
            field_key = _tokenizer_field_key(
                self.key_prefix, self.feature_ids, fid_idx)
            fid = int(self.feature_ids[fid_idx]) if fid_idx < len(self.feature_ids) else fid_idx
            yield field_key, {
                "field_key": field_key,
                "kind": self.kind,
                "fid": fid,
                "domain": None,
                "vocab_size": int(vs),
                "num_embeddings": int(emb.num_embeddings),
                "module_path": f"{module_prefix}.embs.{real_idx}",
                "data_ptr": int(emb.weight.data_ptr()),
                "embedding": emb,
            }

    def _add_freq_bucket_embedding(
        self,
        emb_values: torch.Tensor,
        bucket_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            not self.use_freq_bucket_embedding
            or self.freq_bucket_embedding is None
            or bucket_ids is None
        ):
            return emb_values
        bucket_emb = self.freq_bucket_embedding(bucket_ids.long())
        bucket_emb = self.freq_bucket_proj(bucket_emb).to(dtype=emb_values.dtype)
        return emb_values + bucket_emb

    def _pool_base(
        self,
        emb_all: torch.Tensor,
        valid: torch.Tensor,
        freq_vals: Optional[torch.Tensor],
    ) -> torch.Tensor:
        valid_float = valid.to(dtype=emb_all.dtype)
        if self.multi_value_pool == "freq_weighted" and freq_vals is not None:
            weights = torch.log1p(torch.clamp(freq_vals.float(), min=0.0, max=1000.0))
            weights = torch.where(valid, weights, torch.zeros_like(weights))
            denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return (emb_all * weights.to(dtype=emb_all.dtype).unsqueeze(-1)).sum(dim=1) / denom
        denom = valid_float.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (emb_all * valid_float.unsqueeze(-1)).sum(dim=1) / denom

    def _transform_values(self, dense_values: torch.Tensor) -> torch.Tensor:
        values = torch.log1p(torch.clamp(dense_values.float(), min=0.0))
        values = values / self.value_log_scale
        if self.value_clip > 0:
            values = torch.clamp(values, min=0.0, max=self.value_clip)
        return values

    @staticmethod
    def _normalize_weights(
        weights: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=1, keepdim=True)
        valid_float = valid.to(dtype=weights.dtype)
        valid_count = valid_float.sum(dim=1, keepdim=True)
        fallback = valid_float / valid_count.clamp(min=1.0)
        return torch.where(
            denom > 1e-6,
            weights / denom.clamp(min=1e-6),
            fallback,
        )

    def _rank_decay_weights(
        self,
        like: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        length = int(like.shape[1])
        ranks = torch.arange(
            length,
            device=like.device,
            dtype=like.dtype,
        )
        # Pair dense arrays are mostly sorted descending. This fixed decay keeps
        # the rank signal without letting raw magnitudes dominate the token.
        rank_scores = 1.0 / torch.log2(ranks + 2.0)
        rank_scores = rank_scores.unsqueeze(0).expand_as(like)
        return self._normalize_weights(rank_scores, valid)

    def _value_weights(
        self,
        transformed_values: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        log_weights = self._normalize_weights(transformed_values, valid)
        if self.value_weight_mode == "log_norm":
            return log_weights

        rank_weights = self._rank_decay_weights(transformed_values, valid)
        if self.value_weight_mode == "rank_decay":
            return rank_weights

        return 0.5 * log_weights + 0.5 * rank_weights

    def _embed_pair_fid(
        self,
        int_feats: torch.Tensor,
        dense_feats: torch.Tensor,
        dense_mask: torch.Tensor,
        fid: int,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
        shared_fid_embedder: Optional[
            Callable[[int], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        local_idx = self.fid_to_local_idx[int(fid)]
        vs, int_offset, length = self.feature_specs[local_idx]
        dense_offset, dense_len = self.dense_specs_by_fid[int(fid)]
        if int(length) != int(dense_len):
            raise ValueError(
                f"Pair fid={fid} length mismatch: int length={length}, "
                f"dense length={dense_len}")

        if self.use_shared_embeddings:
            if shared_fid_embedder is None:
                raise ValueError(
                    "UserPairTokenizer was configured for shared embeddings, "
                    "but no shared_fid_embedder was provided.")
            vals, emb_all, freq_vals = shared_fid_embedder(int(fid))
            vals = vals.long()
        else:
            vals = int_feats[:, int_offset:int_offset + length].long()
            emb_real_idx = self._emb_index[local_idx]
            if emb_real_idx == -1 or int(vs) <= 0:
                emb_all = int_feats.new_zeros(
                    vals.shape[0], vals.shape[1], self.emb_dim, dtype=torch.float)
            else:
                emb_all = self.embs[emb_real_idx](vals)
                bucket_vals = (
                    freq_bucket_feats[:, int_offset:int_offset + length]
                    if freq_bucket_feats is not None else None
                )
                emb_all = self._add_freq_bucket_embedding(emb_all, bucket_vals)
            freq_vals = (
                freq_feats[:, int_offset:int_offset + length].to(device=emb_all.device)
                if freq_feats is not None else None
            )

        dense_values = dense_feats[:, dense_offset:dense_offset + dense_len]
        dense_valid = dense_mask[:, dense_offset:dense_offset + dense_len] > 0
        dense_values = dense_values.to(device=emb_all.device)
        dense_valid = dense_valid.to(device=emb_all.device)
        vals = vals.to(device=emb_all.device)
        valid = (vals != 0) & dense_valid

        base_emb = self._pool_base(emb_all, valid, freq_vals)
        transformed = self._transform_values(dense_values).to(device=emb_all.device)
        valid_float = valid.to(dtype=emb_all.dtype)
        valid_count = valid_float.sum(dim=1, keepdim=True)
        value_weights = self._value_weights(transformed, valid).to(dtype=emb_all.dtype)
        value_emb = (emb_all * value_weights.unsqueeze(-1)).sum(dim=1)

        max_value = torch.where(
            valid,
            transformed,
            transformed.new_full(transformed.shape, float("-inf")),
        ).max(dim=1, keepdim=True).values
        max_value = torch.where(torch.isfinite(max_value), max_value, torch.zeros_like(max_value))
        raw_weights = torch.where(valid, transformed, torch.zeros_like(transformed))
        sum_value = raw_weights.sum(dim=1, keepdim=True)
        mean_value = sum_value / valid_count.clamp(min=1.0)
        valid_ratio = valid_float.mean(dim=1, keepdim=True)
        log_len = torch.log1p(valid_count) / math.log1p(max(1, int(length)))
        top1_share = max_value / sum_value.clamp(min=1e-6)
        top1_share = torch.where(sum_value > 1e-6, top1_share, torch.zeros_like(top1_share))

        summary = torch.cat([
            valid_ratio,
            log_len,
            mean_value,
            max_value,
            sum_value,
            top1_share,
        ], dim=-1).to(device=emb_all.device, dtype=emb_all.dtype)
        gate = torch.sigmoid(self.gates[str(fid)](summary))
        has_valid = (valid_count > 0).to(dtype=emb_all.dtype)
        pair_emb = base_emb + gate * (value_emb - base_emb)
        pair_emb = pair_emb * has_valid
        return self.fid_norms[str(fid)](pair_emb)

    def forward(
        self,
        int_feats: torch.Tensor,
        dense_feats: torch.Tensor,
        dense_mask: torch.Tensor,
        freq_feats: Optional[torch.Tensor] = None,
        freq_bucket_feats: Optional[torch.Tensor] = None,
        shared_fid_embedder: Optional[
            Callable[[int], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        tokens = []
        for group, proj in zip(self.group_fids, self.group_projs):
            fid_embs = [
                self._embed_pair_fid(
                    int_feats,
                    dense_feats,
                    dense_mask,
                    fid,
                    freq_feats=freq_feats,
                    freq_bucket_feats=freq_bucket_feats,
                    shared_fid_embedder=shared_fid_embedder,
                )
                for fid in group
            ]
            cat_emb = torch.cat(fid_embs, dim=-1)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))
        if not tokens:
            return int_feats.new_zeros(int_feats.shape[0], 0, self.d_model, dtype=torch.float)
        group_tokens = torch.cat(tokens, dim=1)
        if self.group_merge_proj is not None:
            merged = group_tokens.reshape(group_tokens.shape[0], -1)
            return F.silu(self.group_merge_proj(merged)).unsqueeze(1)
        return group_tokens


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_recent_side: str = 'head',
        longer_topk_mode: str = 'recent',
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        ffn_type: str = 'gelu',
        user_int_feature_ids: Optional[List[int]] = None,
        item_int_feature_ids: Optional[List[int]] = None,
        seq_feature_ids: Optional[Dict[str, List[int]]] = None,
        seq_field_prefixes: Optional[Dict[str, str]] = None,
        seq_numeric_dims: Optional[Dict[str, int]] = None,
        user_dense_feature_specs: Optional[List[Tuple[int, int, int]]] = None,
        dense_encoder_type: str = 'linear',
        aligned_user_fids: Union[str, Sequence[int], None] = None,
        aligned_hidden: int = 32,
        aligned_fusion_type: str = 'field',
        aligned_log_value_fids: Union[str, Sequence[int], None] = None,
        aligned_value_log_scale: float = 16.0,
        aligned_value_clip: float = 8.0,
        aligned_pooling: str = 'attention',
        aligned_simple_scale: float = 0.2,
        aligned_dense_token_mode: str = 'all',
        use_cont_time_feats: bool = False,
        time_feat_dim: int = 4,
        use_din_aux: bool = False,
        din_hidden_mult: int = 2,
        use_new_din: bool = False,
        new_din_fusion: str = 'output',
        new_din_hidden_mult: int = 2,
        new_din_domain_gate: bool = True,
        new_din_detach_target: bool = False,
        use_din_item_id_target: bool = False,
        din_item_id_hash_buckets: int = 262144,
        din_item_id_target_mode: str = 'residual',
        din_item_id_target_gate_init: float = -2.0,
        use_global_context_residual: bool = False,
        use_global_context_token: bool = False,
        global_context_gate_init: float = -3.0,
        use_ue_item_cross: bool = False,
        ue_item_cross_mode: str = 'residual',
        ue_item_cross_formula: str = 'rich',
        ue_item_cross_user_dense_fids: Union[str, Sequence[int], None] = '61,87',
        ue_item_cross_gate_init: float = -2.0,
        use_ns_output_fusion: bool = False,
        ns_output_fusion_gate_init: float = -2.0,
        use_item_target_in_qgen: bool = False,
        use_ns_self_attn: bool = False,
        num_cross_layers: int = 0,
        cross_low_rank: int = 64,
        cross_dropout: float = 0.1,
        use_se_net: bool = False,
        se_reduction: int = 2,
        se_gate_init: float = -2.0,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        use_user_dense_mask: bool = False,
        multi_value_pool: str = 'mean',
        use_freq_bucket_embedding: bool = False,
        freq_bucket_boundaries: Any = '1,5,20,100,1000',
        freq_bucket_dim: int = 8,
        use_pair_tokens: bool = False,
        pair_user_fids: Union[str, Sequence[int], None] = None,
        pair_token_groups: Union[str, Sequence[Sequence[int]], None] = None,
        pair_pooling: str = 'freq_weighted',
        pair_value_log_scale: float = 16.0,
        pair_value_clip: float = 8.0,
        pair_value_weight_mode: str = 'log_norm',
        pair_gate_init: float = -2.0,
        pair_merge_groups: bool = False,
        pair_keep_user_int_path: bool = False,
        pair_fuse_with_user_dense: bool = False,
        pair_dense_fusion_beta: float = 0.2,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.longer_topk_mode = str(longer_topk_mode or 'recent').lower()
        if self.longer_topk_mode not in {'recent', 'q_attention'}:
            raise ValueError(
                f"Unknown longer_topk_mode={longer_topk_mode!r}; "
                "expected recent or q_attention")
        self.use_din_aux = bool(use_din_aux)
        self.din_hidden_mult = max(1, int(din_hidden_mult))
        self.use_new_din = bool(use_new_din)
        self.new_din_fusion = str(new_din_fusion or 'output').lower()
        if self.new_din_fusion not in {'output', 'q', 'both'}:
            raise ValueError(
                f"Unknown new_din_fusion={new_din_fusion!r}; "
                "expected output, q, or both")
        self.new_din_hidden_mult = max(1, int(new_din_hidden_mult))
        self.new_din_domain_gate = bool(new_din_domain_gate)
        self.new_din_detach_target = bool(new_din_detach_target)
        self.use_din_item_id_target = bool(use_din_item_id_target)
        self.din_item_id_hash_buckets = max(1, int(din_item_id_hash_buckets))
        self.din_item_id_target_mode = str(din_item_id_target_mode or 'residual').lower()
        if self.din_item_id_target_mode not in {'only', 'residual'}:
            raise ValueError(
                f"Unknown din_item_id_target_mode={din_item_id_target_mode!r}; "
                "expected only or residual")
        self.din_item_id_target_gate_init = float(din_item_id_target_gate_init)
        self.use_global_context_residual = bool(use_global_context_residual)
        self.use_global_context_token = bool(use_global_context_token)
        if self.use_global_context_residual and self.use_global_context_token:
            raise ValueError(
                "--use_global_context_residual and --use_global_context_token "
                "are mutually exclusive")
        self.global_context_gate_init = float(global_context_gate_init)
        self.use_ue_item_cross = bool(use_ue_item_cross)
        self.ue_item_cross_mode = str(ue_item_cross_mode or 'residual').lower()
        if self.ue_item_cross_mode not in {'residual', 'token'}:
            raise ValueError(
                f"Unknown ue_item_cross_mode={ue_item_cross_mode!r}; "
                "expected residual or token")
        self.ue_item_cross_formula = str(ue_item_cross_formula or 'rich').lower()
        if self.ue_item_cross_formula not in {'rich', 'hadamard'}:
            raise ValueError(
                f"Unknown ue_item_cross_formula={ue_item_cross_formula!r}; "
                "expected rich or hadamard")
        self.ue_item_cross_user_dense_fids = _parse_int_sequence(
            ue_item_cross_user_dense_fids)
        self.ue_item_cross_gate_init = float(ue_item_cross_gate_init)
        self.valid_ue_item_cross_fids: List[int] = []
        self.use_ns_output_fusion = bool(use_ns_output_fusion)
        self.ns_output_fusion_gate_init = float(ns_output_fusion_gate_init)
        self.use_item_target_in_qgen = bool(use_item_target_in_qgen)
        self.use_ns_self_attn = bool(use_ns_self_attn)
        self.num_cross_layers = max(0, int(num_cross_layers))
        self.cross_low_rank = max(0, int(cross_low_rank))
        self.cross_dropout = max(0.0, float(cross_dropout))
        self.use_se_net = bool(use_se_net)
        self.se_reduction = max(1, int(se_reduction))
        self.se_gate_init = float(se_gate_init)
        if self.use_new_din and self.use_din_aux:
            raise ValueError("--use_new_din and --use_din_aux are mutually exclusive")
        if self.use_new_din and str(seq_encoder_type).lower() == 'longer':
            raise ValueError("--use_new_din does not support --seq_encoder_type=longer")
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.ffn_type = ffn_type
        self.ns_tokenizer_type = ns_tokenizer_type
        self.use_user_dense_mask = use_user_dense_mask
        self.multi_value_pool = str(multi_value_pool or 'mean')
        self.use_freq_bucket_embedding = bool(use_freq_bucket_embedding)
        self.freq_bucket_boundaries = freq_bucket_boundaries
        self.freq_bucket_dim = int(freq_bucket_dim)
        self.user_int_feature_ids = list(user_int_feature_ids or [])
        self.item_int_feature_ids = list(item_int_feature_ids or [])
        self.seq_feature_ids = {
            str(k): list(v) for k, v in (seq_feature_ids or {}).items()
        }
        self.seq_field_prefixes = {
            str(k): str(v) for k, v in (seq_field_prefixes or {}).items()
        }
        self.seq_numeric_dims = {
            str(k): int(v) for k, v in (seq_numeric_dims or {}).items()
        }
        self.user_fid_to_idx = {
            int(fid): idx for idx, fid in enumerate(self.user_int_feature_ids)
        }
        self.user_dense_feature_specs = list(user_dense_feature_specs or [])
        self.dense_encoder_type = dense_encoder_type
        self.aligned_user_fids = _parse_int_sequence(aligned_user_fids)
        self.aligned_hidden = max(1, int(aligned_hidden))
        self.aligned_fusion_type = str(aligned_fusion_type or 'field').lower()
        if self.aligned_fusion_type == 'elementwise':
            self.aligned_fusion_type = 'element'
        if self.aligned_fusion_type in {'weighted', 'simple'}:
            self.aligned_fusion_type = 'simple_weighted'
        if self.aligned_fusion_type in {'gated', 'simple_gated'}:
            self.aligned_fusion_type = 'simple_gate'
        if self.aligned_fusion_type not in {
            'field', 'element', 'value_residual', 'simple_weighted', 'simple_gate'
        }:
            raise ValueError(
                f"Unknown aligned_fusion_type={aligned_fusion_type!r}; "
                "expected field, element, value_residual, "
                "simple_weighted, or simple_gate")
        self.aligned_log_value_fids = set(_parse_int_sequence(aligned_log_value_fids))
        self.aligned_value_log_scale = max(1e-6, float(aligned_value_log_scale))
        self.aligned_value_clip = max(0.0, float(aligned_value_clip))
        self.aligned_pooling = str(aligned_pooling or 'attention').lower()
        if self.aligned_pooling not in {'attention', 'mean', 'freq_weighted'}:
            raise ValueError(f"Unknown aligned_pooling={aligned_pooling!r}")
        self.aligned_simple_scale = float(aligned_simple_scale)
        self.aligned_dense_token_mode = str(aligned_dense_token_mode or 'all').lower()
        if self.aligned_dense_token_mode not in {'all', 'exclude_aligned'}:
            raise ValueError(
                f"Unknown aligned_dense_token_mode={aligned_dense_token_mode!r}; "
                "expected all or exclude_aligned")
        if (
            self.aligned_dense_token_mode == 'exclude_aligned'
            and self.aligned_fusion_type == 'field'
            and self.aligned_user_fids
        ):
            raise ValueError(
                "aligned_dense_token_mode=exclude_aligned is incompatible with "
                "aligned_fusion_type=field because field fusion needs the "
                "per-fid dense encoder output for aligned fids.")
        self.user_dense_fid_to_entry = {
            int(fid): (int(offset), int(length))
            for fid, offset, length in self.user_dense_feature_specs
        }
        self.use_cont_time_feats = bool(use_cont_time_feats)
        self.time_feat_dim = max(1, int(time_feat_dim))
        if self.dense_encoder_type not in {'linear', 'per_fid'}:
            raise ValueError(f"Unknown dense_encoder_type: {dense_encoder_type}")
        if self.use_ue_item_cross and self.dense_encoder_type != 'per_fid':
            raise ValueError("--use_ue_item_cross requires --dense_encoder_type=per_fid")
        if self.use_ue_item_cross and not self.ue_item_cross_user_dense_fids:
            raise ValueError("--use_ue_item_cross requires non-empty UE dense fid list")

        self.use_pair_tokens = bool(use_pair_tokens)
        self.pair_pooling = str(pair_pooling or 'freq_weighted')
        self.pair_value_log_scale = max(1e-6, float(pair_value_log_scale))
        self.pair_value_clip = max(0.0, float(pair_value_clip))
        self.pair_value_weight_mode = str(pair_value_weight_mode or 'log_norm').lower()
        if self.pair_value_weight_mode not in {'log_norm', 'rank_decay', 'rank_log_mix'}:
            raise ValueError(
                f"Unknown pair_value_weight_mode={pair_value_weight_mode!r}; "
                "expected 'log_norm', 'rank_decay', or 'rank_log_mix'.")
        self.pair_gate_init = float(pair_gate_init)
        self.pair_merge_groups = bool(pair_merge_groups)
        self.pair_keep_user_int_path = bool(pair_keep_user_int_path)
        self.pair_fuse_with_user_dense = bool(pair_fuse_with_user_dense)
        self.pair_dense_fusion_beta = min(
            1.0, max(0.0, float(pair_dense_fusion_beta)))
        if self.pair_keep_user_int_path and not self.use_pair_tokens:
            raise ValueError("pair_keep_user_int_path requires --use_pair_tokens")
        if self.pair_fuse_with_user_dense and not self.use_pair_tokens:
            raise ValueError("pair_fuse_with_user_dense requires --use_pair_tokens")
        self.pair_user_fids: List[int] = []
        self.pair_token_groups: List[List[int]] = []
        pair_feature_specs: List[Tuple[int, int, int]] = []
        pair_feature_ids: List[int] = []
        pair_dense_specs: Dict[int, Tuple[int, int]] = {}
        excluded_pair_indices: set[int] = set()

        if self.use_pair_tokens:
            if self.dense_encoder_type != 'per_fid':
                raise ValueError("--use_pair_tokens requires dense_encoder_type='per_fid'")
            if self.aligned_user_fids:
                raise ValueError("--use_pair_tokens cannot be combined with aligned_user_fids")
            requested_pair_fids = _parse_int_sequence(pair_user_fids)
            if not requested_pair_fids:
                requested_pair_fids = [62, 63, 64, 65, 66, 89, 90, 91]
            requested_groups = _parse_fid_groups(pair_token_groups)
            if not requested_groups:
                requested_groups = [[62, 63, 64, 65, 66], [89, 90, 91]]

            seen_pair_fids: set[int] = set()
            for fid in requested_pair_fids:
                fid = int(fid)
                if fid in seen_pair_fids:
                    continue
                seen_pair_fids.add(fid)
                if fid not in self.user_fid_to_idx:
                    logging.warning("Skipping pair fid=%s: missing user_int schema", fid)
                    continue
                if fid not in self.user_dense_fid_to_entry:
                    logging.warning("Skipping pair fid=%s: missing user_dense schema", fid)
                    continue
                fid_idx = self.user_fid_to_idx[fid]
                vs, int_offset, int_len = user_int_feature_specs[fid_idx]
                dense_offset, dense_len = self.user_dense_fid_to_entry[fid]
                if int(int_len) != int(dense_len):
                    logging.warning(
                        "Skipping pair fid=%s: int length=%s != dense length=%s",
                        fid,
                        int_len,
                        dense_len,
                    )
                    continue
                pair_feature_specs.append((vs, int_offset, int_len))
                pair_feature_ids.append(fid)
                pair_dense_specs[fid] = (dense_offset, dense_len)

            valid_pair_fids = set(pair_feature_ids)
            self.pair_token_groups = [
                [int(fid) for fid in group if int(fid) in valid_pair_fids]
                for group in requested_groups
            ]
            self.pair_token_groups = [group for group in self.pair_token_groups if group]
            if not self.pair_token_groups:
                raise ValueError(
                    "--use_pair_tokens enabled, but no valid pair token groups remain")
            grouped_pair_fids = {
                fid for group in self.pair_token_groups for fid in group
            }
            unused_pair_fids = sorted(valid_pair_fids - grouped_pair_fids)
            if unused_pair_fids:
                logging.warning(
                    "Pair fids are valid but not present in pair_token_groups "
                    "and will stay in ordinary sparse/dense paths: %s",
                    unused_pair_fids,
                )
            pair_feature_specs = [
                spec for fid, spec in zip(pair_feature_ids, pair_feature_specs)
                if fid in grouped_pair_fids
            ]
            pair_feature_ids = [
                fid for fid in pair_feature_ids if fid in grouped_pair_fids
            ]
            pair_dense_specs = {
                fid: spec for fid, spec in pair_dense_specs.items()
                if fid in grouped_pair_fids
            }
            self.pair_user_fids = sorted(grouped_pair_fids)
            if self.pair_keep_user_int_path:
                excluded_pair_indices = set()
                logging.info(
                    "Pair token routing keeps pair fids in the ordinary user "
                    "sparse tokenizer and will share their embeddings: %s",
                    self.pair_user_fids,
                )
            else:
                excluded_pair_indices = {
                    self.user_fid_to_idx[fid] for fid in self.pair_user_fids
                }
            logging.info(
                "Pair token routing enabled: pair_fids=%s, groups=%s",
                self.pair_user_fids,
                self.pair_token_groups,
            )

        if excluded_pair_indices:
            old_to_new: Dict[int, int] = {}
            ordinary_user_int_feature_specs: List[Tuple[int, int, int]] = []
            ordinary_user_int_feature_ids: List[int] = []
            for old_idx, spec in enumerate(user_int_feature_specs):
                if old_idx in excluded_pair_indices:
                    continue
                old_to_new[old_idx] = len(ordinary_user_int_feature_specs)
                ordinary_user_int_feature_specs.append(spec)
                fid = (
                    self.user_int_feature_ids[old_idx]
                    if old_idx < len(self.user_int_feature_ids) else old_idx
                )
                ordinary_user_int_feature_ids.append(fid)
            ordinary_user_ns_groups = [
                [old_to_new[idx] for idx in group if idx in old_to_new]
                for group in user_ns_groups
            ]
            ordinary_user_ns_groups = [
                group for group in ordinary_user_ns_groups if group
            ]
            logging.info(
                "Pair token routing removed %d user_int fid(s) from ordinary "
                "user sparse tokenizer; remaining_fids=%d, remaining_groups=%d",
                len(excluded_pair_indices),
                len(ordinary_user_int_feature_specs),
                len(ordinary_user_ns_groups),
            )
        else:
            ordinary_user_int_feature_specs = user_int_feature_specs
            ordinary_user_int_feature_ids = self.user_int_feature_ids
            ordinary_user_ns_groups = user_ns_groups

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=ordinary_user_int_feature_specs,
                groups=ordinary_user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                feature_ids=ordinary_user_int_feature_ids,
                key_prefix="user_int_feats",
                kind="user_int",
                multi_value_pool=self.multi_value_pool,
                use_freq_bucket_embedding=self.use_freq_bucket_embedding,
                freq_bucket_dim=self.freq_bucket_dim,
                freq_bucket_boundaries=self.freq_bucket_boundaries,
            )
            num_user_ns = len(ordinary_user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                feature_ids=self.item_int_feature_ids,
                key_prefix="item_int_feats",
                kind="item_int",
                multi_value_pool=self.multi_value_pool,
                use_freq_bucket_embedding=self.use_freq_bucket_embedding,
                freq_bucket_dim=self.freq_bucket_dim,
                freq_bucket_boundaries=self.freq_bucket_boundaries,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(ordinary_user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=ordinary_user_int_feature_specs,
                groups=ordinary_user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                feature_ids=ordinary_user_int_feature_ids,
                key_prefix="user_int_feats",
                kind="user_int",
                multi_value_pool=self.multi_value_pool,
                use_freq_bucket_embedding=self.use_freq_bucket_embedding,
                freq_bucket_dim=self.freq_bucket_dim,
                freq_bucket_boundaries=self.freq_bucket_boundaries,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                feature_ids=self.item_int_feature_ids,
                key_prefix="item_int_feats",
                kind="item_int",
                multi_value_pool=self.multi_value_pool,
                use_freq_bucket_embedding=self.use_freq_bucket_embedding,
                freq_bucket_dim=self.freq_bucket_dim,
                freq_bucket_boundaries=self.freq_bucket_boundaries,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        self.user_pair_tokenizer: Optional[UserPairTokenizer] = None
        num_pair_ns = 0
        if self.use_pair_tokens:
            self.user_pair_tokenizer = UserPairTokenizer(
                pair_feature_specs=pair_feature_specs,
                dense_specs_by_fid=pair_dense_specs,
                group_fids=self.pair_token_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                feature_ids=pair_feature_ids,
                key_prefix="user_int_feats",
                kind="user_pair",
                multi_value_pool=self.pair_pooling,
                use_freq_bucket_embedding=self.use_freq_bucket_embedding,
                freq_bucket_dim=self.freq_bucket_dim,
                freq_bucket_boundaries=self.freq_bucket_boundaries,
                value_log_scale=self.pair_value_log_scale,
                value_clip=self.pair_value_clip,
                value_weight_mode=self.pair_value_weight_mode,
                gate_init=self.pair_gate_init,
                merge_groups=self.pair_merge_groups,
                use_shared_embeddings=self.pair_keep_user_int_path,
            )
            pair_output_tokens = self.user_pair_tokenizer.num_tokens
            if self.pair_fuse_with_user_dense:
                if pair_output_tokens != 1:
                    raise ValueError(
                        "pair_fuse_with_user_dense requires the pair tokenizer "
                        "to produce exactly one token; use --pair_merge_groups "
                        "for multi-group pair configs.")
                num_pair_ns = 0
            else:
                num_pair_ns = pair_output_tokens
            logging.info(
                "UserPairTokenizer: pair_fids=%s, num_pair_tokens=%d, "
                "merge_groups=%s, value_weight_mode=%s, keep_user_int_path=%s, "
                "fuse_with_user_dense=%s, dense_fusion_beta=%.4f",
                pair_feature_ids,
                pair_output_tokens,
                self.pair_merge_groups,
                self.pair_value_weight_mode,
                self.pair_keep_user_int_path,
                self.pair_fuse_with_user_dense,
                self.pair_dense_fusion_beta,
            )

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.pair_fuse_with_user_dense and not self.has_user_dense:
            raise ValueError(
                "pair_fuse_with_user_dense requires a user dense token to fuse with")
        self.user_dense_encoder: Optional[PerFidDenseEncoder] = None
        self.aligned_fusions = nn.ModuleDict()
        if self.has_user_dense:
            if dense_encoder_type == 'per_fid':
                dense_specs = self.user_dense_feature_specs
                if not dense_specs:
                    dense_specs = [(i, i, 1) for i in range(user_dense_dim)]
                encoder_dense_specs = dense_specs
                if (
                    self.aligned_dense_token_mode == 'exclude_aligned'
                    and self.aligned_user_fids
                ):
                    excluded = set(self.aligned_user_fids)
                    encoder_dense_specs = [
                        spec for spec in dense_specs if int(spec[0]) not in excluded
                    ]
                    removed = len(dense_specs) - len(encoder_dense_specs)
                    logging.info(
                        "Aligned dense token routing excluded %d dense fid(s) "
                        "from user dense token: %s",
                        removed,
                        sorted(int(fid) for fid in excluded),
                    )
                if self.use_pair_tokens and self.pair_user_fids:
                    pair_excluded = set(self.pair_user_fids)
                    before = len(encoder_dense_specs)
                    encoder_dense_specs = [
                        spec for spec in encoder_dense_specs
                        if int(spec[0]) not in pair_excluded
                    ]
                    removed = before - len(encoder_dense_specs)
                    logging.info(
                        "Pair token routing excluded %d dense fid(s) from "
                        "ordinary user dense token: %s",
                        removed,
                        sorted(int(fid) for fid in pair_excluded),
                    )
                self.user_dense_encoder = PerFidDenseEncoder(
                    dense_specs=encoder_dense_specs,
                    emb_dim=emb_dim,
                    d_model=d_model,
                    use_mask=use_user_dense_mask,
                )
                self.user_dense_proj = None

                if self.aligned_user_fids:
                    dense_by_fid = {
                        int(fid): (int(offset), int(length))
                        for fid, offset, length in dense_specs
                    }
                    for fid in self.aligned_user_fids:
                        if fid not in self.user_fid_to_idx or fid not in dense_by_fid:
                            logging.warning(
                                f"Skipping aligned fusion for fid={fid}: missing "
                                "from user int or user dense schema.")
                            continue
                        fid_idx = self.user_fid_to_idx[fid]
                        _vs, _int_offset, int_len = user_int_feature_specs[fid_idx]
                        _dense_offset, dense_len = dense_by_fid[fid]
                        if (
                            self.aligned_fusion_type in {
                                'element', 'value_residual',
                                'simple_weighted', 'simple_gate',
                            }
                            and int_len != dense_len
                        ):
                            logging.warning(
                                f"Skipping {self.aligned_fusion_type} aligned fusion for fid={fid}: "
                                f"user_int length={int_len} != user_dense length={dense_len}.")
                            continue
                        if self.aligned_fusion_type == 'element':
                            self.aligned_fusions[str(fid)] = ElementWiseAlignedDenseIntFusion(
                                emb_dim=emb_dim,
                                hidden_dim=self.aligned_hidden,
                                log_value=fid in self.aligned_log_value_fids,
                                value_log_scale=self.aligned_value_log_scale,
                                value_clip=self.aligned_value_clip,
                                pooling=self.aligned_pooling,
                            )
                        elif self.aligned_fusion_type == 'value_residual':
                            self.aligned_fusions[str(fid)] = ValueResidualAlignedDenseIntFusion(
                                emb_dim=emb_dim,
                                hidden_dim=self.aligned_hidden,
                                log_value=fid in self.aligned_log_value_fids,
                                value_log_scale=self.aligned_value_log_scale,
                                value_clip=self.aligned_value_clip,
                                pooling=self.aligned_pooling,
                            )
                        elif self.aligned_fusion_type in {'simple_weighted', 'simple_gate'}:
                            self.aligned_fusions[str(fid)] = SimpleAlignedDenseIntFusion(
                                emb_dim=emb_dim,
                                log_value=fid in self.aligned_log_value_fids,
                                value_log_scale=self.aligned_value_log_scale,
                                value_clip=self.aligned_value_clip,
                                pooling=self.aligned_pooling,
                                residual_scale=self.aligned_simple_scale,
                                use_gate=self.aligned_fusion_type == 'simple_gate',
                            )
                        else:
                            self.aligned_fusions[str(fid)] = AlignedDenseIntFusion(
                                emb_dim=emb_dim,
                                hidden_dim=self.aligned_hidden,
                            )
            else:
                user_dense_proj_dim = user_dense_dim * (2 if use_user_dense_mask else 1)
                self.user_dense_proj = nn.Sequential(
                    nn.Linear(user_dense_proj_dim, d_model),
                    nn.LayerNorm(d_model),
                )
                if self.aligned_user_fids:
                    logging.warning(
                        "aligned_user_fids is set but dense_encoder_type is not "
                        "'per_fid'; dense-int fusion is disabled.")

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        self.ue_item_cross_ue_proj: Optional[nn.Module] = None
        self.ue_item_cross_mlp: Optional[nn.Module] = None
        if self.use_ue_item_cross:
            if self.user_dense_encoder is None:
                raise ValueError(
                    "--use_ue_item_cross requires an active per-fid user dense encoder")
            available_dense_fids = {
                int(fid) for fid, _offset, _length in self.user_dense_encoder.dense_specs
            }
            missing_ue_fids = [
                fid for fid in self.ue_item_cross_user_dense_fids
                if int(fid) not in available_dense_fids
            ]
            for fid in missing_ue_fids:
                logging.warning(
                    "Skipping UE-item cross fid=%s: missing from active user_dense encoder",
                    fid,
                )
            seen_ue_fids: set[int] = set()
            self.valid_ue_item_cross_fids = []
            for fid in self.ue_item_cross_user_dense_fids:
                fid = int(fid)
                if fid in available_dense_fids and fid not in seen_ue_fids:
                    seen_ue_fids.add(fid)
                    self.valid_ue_item_cross_fids.append(fid)
            if not self.valid_ue_item_cross_fids:
                raise ValueError(
                    "--use_ue_item_cross enabled, but none of the requested "
                    "UE dense fids are present in the active user_dense encoder")
            self.ue_item_cross_ue_proj = nn.Sequential(
                nn.Linear(emb_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            if self.ue_item_cross_formula == 'hadamard':
                self.ue_item_cross_mlp = nn.Linear(d_model, d_model)
            else:
                self.ue_item_cross_mlp = nn.Sequential(
                    nn.Linear(4 * d_model, d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                )
            if self.ue_item_cross_mode == 'residual':
                self.ue_item_cross_gate_logit = nn.Parameter(
                    torch.tensor(self.ue_item_cross_gate_init, dtype=torch.float32))
            else:
                self.register_parameter('ue_item_cross_gate_logit', None)
            logging.info(
                "UE-item cross enabled: mode=%s, formula=%s, user_dense_fids=%s",
                self.ue_item_cross_mode,
                self.ue_item_cross_formula,
                self.valid_ue_item_cross_fids,
            )
        else:
            self.register_parameter('ue_item_cross_gate_logit', None)

        self.global_context_mlp: Optional[nn.Module] = None
        if self.use_global_context_residual or self.use_global_context_token:
            self.global_context_mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            if self.use_global_context_residual:
                self.global_context_gate_logit = nn.Parameter(
                    torch.tensor(self.global_context_gate_init, dtype=torch.float32))
            else:
                self.register_parameter('global_context_gate_logit', None)
            logging.info(
                "Global context enabled: mode=%s",
                "token" if self.use_global_context_token else "residual",
            )
        else:
            self.register_parameter('global_context_gate_logit', None)

        # Total NS token count
        self.num_pair_ns = num_pair_ns
        extra_rankup_ns = (
            (1 if self.use_global_context_token else 0)
            + (1 if self.use_ue_item_cross and self.ue_item_cross_mode == 'token' else 0)
        )
        self.num_ns = (num_user_ns + num_pair_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0)
                       + extra_rankup_ns)

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        self.ns_cross_net: Optional[nn.Module] = None
        self.ns_cross_ln: Optional[nn.Module] = None
        if self.num_cross_layers > 0:
            self.ns_cross_net = CrossNet(
                in_features=self.num_ns * d_model,
                num_layers=self.num_cross_layers,
                low_rank=self.cross_low_rank,
                dropout=self.cross_dropout,
            )
            self.ns_cross_ln = nn.LayerNorm(d_model)
            logging.info(
                "NS CrossNet enabled: layers=%d, low_rank=%d, dropout=%.4f",
                self.num_cross_layers,
                self.cross_low_rank,
                self.cross_dropout,
            )

        self.ns_se_gate: Optional[nn.Module] = None
        if self.use_se_net:
            self.ns_se_gate = SENetGating(
                num_tokens=self.num_ns,
                d_model=d_model,
                reduction=self.se_reduction,
                gate_init=self.se_gate_init,
            )
            logging.info(
                "NS SE gating enabled: reduction=%d, gate_init=%.4f",
                self.se_reduction,
                self.se_gate_init,
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips Embedding creation).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes):
            """Create embedding list, returning None for features skipped via
            emb_skip_threshold or with no vocab info (vs<=0)."""
            embs_raw = []
            for vs in vocab_sizes:
                skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if skip:
                    embs_raw.append(None)
                else:
                    embs_raw.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id = _make_seq_embs(vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        if self.use_cont_time_feats:
            self._seq_time_feat_proj = nn.ModuleDict({
                domain: nn.Sequential(
                    nn.Linear(self.time_feat_dim, d_model),
                    nn.LayerNorm(d_model),
                )
                for domain in self.seq_domains
            })
        else:
            self._seq_time_feat_proj = nn.ModuleDict()

        self._seq_numeric_proj = nn.ModuleDict()
        for domain in self.seq_domains:
            n_numeric = int(self.seq_numeric_dims.get(domain, 0))
            if n_numeric > 0:
                self._seq_numeric_proj[domain] = nn.Sequential(
                    nn.Linear(n_numeric * 2, d_model),
                    nn.LayerNorm(d_model),
                )

        if self.use_freq_bucket_embedding:
            self.seq_freq_bucket_embedding = nn.Embedding(
                num_frequency_buckets(self.freq_bucket_boundaries),
                self.freq_bucket_dim,
                padding_idx=0,
            )
            self.seq_freq_bucket_proj = (
                nn.Identity()
                if self.freq_bucket_dim == emb_dim
                else nn.Linear(self.freq_bucket_dim, emb_dim, bias=False)
            )
        else:
            self.seq_freq_bucket_embedding = None
            self.seq_freq_bucket_proj = None

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
            use_item_target=self.use_item_target_in_qgen,
        )
        if self.use_item_target_in_qgen:
            logging.info("Item-conditioned Q generator enabled")

        # MultiSeqHyFormerBlock stack
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                recent_side=seq_recent_side,
                longer_topk_mode=self.longer_topk_mode,
                rank_mixer_mode=rank_mixer_mode,
                ffn_type=ffn_type,
                use_ns_self_attn=self.use_ns_self_attn,
            )
            for _ in range(num_hyformer_blocks)
        ])
        if self.use_ns_self_attn:
            logging.info("NS self-attention enabled inside HyFormer blocks")

        if self.use_din_aux:
            self.din_interests = nn.ModuleList([
                DINSequenceInterest(
                    d_model=d_model,
                    hidden_mult=self.din_hidden_mult,
                    dropout=dropout_rate,
                )
                for _ in range(self.num_sequences)
            ])
            self.din_projs = nn.ModuleList([
                nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
                for _ in range(self.num_sequences)
            ])
            self.din_gates = nn.ModuleList([
                nn.Linear(4 * d_model, d_model)
                for _ in range(self.num_sequences)
            ])
        else:
            self.din_interests = nn.ModuleList()
            self.din_projs = nn.ModuleList()
            self.din_gates = nn.ModuleList()

        if self.use_new_din:
            self.new_din_branch = NewDINBranch(
                d_model=d_model,
                num_sequences=self.num_sequences,
                hidden_mult=self.new_din_hidden_mult,
                dropout=dropout_rate,
                use_domain_gate=self.new_din_domain_gate,
            )
            if self.new_din_fusion in {'q', 'both'}:
                self.new_din_q_projs = nn.ModuleList([
                    nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
                    for _ in range(self.num_sequences)
                ])
                self.new_din_q_gates = nn.ModuleList([
                    nn.Linear(4 * d_model, d_model)
                    for _ in range(self.num_sequences)
                ])
            else:
                self.new_din_q_projs = nn.ModuleList()
                self.new_din_q_gates = nn.ModuleList()
            if self.new_din_fusion in {'output', 'both'}:
                self.new_din_output_proj = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                )
            else:
                self.new_din_output_proj = None
        else:
            self.new_din_branch = None
            self.new_din_q_projs = nn.ModuleList()
            self.new_din_q_gates = nn.ModuleList()
            self.new_din_output_proj = None

        if self.use_din_item_id_target:
            self.din_item_id_embedding = nn.Embedding(
                self.din_item_id_hash_buckets + 1,
                d_model,
                padding_idx=0,
            )
            self.din_item_id_norm = nn.LayerNorm(d_model)
            if self.din_item_id_target_mode == 'residual':
                self.din_item_id_target_gate_logit = nn.Parameter(
                    torch.tensor(self.din_item_id_target_gate_init, dtype=torch.float32))
            else:
                self.register_parameter('din_item_id_target_gate_logit', None)
        else:
            self.din_item_id_embedding = None
            self.din_item_id_norm = None
            self.register_parameter('din_item_id_target_gate_logit', None)

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(num_queries * self.num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.ns_output_fusion_mlp: Optional[nn.Module]
        if self.use_ns_output_fusion:
            self.ns_output_fusion_mlp = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.ns_output_fusion_gate_logit = nn.Parameter(
                torch.tensor(self.ns_output_fusion_gate_init, dtype=torch.float32))
            logging.info(
                "NS output fusion enabled: gate_init=%.4f",
                self.ns_output_fusion_gate_init,
            )
        else:
            self.ns_output_fusion_mlp = None
            self.register_parameter('ns_output_fusion_gate_logit', None)

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        classifier_in_dim = (
            2 * d_model
            if self.use_new_din and self.new_din_fusion in {'output', 'both'}
            else d_model
        )
        self.clsfier = nn.Sequential(
            nn.Linear(classifier_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        self._erank_capture_enabled = False
        self._erank_sample_size = 128
        self._erank_stats: Dict[str, Dict[str, float]] = {}

        # Initialize parameters
        self._init_params()
        self._build_sparse_embedding_registry()

        # Log emb_skip_threshold filtering stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")
            if self.user_pair_tokenizer is not None:
                if getattr(self.user_pair_tokenizer, 'use_shared_embeddings', False):
                    logging.info(
                        "user_pair reuses ordinary user sparse embeddings; "
                        "no separate pair embedding tables are initialized")
                else:
                    f = sum(1 for idx in self.user_pair_tokenizer._emb_index if idx == -1)
                    t = len(self.user_pair_tokenizer._emb_index)
                    if f > 0:
                        logging.info(
                            f"emb_skip_threshold={emb_skip_threshold}: user_pair skipped {f}/{t} features")

    def set_erank_capture(self, enabled: bool = True, sample_size: int = 128) -> None:
        """Enable one-shot effective-rank capture for the next forward pass."""
        self._erank_capture_enabled = bool(enabled)
        self._erank_sample_size = max(1, int(sample_size))
        if enabled:
            self._erank_stats = {}

    def pop_erank_stats(self) -> Dict[str, Dict[str, float]]:
        """Return and clear effective-rank stats collected by the last forward."""
        stats = dict(self._erank_stats)
        self._erank_stats = {}
        self._erank_capture_enabled = False
        return stats

    def _capture_erank(self, name: str, tokens: torch.Tensor) -> None:
        if not self._erank_capture_enabled:
            return
        if tokens.ndim != 3 or tokens.shape[0] <= 0:
            return
        with torch.no_grad():
            sample = tokens[:self._erank_sample_size].detach().float()
            sample = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                svals = torch.linalg.svdvals(sample)
            except RuntimeError as exc:
                logging.warning("Skipping ERank capture for %s: %s", name, exc)
                return
            denom = svals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            probs = svals / denom
            entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            erank = torch.exp(entropy)
            rank_cap = max(1, min(int(tokens.shape[1]), int(tokens.shape[2])))
            self._erank_stats[name] = {
                "erank": float(erank.mean().item()),
                "erank_ratio": float((erank / rank_cap).mean().item()),
                "tokens": float(tokens.shape[1]),
                "dim": float(tokens.shape[2]),
            }

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        sparse_tokenizers = [self.user_ns_tokenizer, self.item_ns_tokenizer]
        if self.user_pair_tokenizer is not None:
            sparse_tokenizers.append(self.user_pair_tokenizer)
        for tokenizer in sparse_tokenizers:
            zero_init_abs_time = 0
            for fid_idx, real_idx in enumerate(getattr(tokenizer, '_emb_index', [])):
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0
                field_key = _tokenizer_field_key(
                    tokenizer.key_prefix,
                    tokenizer.feature_ids,
                    fid_idx,
                )
                if is_abs_time_user_int_field(field_key):
                    emb.weight.data.zero_()
                    zero_init_abs_time += 1
            if zero_init_abs_time:
                logging.info(
                    "Zero-initialized %d abs-time sparse embeddings for %s",
                    zero_init_abs_time,
                    tokenizer.kind,
                )
            if getattr(tokenizer, 'freq_bucket_embedding', None) is not None:
                nn.init.xavier_normal_(tokenizer.freq_bucket_embedding.weight.data)
                tokenizer.freq_bucket_embedding.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_embedding.weight.data)
            self.time_embedding.weight.data[0, :] = 0

        if self.seq_freq_bucket_embedding is not None:
            nn.init.xavier_normal_(self.seq_freq_bucket_embedding.weight.data)
            self.seq_freq_bucket_embedding.weight.data[0, :] = 0

        if self.din_item_id_embedding is not None:
            nn.init.xavier_normal_(self.din_item_id_embedding.weight.data)
            self.din_item_id_embedding.weight.data[0, :] = 0

    def _build_sparse_embedding_registry(self) -> None:
        """Register sparse embedding tables by stable feature key.

        ``data_ptr`` is recorded for diagnostics and optimizer-state lookup,
        but it is not treated as identity. The stable identity is ``field_key``.
        """
        registry: Dict[str, Dict[str, Any]] = {}

        for tokenizer_name, tokenizer in [
            ("user_ns_tokenizer", self.user_ns_tokenizer),
            ("item_ns_tokenizer", self.item_ns_tokenizer),
        ]:
            for field_key, entry in tokenizer.iter_sparse_embedding_entries(tokenizer_name):
                if field_key in registry:
                    raise ValueError(f"Duplicate sparse embedding field_key: {field_key}")
                registry[field_key] = entry

        if self.user_pair_tokenizer is not None:
            for field_key, entry in self.user_pair_tokenizer.iter_sparse_embedding_entries(
                "user_pair_tokenizer"
            ):
                if field_key in registry:
                    raise ValueError(f"Duplicate sparse embedding field_key: {field_key}")
                registry[field_key] = entry

        for domain in self.seq_domains:
            vocab_sizes = self._seq_vocab_sizes[domain]
            emb_index = self._seq_emb_index[domain]
            fids = self.seq_feature_ids.get(domain)
            if not fids:
                fids = list(range(len(vocab_sizes)))
            prefix = self.seq_field_prefixes.get(domain, domain)
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    continue
                fid = int(fids[i]) if i < len(fids) else i
                field_key = f"{prefix}_{fid}"
                if field_key in registry:
                    raise ValueError(f"Duplicate sparse embedding field_key: {field_key}")
                emb = self._seq_embs[domain][real_idx]
                registry[field_key] = {
                    "field_key": field_key,
                    "kind": "seq",
                    "fid": fid,
                    "domain": domain,
                    "vocab_size": int(vs),
                    "num_embeddings": int(emb.num_embeddings),
                    "module_path": f"_seq_embs.{domain}.{real_idx}",
                    "data_ptr": int(emb.weight.data_ptr()),
                    "embedding": emb,
                }

        self._sparse_embedding_registry = registry

    def get_sparse_embedding_registry(self) -> Dict[str, Dict[str, Any]]:
        """Return sparse embedding metadata without module objects."""
        out: Dict[str, Dict[str, Any]] = {}
        for field_key, entry in self._sparse_embedding_registry.items():
            item = {
                k: v for k, v in entry.items()
                if k != "embedding"
            }
            emb = entry["embedding"]
            item["data_ptr"] = int(emb.weight.data_ptr())
            out[field_key] = item
        return out

    def get_sparse_embedding_parameter(self, field_key: str) -> nn.Parameter:
        return self._sparse_embedding_registry[field_key]["embedding"].weight

    def validate_sparse_frequency_state(
        self,
        sparse_state: Dict[str, Any],
        schema_hash: str,
        seq_max_lens: Dict[str, int],
    ) -> Dict[str, Any]:
        from sparse_frequency import validate_frequency_state_against_registry

        return validate_frequency_state_against_registry(
            sparse_state,
            self.get_sparse_embedding_registry(),
            schema_hash=schema_hash,
            seq_max_lens=seq_max_lens,
            strict=True,
        )

    @torch.no_grad()
    def reinit_rows_by_frequency(
        self,
        sparse_state: Dict[str, Any],
        row_reset_max_count: int,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Reset only embedding rows whose train frequency is low."""
        counts_by_field = sparse_state.get("counts") or {}
        reset_masks: Dict[str, torch.Tensor] = {}
        field_reset_counts: Dict[str, int] = {}
        total_reset = 0
        total_rows = 0

        for field_key, entry in self._sparse_embedding_registry.items():
            if field_key not in counts_by_field:
                raise ValueError(f"Missing sparse frequency counts for {field_key}")
            if sparse_policy_field_is_protected(sparse_state, field_key):
                continue
            emb = entry["embedding"]
            counts_np = counts_by_field[field_key]
            if int(counts_np.shape[0]) != int(emb.num_embeddings):
                raise ValueError(
                    f"Counts/embedding shape mismatch for {field_key}: "
                    f"counts={counts_np.shape[0]}, emb={emb.num_embeddings}")
            counts = torch.as_tensor(
                counts_np.astype("int64", copy=False),
                device=emb.weight.device,
                dtype=torch.long,
            )
            mask = (counts > 0) & (counts <= int(row_reset_max_count))
            if mask.numel() > 0:
                mask[0] = False
                if should_protect_semantic_sparse_rows(sparse_state, field_key):
                    mask[1:SEMANTIC_NEGATIVE_ID + 1] = False
            n_reset = int(mask.sum().item())
            total_rows += int(mask.numel())
            if n_reset <= 0:
                continue
            fresh = torch.empty(
                (n_reset, emb.weight.shape[1]),
                device=emb.weight.device,
                dtype=emb.weight.dtype,
            )
            nn.init.xavier_normal_(fresh)
            emb.weight.data[mask] = fresh
            emb.weight.data[0, :] = 0
            reset_masks[field_key] = mask
            field_reset_counts[field_key] = n_reset
            total_reset += n_reset

        top_reset_fields = [
            key for key, _ in sorted(
                field_reset_counts.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:10]
        ]
        summary = {
            "reset_rows_total": total_reset,
            "eligible_rows_total": total_rows,
            "reset_ratio": float(total_reset / max(total_rows, 1)),
            "field_reset_counts": field_reset_counts,
            "top_reset_fields": top_reset_fields,
        }
        logging.info(
            f"Row-frequency reset: reset_rows={total_reset}, "
            f"reset_ratio={summary['reset_ratio']:.6f}, "
            f"top_fields={top_reset_fields}")
        return reset_masks, summary

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Preserves low-cardinality embeddings and the sequence time-bucket
        embedding. Synthetic abs-time user_int fields intentionally follow the
        same table-reset rule as ordinary user_int fields.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized. This matches the master baseline:
                threshold=0 reinitializes every existing Embedding whose
                vocab_size is greater than 0.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        tokenizers_for_reset = [
            self.user_ns_tokenizer,
            self.item_ns_tokenizer,
        ]
        if self.user_pair_tokenizer is not None:
            tokenizers_for_reset.append(self.user_pair_tokenizer)
        for tokenizer in tokenizers_for_reset:
            specs = tokenizer.feature_specs
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # time_embedding is always preserved
        if self.num_time_buckets > 0:
            skip_count += 1

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        time_bucket_ids: torch.Tensor,
        rel_time_feats: Optional[torch.Tensor] = None,
        freq_bucket_data: Optional[torch.Tensor] = None,
        numeric_feats: Optional[torch.Tensor] = None,
        numeric_mask: Optional[torch.Tensor] = None,
        domain: Optional[str] = None,
    ) -> torch.Tensor:
        """Embeds a sequence domain by concatenating sideinfo embeddings and projecting to d_model."""
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                e = emb(seq[:, i, :])  # (B, L, emb_dim)
                if (
                    self.use_freq_bucket_embedding
                    and self.seq_freq_bucket_embedding is not None
                    and freq_bucket_data is not None
                    and i < freq_bucket_data.shape[1]
                ):
                    bucket_emb = self.seq_freq_bucket_embedding(
                        freq_bucket_data[:, i, :].long())
                    bucket_emb = self.seq_freq_bucket_proj(bucket_emb).to(dtype=e.dtype)
                    e = e + bucket_emb
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # Add time bucket embedding (all-zero ids produce zero vectors via padding_idx=0)
        if self.num_time_buckets > 0:
            token_emb = token_emb + self.time_embedding(time_bucket_ids)

        if (
            self.use_cont_time_feats
            and rel_time_feats is not None
            and domain is not None
            and domain in self._seq_time_feat_proj
        ):
            time_feat = rel_time_feats.to(device=token_emb.device, dtype=token_emb.dtype)
            token_emb = token_emb + self._seq_time_feat_proj[domain](time_feat)

        if (
            domain is not None
            and domain in self._seq_numeric_proj
            and numeric_feats is not None
        ):
            numeric = numeric_feats.to(device=token_emb.device, dtype=token_emb.dtype)
            if numeric_mask is None:
                mask = torch.ones_like(numeric)
            else:
                mask = numeric_mask.to(device=token_emb.device, dtype=token_emb.dtype)
            numeric_input = torch.cat([numeric, mask], dim=-1)
            token_emb = token_emb + self._seq_numeric_proj[domain](numeric_input)

        return token_emb

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for block_idx, block in enumerate(self.blocks):
            # Precompute RoPE cos/sin for each sequence
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )
            if self._erank_capture_enabled:
                all_q_out = torch.cat(curr_qs, dim=1)
                self._capture_erank(f"block{block_idx}_q_out", all_q_out)
                self._capture_erank(f"block{block_idx}_ns_out", curr_ns)
                self._capture_erank(
                    f"block{block_idx}_combined_out",
                    torch.cat(curr_qs + [curr_ns], dim=1),
                )

        # Output: concatenate all sequences' Q tokens then project via MLP
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)

        return output, curr_ns

    def _apply_ns_output_fusion(
        self,
        output: torch.Tensor,
        ns_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Optionally add a gated residual from final NS tokens to output."""
        if (
            not self.use_ns_output_fusion
            or self.ns_output_fusion_mlp is None
            or ns_tokens.numel() == 0
        ):
            return output
        if self.use_global_context_token:
            ns_pooled = ns_tokens[:, 0]
        else:
            ns_pooled = ns_tokens.mean(dim=1)
        ns_pooled = ns_pooled.to(device=output.device, dtype=output.dtype)
        ns_residual = self.ns_output_fusion_mlp(ns_pooled)
        gate = torch.sigmoid(self.ns_output_fusion_gate_logit).to(
            device=output.device,
            dtype=output.dtype,
        )
        return output + gate * ns_residual

    def _build_user_dense_input(self, inputs: ModelInput) -> torch.Tensor:
        """Return dense values, optionally concatenated with valid-value mask."""
        if not self.use_user_dense_mask:
            return inputs.user_dense_feats
        mask = inputs.user_dense_valid_mask
        if mask.shape != inputs.user_dense_feats.shape:
            raise ValueError(
                f"user_dense_valid_mask shape {tuple(mask.shape)} must match "
                f"user_dense_feats shape {tuple(inputs.user_dense_feats.shape)}")
        return torch.cat([inputs.user_dense_feats, mask.to(inputs.user_dense_feats.dtype)], dim=-1)

    @staticmethod
    def _dense_autocast_disabled(tensor: torch.Tensor):
        """Disable CUDA autocast around raw dense-feature projections.

        Raw dense features are not normalized in the dataset and may contain
        values far outside fp16's safe dynamic range. Keeping only these small
        projection MLPs in fp32 avoids silent Inf/NaN creation when AMP is on.
        """
        if not tensor.is_cuda:
            return nullcontext()
        try:
            return torch.amp.autocast('cuda', enabled=False)
        except (AttributeError, TypeError):
            return torch.cuda.amp.autocast(enabled=False)

    def _project_dense_token(
        self,
        proj: nn.Module,
        dense_input: torch.Tensor,
        target_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Project raw dense features in fp32, optionally casting the token."""
        with self._dense_autocast_disabled(dense_input):
            token = F.silu(proj(dense_input.float()))
        if target_dtype is not None:
            token = token.to(dtype=target_dtype)
        return token

    def _build_user_dense_token_and_overrides(
        self,
        inputs: ModelInput,
    ) -> Tuple[
        Optional[torch.Tensor],
        Dict[int, torch.Tensor],
        Dict[int, torch.Tensor],
        Dict[int, torch.Tensor],
    ]:
        """Build the user dense NS token and optional aligned fid overrides."""
        if not self.has_user_dense:
            return None, {}, {}, {}

        if self.user_dense_encoder is None:
            dense_token = self._project_dense_token(
                self.user_dense_proj,
                self._build_user_dense_input(inputs),
            )
            return dense_token, {}, {}, {}

        dense_mask = inputs.user_dense_valid_mask
        if dense_mask.shape != inputs.user_dense_feats.shape:
            raise ValueError(
                f"user_dense_valid_mask shape {tuple(dense_mask.shape)} must "
                f"match user_dense_feats shape {tuple(inputs.user_dense_feats.shape)}")

        with self._dense_autocast_disabled(inputs.user_dense_feats):
            dense_token, dense_emb_by_fid, dense_valid_by_fid = self.user_dense_encoder(
                inputs.user_dense_feats.float(),
                dense_mask.float(),
            )

        overrides: Dict[int, torch.Tensor] = {}
        for fid_str, fusion in self.aligned_fusions.items():
            fid = int(fid_str)
            fid_idx = self.user_fid_to_idx[fid]
            if self.aligned_fusion_type in {
                'element', 'value_residual', 'simple_weighted', 'simple_gate'
            }:
                dense_offset, dense_len = self.user_dense_fid_to_entry[fid]
                dense_values = inputs.user_dense_feats[
                    :, dense_offset:dense_offset + dense_len
                ]
                dense_mask = inputs.user_dense_valid_mask[
                    :, dense_offset:dense_offset + dense_len
                ]
                int_vals, int_emb_all, freq_vals = self.user_ns_tokenizer._embed_one_fid_positions(
                    inputs.user_int_feats,
                    fid_idx,
                    freq_feats=inputs.user_int_freq,
                    freq_bucket_feats=inputs.user_int_freq_bucket,
                )
                target_dtype = int_emb_all.dtype
                dense_values = dense_values.to(device=int_emb_all.device, dtype=target_dtype)
                dense_mask = dense_mask.to(device=int_emb_all.device)
                int_vals = int_vals.to(device=int_emb_all.device)
                freq_vals = (
                    freq_vals.to(device=int_emb_all.device)
                    if freq_vals is not None else None
                )
                if self.aligned_fusion_type in {
                    'value_residual', 'simple_weighted', 'simple_gate'
                }:
                    base_emb = self.user_ns_tokenizer._embed_one_fid(
                        inputs.user_int_feats,
                        fid_idx,
                        freq_feats=inputs.user_int_freq,
                        freq_bucket_feats=inputs.user_int_freq_bucket,
                    )
                    overrides[fid_idx] = fusion(
                        base_emb,
                        int_emb_all,
                        dense_values,
                        dense_mask,
                        int_vals,
                        freq_vals,
                    )
                else:
                    overrides[fid_idx] = fusion(
                        int_emb_all,
                        dense_values,
                        dense_mask,
                        int_vals,
                        freq_vals,
                    )
            else:
                int_emb = self.user_ns_tokenizer._embed_one_fid(
                    inputs.user_int_feats,
                    fid_idx,
                    freq_feats=inputs.user_int_freq,
                    freq_bucket_feats=inputs.user_int_freq_bucket,
                )
                overrides[fid_idx] = fusion(
                    int_emb,
                    dense_emb_by_fid[fid].to(device=int_emb.device, dtype=int_emb.dtype),
                    dense_valid_by_fid[fid].to(device=int_emb.device, dtype=int_emb.dtype),
                )
        return dense_token, overrides, dense_emb_by_fid, dense_valid_by_fid

    def _build_ue_item_cross(
        self,
        dense_emb_by_fid: Dict[int, torch.Tensor],
        dense_valid_by_fid: Dict[int, torch.Tensor],
        item_target: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Build the UE x item cross representation, if enabled."""
        if (
            not self.use_ue_item_cross
            or self.ue_item_cross_ue_proj is None
            or self.ue_item_cross_mlp is None
        ):
            return None
        ue_parts: List[torch.Tensor] = []
        ue_valid_parts: List[torch.Tensor] = []
        for fid in self.valid_ue_item_cross_fids:
            if fid not in dense_emb_by_fid or fid not in dense_valid_by_fid:
                continue
            emb = dense_emb_by_fid[fid].to(device=item_target.device)
            valid = dense_valid_by_fid[fid].to(
                device=item_target.device, dtype=item_target.dtype)
            ue_parts.append(emb.to(dtype=item_target.dtype))
            ue_valid_parts.append(valid)
        if not ue_parts:
            return item_target.new_zeros(item_target.shape)

        stacked = torch.stack(ue_parts, dim=1)
        valid = torch.stack([v.squeeze(-1) for v in ue_valid_parts], dim=1)
        valid_sum = valid.sum(dim=1, keepdim=True)
        has_ue = valid_sum > 0
        weights = valid / valid_sum.clamp_min(1.0)
        ue = (stacked * weights.unsqueeze(-1).to(dtype=stacked.dtype)).sum(dim=1)
        ue = self.ue_item_cross_ue_proj(ue).to(dtype=item_target.dtype)
        if self.ue_item_cross_formula == 'hadamard':
            cross_input = ue * item_target
        else:
            cross_input = torch.cat(
                [ue, item_target, ue * item_target, ue - item_target],
                dim=-1,
            )
        cross = self.ue_item_cross_mlp(cross_input).to(dtype=item_target.dtype)
        return cross * has_ue.to(dtype=cross.dtype)

    def _apply_global_context(self, ns_tokens: torch.Tensor) -> torch.Tensor:
        if self.global_context_mlp is None:
            return ns_tokens
        global_context = self.global_context_mlp(
            ns_tokens.mean(dim=1)).to(dtype=ns_tokens.dtype)
        if self.use_global_context_residual:
            gate = torch.sigmoid(self.global_context_gate_logit).to(
                device=ns_tokens.device,
                dtype=ns_tokens.dtype,
            )
            return ns_tokens + gate * global_context.unsqueeze(1)
        if self.use_global_context_token:
            return torch.cat([global_context.unsqueeze(1), ns_tokens], dim=1)
        return ns_tokens

    def _apply_ns_pre_interaction(self, ns_tokens: torch.Tensor) -> torch.Tensor:
        if self.ns_cross_net is not None:
            if ns_tokens.shape[1] != self.num_ns:
                raise RuntimeError(
                    f"NS token count mismatch: expected {self.num_ns}, "
                    f"got {ns_tokens.shape[1]}")
            batch_size = ns_tokens.shape[0]
            ns_flat = ns_tokens.reshape(batch_size, self.num_ns * self.d_model)
            ns_flat = self.ns_cross_net(ns_flat)
            ns_tokens = ns_flat.reshape(batch_size, self.num_ns, self.d_model)
            if self.ns_cross_ln is not None:
                ns_tokens = self.ns_cross_ln(ns_tokens)
        if self.ns_se_gate is not None:
            ns_tokens = self.ns_se_gate(ns_tokens)
        return ns_tokens

    def _build_ns_tokens_and_item_target(
        self,
        inputs: ModelInput,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build NS tokens plus the item-side target vector used by DIN."""
        (
            user_dense_tok,
            user_fid_overrides,
            dense_emb_by_fid,
            dense_valid_by_fid,
        ) = self._build_user_dense_token_and_overrides(inputs)
        user_ns = self.user_ns_tokenizer(
            inputs.user_int_feats,
            fid_overrides=user_fid_overrides,
            freq_feats=inputs.user_int_freq,
            freq_bucket_feats=inputs.user_int_freq_bucket,
        )
        item_ns = self.item_ns_tokenizer(
            inputs.item_int_feats,
            freq_feats=inputs.item_int_freq,
            freq_bucket_feats=inputs.item_int_freq_bucket,
        )
        item_parts = [item_ns]
        item_dense_tok: Optional[torch.Tensor] = None
        if self.has_item_dense:
            item_dense_tok = self._project_dense_token(
                self.item_dense_proj,
                inputs.item_dense_feats,
                item_ns.dtype,
            ).unsqueeze(1)
            item_parts.append(item_dense_tok)
        item_target = torch.cat(item_parts, dim=1).mean(dim=1)
        item_target = self._apply_din_item_id_target(item_target, inputs)
        ue_item_cross_tok = self._build_ue_item_cross(
            dense_emb_by_fid,
            dense_valid_by_fid,
            item_target,
        )

        ns_parts = [user_ns]
        pair_dense_aux: Optional[torch.Tensor] = None
        if self.user_pair_tokenizer is not None:
            shared_fid_embedder = None
            if self.pair_keep_user_int_path:
                def shared_fid_embedder(
                    fid: int,
                ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
                    fid_idx = self.user_fid_to_idx[int(fid)]
                    return self.user_ns_tokenizer._embed_one_fid_positions(
                        inputs.user_int_feats,
                        fid_idx,
                        freq_feats=inputs.user_int_freq,
                        freq_bucket_feats=inputs.user_int_freq_bucket,
                    )

            pair_ns = self.user_pair_tokenizer(
                inputs.user_int_feats,
                inputs.user_dense_feats,
                inputs.user_dense_valid_mask,
                freq_feats=inputs.user_int_freq,
                freq_bucket_feats=inputs.user_int_freq_bucket,
                shared_fid_embedder=shared_fid_embedder,
            )
            if self.pair_fuse_with_user_dense:
                if pair_ns.shape[1] != 1:
                    raise ValueError(
                        "pair_fuse_with_user_dense expects exactly one pair token")
                pair_dense_aux = pair_ns[:, 0, :]
            else:
                ns_parts.append(pair_ns.to(dtype=user_ns.dtype))
        if user_dense_tok is not None:
            dense_aux = user_dense_tok
            if self.pair_fuse_with_user_dense:
                if pair_dense_aux is None:
                    raise ValueError(
                        "pair_fuse_with_user_dense requires a pair token")
                beta = self.pair_dense_fusion_beta
                pair_dense_aux = pair_dense_aux.to(
                    device=dense_aux.device, dtype=dense_aux.dtype)
                dense_aux = (1.0 - beta) * dense_aux + beta * pair_dense_aux
            if (
                ue_item_cross_tok is not None
                and self.use_ue_item_cross
                and self.ue_item_cross_mode == 'residual'
            ):
                gate = torch.sigmoid(self.ue_item_cross_gate_logit).to(
                    device=dense_aux.device,
                    dtype=dense_aux.dtype,
                )
                dense_aux = dense_aux + gate * ue_item_cross_tok.to(
                    device=dense_aux.device,
                    dtype=dense_aux.dtype,
                )
            ns_parts.append(dense_aux.to(dtype=user_ns.dtype).unsqueeze(1))
        elif self.pair_fuse_with_user_dense:
            raise ValueError(
                "pair_fuse_with_user_dense requires a user dense token")
        ns_parts.append(item_ns)
        if item_dense_tok is not None:
            ns_parts.append(item_dense_tok)
        if (
            ue_item_cross_tok is not None
            and self.use_ue_item_cross
            and self.ue_item_cross_mode == 'token'
        ):
            ns_parts.append(ue_item_cross_tok.to(dtype=user_ns.dtype).unsqueeze(1))
        ns_tokens = torch.cat(ns_parts, dim=1)
        ns_tokens = self._apply_global_context(ns_tokens)
        ns_tokens = self._apply_ns_pre_interaction(ns_tokens)
        return ns_tokens, item_target

    def _apply_din_item_id_target(
        self,
        item_target: torch.Tensor,
        inputs: ModelInput,
    ) -> torch.Tensor:
        """Optionally replace/augment the DIN query with raw item_id hash.

        This path is intentionally DIN-only. It does not append item_id to
        ``item_ns`` and therefore leaves the main RankMixer sparse path and
        sparse-frequency sidecars unchanged.
        """
        if (
            not self.use_din_item_id_target
            or self.din_item_id_embedding is None
            or self.din_item_id_norm is None
            or inputs.din_item_id_hash is None
        ):
            return item_target

        item_id_hash = inputs.din_item_id_hash.to(
            device=item_target.device,
            dtype=torch.long,
        )
        item_id_hash = torch.clamp(
            item_id_hash,
            min=0,
            max=self.din_item_id_hash_buckets,
        )
        id_target = self.din_item_id_embedding(item_id_hash)
        id_target = self.din_item_id_norm(id_target).to(dtype=item_target.dtype)
        if self.din_item_id_target_mode == 'only':
            return id_target
        gate = torch.sigmoid(self.din_item_id_target_gate_logit).to(
            device=item_target.device,
            dtype=item_target.dtype,
        )
        return item_target + gate * id_target

    def _build_ns_tokens(self, inputs: ModelInput) -> torch.Tensor:
        """Build all NS tokens with optional per-fid dense-int fusion."""
        ns_tokens, _item_target = self._build_ns_tokens_and_item_target(inputs)
        return ns_tokens

    def _apply_din_aux(
        self,
        q_tokens_list: List[torch.Tensor],
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        item_target: torch.Tensor,
    ) -> List[torch.Tensor]:
        if not self.use_din_aux:
            return q_tokens_list

        next_qs: List[torch.Tensor] = []
        for i, q in enumerate(q_tokens_list):
            din = self.din_interests[i](
                seq_tokens_list[i],
                seq_masks_list[i],
                item_target.to(device=q.device, dtype=q.dtype),
            )
            din_raw = din.unsqueeze(1).expand(-1, q.shape[1], -1)
            din_proj = self.din_projs[i](din).unsqueeze(1).expand_as(q)
            gate_input = torch.cat(
                [q, din_raw, q - din_raw, q * din_raw],
                dim=-1,
            )
            gate = torch.sigmoid(self.din_gates[i](gate_input))
            next_qs.append(q + gate * din_proj)
        return next_qs

    def _run_new_din_branch(
        self,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        item_target: torch.Tensor,
    ) -> Tuple[Optional[List[torch.Tensor]], Optional[torch.Tensor]]:
        if not self.use_new_din or self.new_din_branch is None:
            return None, None
        target = item_target.detach() if self.new_din_detach_target else item_target
        per_domain, global_interest, _weights = self.new_din_branch(
            seq_tokens_list,
            seq_masks_list,
            target,
        )
        return per_domain, global_interest

    def _apply_new_din_q_fusion(
        self,
        q_tokens_list: List[torch.Tensor],
        din_interests: Optional[List[torch.Tensor]],
    ) -> List[torch.Tensor]:
        if (
            not self.use_new_din
            or self.new_din_fusion not in {'q', 'both'}
            or din_interests is None
        ):
            return q_tokens_list

        next_qs: List[torch.Tensor] = []
        for i, q in enumerate(q_tokens_list):
            din = din_interests[i].to(device=q.device, dtype=q.dtype)
            din_raw = din.unsqueeze(1).expand(-1, q.shape[1], -1)
            din_proj = self.new_din_q_projs[i](din).unsqueeze(1).expand_as(q)
            gate_input = torch.cat(
                [q, din_raw, q - din_raw, q * din_raw],
                dim=-1,
            )
            gate = torch.sigmoid(self.new_din_q_gates[i](gate_input))
            next_qs.append(q + gate * din_proj)
        return next_qs

    def _apply_new_din_output_fusion(
        self,
        output: torch.Tensor,
        din_global: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            not self.use_new_din
            or self.new_din_fusion not in {'output', 'both'}
            or din_global is None
            or self.new_din_output_proj is None
        ):
            return output
        din = din_global.to(device=output.device, dtype=output.dtype)
        din = self.new_din_output_proj(din)
        return torch.cat([output, din], dim=-1)

    def _build_seq_tokens_and_masks(
        self,
        inputs: ModelInput,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Embed every sequence domain and build its padding mask."""
        seq_tokens_list = []
        seq_masks_list = []
        rel_time_map = inputs.seq_rel_time_feats or {}
        freq_bucket_map = inputs.seq_freq_bucket_by_domain or {}
        numeric_map = inputs.seq_numeric_feats or {}
        numeric_mask_map = inputs.seq_numeric_masks or {}
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                rel_time_feats=rel_time_map.get(domain),
                freq_bucket_data=freq_bucket_map.get(domain),
                numeric_feats=numeric_map.get(domain),
                numeric_mask=numeric_mask_map.get(domain),
                domain=domain,
            )
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(
                inputs.seq_lens[domain],
                inputs.seq_data[domain].shape[2],
            )
            seq_masks_list.append(mask)
        return seq_tokens_list, seq_masks_list

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        # 1. NS tokens: tokenizer projection plus optional dense-int fusion.
        ns_tokens, item_target = self._build_ns_tokens_and_item_target(inputs)

        # 2. Embed each sequence domain (dynamic).
        seq_tokens_list, seq_masks_list = self._build_seq_tokens_and_masks(inputs)
        new_din_interests, new_din_global = self._run_new_din_branch(
            seq_tokens_list, seq_masks_list, item_target)

        # 3. Generate independent Q tokens per sequence via MultiSeqQueryGenerator
        q_tokens_list = self.query_generator(
            ns_tokens,
            seq_tokens_list,
            seq_masks_list,
            item_target=item_target,
        )
        q_tokens_list = self._apply_new_din_q_fusion(
            q_tokens_list, new_din_interests)
        q_tokens_list = self._apply_din_aux(
            q_tokens_list, seq_tokens_list, seq_masks_list, item_target)
        if self._erank_capture_enabled:
            all_q_init = torch.cat(q_tokens_list, dim=1)
            self._capture_erank("ns_init", ns_tokens)
            self._capture_erank("q_init", all_q_init)
            self._capture_erank(
                "combined_init",
                torch.cat(q_tokens_list + [ns_tokens], dim=1),
            )

        # 4. Dropout + MultiSeqHyFormerBlock stack + output projection
        output, ns_out = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )
        output = self._apply_ns_output_fusion(output, ns_out)

        # 5. Classifier
        classifier_input = self._apply_new_din_output_fusion(output, new_din_global)
        logits = self.clsfier(classifier_input)  # (B, action_num)
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        ns_tokens, item_target = self._build_ns_tokens_and_item_target(inputs)
        seq_tokens_list, seq_masks_list = self._build_seq_tokens_and_masks(inputs)
        new_din_interests, new_din_global = self._run_new_din_branch(
            seq_tokens_list, seq_masks_list, item_target)

        q_tokens_list = self.query_generator(
            ns_tokens,
            seq_tokens_list,
            seq_masks_list,
            item_target=item_target,
        )
        q_tokens_list = self._apply_new_din_q_fusion(
            q_tokens_list, new_din_interests)
        q_tokens_list = self._apply_din_aux(
            q_tokens_list, seq_tokens_list, seq_masks_list, item_target)
        if self._erank_capture_enabled:
            all_q_init = torch.cat(q_tokens_list, dim=1)
            self._capture_erank("ns_init", ns_tokens)
            self._capture_erank("q_init", all_q_init)
            self._capture_erank(
                "combined_init",
                torch.cat(q_tokens_list + [ns_tokens], dim=1),
            )

        output, ns_out = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )
        output = self._apply_ns_output_fusion(output, ns_out)

        classifier_input = self._apply_new_din_output_fusion(output, new_din_global)
        logits = self.clsfier(classifier_input)
        return logits, output
