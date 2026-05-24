"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import glob
import itertools
import random
import shutil
import logging
import math
import sys
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping
from model import ModelInput
from sparse_frequency import sparse_policy_field_is_protected
from feature_semantics import (
    SEMANTIC_NEGATIVE_ID,
    should_protect_semantic_sparse_rows,
)


CHECKPOINT_TRAINING_STATE_NAME = "training_state.pt"
LATEST_TRAINING_STATE_NAME = "latest_training_state.pt"


class DenseOnlyEMA:
    """EMA shadow for dense optimizer parameters only."""

    def __init__(
        self,
        model: nn.Module,
        param_names: List[str],
        decay: float,
    ) -> None:
        self.decay: float = float(decay)
        if not (0.0 < self.decay < 1.0):
            raise ValueError(
                f"ema_decay must be in (0, 1) when enabled, got {decay}")
        self.scope: str = 'dense'
        self.param_names: List[str] = list(dict.fromkeys(param_names))
        named_params = dict(model.named_parameters())
        self.shadow: Dict[str, torch.Tensor] = {}
        for name in self.param_names:
            param = named_params.get(name)
            if param is None or not param.requires_grad:
                continue
            self.shadow[name] = param.detach().clone()
        if not self.shadow:
            raise ValueError("DenseOnlyEMA has no parameters to track")

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        named_params = dict(model.named_parameters())
        for name, shadow in self.shadow.items():
            param = named_params.get(name)
            if param is None:
                raise KeyError(f"EMA parameter {name!r} not found in model")
            if shadow.device != param.device or shadow.dtype != param.dtype:
                shadow = shadow.to(device=param.device, dtype=param.dtype)
                self.shadow[name] = shadow
            shadow.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "scope": self.scope,
            "decay": self.decay,
            "param_names": list(self.param_names),
            "shadow": {
                name: tensor.detach().clone()
                for name, tensor in self.shadow.items()
            },
        }

    @torch.no_grad()
    def reset_to_model(self, model: nn.Module) -> None:
        named_params = dict(model.named_parameters())
        next_shadow: Dict[str, torch.Tensor] = {}
        for name in self.param_names:
            param = named_params.get(name)
            if param is None:
                continue
            next_shadow[name] = param.detach().clone()
        if not next_shadow:
            raise ValueError("EMA reset did not match any dense parameter")
        self.shadow = next_shadow

    @torch.no_grad()
    def load_state_dict(
        self,
        state: Dict[str, Any],
        model: nn.Module,
    ) -> Tuple[int, List[str]]:
        if not isinstance(state, dict):
            raise ValueError("EMA state must be a dict")
        if state.get("scope", "dense") != self.scope:
            raise ValueError(
                f"EMA scope mismatch: checkpoint={state.get('scope')!r}, "
                f"current={self.scope!r}")
        saved_shadow = state.get("shadow")
        if not isinstance(saved_shadow, dict):
            raise ValueError("EMA state missing shadow tensors")

        named_params = dict(model.named_parameters())
        loaded = 0
        reset_names: List[str] = []
        next_shadow: Dict[str, torch.Tensor] = {}
        for name in self.param_names:
            param = named_params.get(name)
            if param is None:
                continue
            saved_tensor = saved_shadow.get(name)
            if (
                not isinstance(saved_tensor, torch.Tensor)
                or tuple(saved_tensor.shape) != tuple(param.shape)
            ):
                next_shadow[name] = param.detach().clone()
                reset_names.append(name)
                continue
            next_shadow[name] = saved_tensor.detach().to(
                device=param.device,
                dtype=param.dtype,
            ).clone()
            loaded += 1
        if not next_shadow:
            raise ValueError("Loaded EMA state did not match any dense parameter")
        self.shadow = next_shadow
        return loaded, reset_names

    @contextmanager
    def apply_to(self, model: nn.Module):
        backup = self._apply_to_model(model)
        try:
            yield
        finally:
            self._restore_model(model, backup)

    @torch.no_grad()
    def _apply_to_model(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        named_params = dict(model.named_parameters())
        backup: Dict[str, torch.Tensor] = {}
        for name, shadow in self.shadow.items():
            param = named_params.get(name)
            if param is None:
                raise KeyError(f"EMA parameter {name!r} not found in model")
            backup[name] = param.detach().clone()
            param.copy_(shadow.to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def _restore_model(
        self,
        model: nn.Module,
        backup: Dict[str, torch.Tensor],
    ) -> None:
        named_params = dict(model.named_parameters())
        for name, tensor in backup.items():
            param = named_params.get(name)
            if param is None:
                raise KeyError(f"EMA parameter {name!r} not found in model")
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        warmup_steps: int = 0,
        dense_weight_decay: float = 0.01,
        dense_lr_schedule: str = 'constant',
        dense_min_lr_ratio: float = 0.1,
        dense_lr_decay_epochs: float = 0.0,
        sparse_lr: float = 0.05,
        sparse_warmup_steps: int = 0,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        sparse_policy: str = 'table_reset',
        row_reset_max_count: int = 5,
        row_reset_period: int = 1,
        sparse_frequency_state: Optional[Dict[str, Any]] = None,
        sparse_freq_state_path: Optional[str] = None,
        sparse_policy_path: Optional[str] = None,
        dense_clip_norm: float = 1.0,
        sparse_clip_norm: float = 1.0,
        use_sparse_row_norm_clip: bool = False,
        row_norm_count5: float = 0.5,
        row_norm_count20: float = 0.8,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        progress_update_every: int = 50,
        progress_min_interval: float = 10.0,
        progress_bar: str = 'auto',
        train_log_mode: str = 'compact',
        best_checkpoint_mode: str = 'auc',
        train_config: Optional[Dict[str, Any]] = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        amp_dtype: str = 'none',
        save_training_state: bool = True,
        forward_model: Optional[nn.Module] = None,
        erank_log_every: int = 0,
        erank_sample_size: int = 128,
        erank_log_valid_batches: int = 0,
        ema_decay: float = 0.0,
        ema_scope: str = 'dense',
    ) -> None:
        self.model: nn.Module = model
        self.forward_model: nn.Module = forward_model if forward_model is not None else model
        self.model_for_optim: nn.Module = self._unwrap_model(model)
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.distributed: bool = distributed
        self.rank: int = rank
        self.world_size: int = world_size
        self.is_main_process: bool = (rank == 0)
        self.writer = writer if self.is_main_process else None
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        dense_weight_decay = max(0.0, float(dense_weight_decay))
        if dense_lr_schedule not in {'constant', 'cosine'}:
            raise ValueError(
                f"Unsupported dense_lr_schedule={dense_lr_schedule!r}; "
                "expected 'constant' or 'cosine'.")
        if hasattr(self.model_for_optim, 'get_sparse_params'):
            sparse_params = list(self.model_for_optim.get_sparse_params())
        else:
            sparse_params = []
        sparse_ptrs = {p.data_ptr() for p in sparse_params}
        dense_param_groups, dense_params = self._build_dense_param_groups(
            sparse_ptrs=sparse_ptrs,
            dense_weight_decay=dense_weight_decay,
        )
        self.sparse_params_for_clip: List[nn.Parameter] = sparse_params
        self.dense_params_for_clip: List[nn.Parameter] = dense_params
        self.ema_decay: float = float(ema_decay)
        self.ema_scope: str = str(ema_scope or 'dense').lower()
        if self.ema_scope != 'dense':
            raise ValueError(
                f"Unsupported ema_scope={ema_scope!r}; only 'dense' is "
                "implemented because sparse rows may be reset/remapped.")
        if self.ema_decay < 0.0:
            raise ValueError(f"ema_decay must be non-negative, got {ema_decay}")
        if self.ema_decay >= 1.0:
            raise ValueError(f"ema_decay must be < 1.0, got {ema_decay}")
        if self.ema_decay > 0.0:
            dense_ptrs = {p.data_ptr() for p in dense_params}
            ema_param_names = [
                name
                for name, param in self.model_for_optim.named_parameters()
                if param.requires_grad and param.data_ptr() in dense_ptrs
            ]
            self.ema: Optional[DenseOnlyEMA] = DenseOnlyEMA(
                self.model_for_optim,
                param_names=ema_param_names,
                decay=self.ema_decay,
            )
        else:
            self.ema = None

        if sparse_params:
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            if self.is_main_process:
                decay_count = sum(
                    p.numel() for group in dense_param_groups
                    if group.get('weight_decay', 0.0) > 0.0
                    for p in group['params']
                )
                no_decay_count = dense_param_count - decay_count
                logging.info(
                    f"Sparse params: {len(sparse_params)} tensors, "
                    f"{sparse_param_count:,} parameters "
                    f"(Adagrad lr={sparse_lr})")
                logging.info(
                    f"Dense params: {len(dense_params)} tensors, "
                    f"{dense_param_count:,} parameters "
                    f"(AdamW lr={lr}, weight_decay={dense_weight_decay}, "
                    f"decay_params={decay_count:,}, "
                    f"no_decay_params={no_decay_count:,})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
        else:
            self.sparse_optimizer = None
            if self.is_main_process:
                dense_param_count = sum(p.numel() for p in dense_params)
                logging.info(
                    f"Dense params: {len(dense_params)} tensors, "
                    f"{dense_param_count:,} parameters "
                    f"(AdamW lr={lr}, weight_decay={dense_weight_decay})")
        self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            dense_param_groups, lr=lr, betas=(0.9, 0.98)
        )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.warmup_steps: int = max(0, int(warmup_steps))
        self.dense_weight_decay: float = max(0.0, float(dense_weight_decay))
        self.dense_lr_schedule: str = dense_lr_schedule
        self.dense_min_lr_ratio: float = min(
            1.0, max(0.0, float(dense_min_lr_ratio)))
        self.dense_lr_decay_epochs: float = max(
            0.0, float(dense_lr_decay_epochs))
        self.base_dense_lr: float = lr
        self.base_sparse_lr: float = sparse_lr
        self.sparse_warmup_steps: int = max(0, int(sparse_warmup_steps))
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_policy: str = sparse_policy
        self.row_reset_max_count: int = int(row_reset_max_count)
        self.row_reset_period: int = max(1, int(row_reset_period))
        self.sparse_frequency_state: Optional[Dict[str, Any]] = sparse_frequency_state
        self.sparse_freq_state_path: Optional[str] = sparse_freq_state_path
        self.sparse_policy_path: Optional[str] = sparse_policy_path
        self.train_log_mode: str = train_log_mode
        self.best_checkpoint_mode: str = str(best_checkpoint_mode or 'auc').lower()
        if self.best_checkpoint_mode not in {'auc', 'last_epoch'}:
            raise ValueError(
                f"Unknown best_checkpoint_mode={best_checkpoint_mode!r}; "
                "expected 'auc' or 'last_epoch'.")
        self.save_training_state: bool = bool(save_training_state)
        self.resume_completed_epoch: int = 0
        self.resume_next_epoch: int = 1
        self.resume_global_step: int = 0
        self.resume_state_path: Optional[str] = None
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.dense_clip_norm: float = max(0.0, float(dense_clip_norm))
        self.sparse_clip_norm: float = max(0.0, float(sparse_clip_norm))
        self.use_sparse_row_norm_clip: bool = bool(use_sparse_row_norm_clip)
        self.row_norm_count5: float = max(0.0, float(row_norm_count5))
        self.row_norm_count20: float = max(0.0, float(row_norm_count20))
        self.total_schedule_steps: int = max(
            1, len(self.train_loader) * max(1, self.num_epochs))
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.progress_update_every: int = max(1, int(progress_update_every))
        self.progress_min_interval: float = max(0.0, float(progress_min_interval))
        self.progress_bar: str = str(progress_bar or 'auto').lower()
        if self.progress_bar not in {'auto', 'always', 'never'}:
            raise ValueError(f"Unknown progress_bar={progress_bar!r}")
        if self.distributed and self.eval_every_n_steps > 0:
            if self.is_main_process:
                logging.warning("Step-level validation is disabled in DDP mode; "
                                "validation will run at epoch boundaries.")
            self.eval_every_n_steps = 0
        self.train_config: Optional[Dict[str, Any]] = train_config
        self.erank_log_every: int = max(0, int(erank_log_every))
        self.erank_sample_size: int = max(1, int(erank_sample_size))
        self.erank_log_valid_batches: int = max(0, int(erank_log_valid_batches))
        self.amp_dtype: str = amp_dtype
        self.use_amp: bool = (
            amp_dtype == 'fp16'
            and torch.cuda.is_available()
            and str(device).startswith('cuda')
        )
        if amp_dtype != 'none' and not self.use_amp and self.is_main_process:
            logging.warning(
                f"AMP requested with amp_dtype={amp_dtype!r}, but it is disabled "
                f"on device={device!r}; falling back to FP32.")
        try:
            self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        if self.is_main_process:
            logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                         f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                         f"dense_warmup_steps={self.warmup_steps}, "
                         f"dense_lr_schedule={self.dense_lr_schedule}, "
                         f"dense_min_lr_ratio={self.dense_min_lr_ratio}, "
                         f"dense_lr_decay_epochs={self.dense_lr_decay_epochs}, "
                         f"sparse_warmup_steps={self.sparse_warmup_steps}, "
                         f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}, "
                         f"sparse_policy={self.sparse_policy}, "
                         f"row_reset_max_count={self.row_reset_max_count}, "
                         f"row_reset_period={self.row_reset_period}, "
                         f"dense_clip_norm={self.dense_clip_norm}, "
                         f"sparse_clip_norm={self.sparse_clip_norm}, "
                         f"use_sparse_row_norm_clip={self.use_sparse_row_norm_clip}, "
                         f"row_norm_count5={self.row_norm_count5}, "
                         f"row_norm_count20={self.row_norm_count20}, "
                         f"progress_update_every={self.progress_update_every}, "
                         f"progress_min_interval={self.progress_min_interval}, "
                         f"progress_bar={self.progress_bar}, "
                         f"best_checkpoint_mode={self.best_checkpoint_mode}, "
                         f"save_training_state={self.save_training_state}, "
                         f"erank_log_every={self.erank_log_every}, "
                         f"erank_sample_size={self.erank_sample_size}, "
                         f"erank_log_valid_batches={self.erank_log_valid_batches}, "
                         f"ema_decay={self.ema_decay}, "
                         f"ema_scope={self.ema_scope}, "
                         f"amp_dtype={self.amp_dtype}, use_amp={self.use_amp}, "
                         f"distributed={distributed}, rank={rank}, world_size={world_size}")

    @staticmethod
    def _unwrap_model(model: nn.Module) -> nn.Module:
        """Return the underlying module for DDP/DataParallel wrappers."""
        return model.module if hasattr(model, 'module') else model

    def _set_erank_capture(self, enabled: bool) -> None:
        if hasattr(self.model_for_optim, 'set_erank_capture'):
            self.model_for_optim.set_erank_capture(
                enabled=enabled,
                sample_size=self.erank_sample_size,
            )

    def _pop_erank_stats(self) -> Dict[str, Dict[str, float]]:
        if hasattr(self.model_for_optim, 'pop_erank_stats'):
            return self.model_for_optim.pop_erank_stats()
        return {}

    def _write_erank_stats(
        self,
        stats: Dict[str, Dict[str, float]],
        global_step: Optional[int],
        phase: str,
    ) -> None:
        if not stats or self.writer is None or global_step is None:
            return
        for name, values in stats.items():
            erank = values.get('erank')
            erank_ratio = values.get('erank_ratio')
            if erank is not None and np.isfinite(erank):
                self.writer.add_scalar(f"ERank/{phase}/{name}", erank, global_step)
            if erank_ratio is not None and np.isfinite(erank_ratio):
                self.writer.add_scalar(
                    f"ERankRatio/{phase}/{name}",
                    erank_ratio,
                    global_step,
                )

    def _update_ema(self) -> None:
        if self.ema is not None:
            self.ema.update(self.model_for_optim)

    @contextmanager
    def _ema_weights_context(self):
        if self.ema is None:
            yield
            return
        with self.ema.apply_to(self.model_for_optim):
            yield

    @staticmethod
    def _accumulate_erank_stats(
        target: Dict[str, Dict[str, List[float]]],
        stats: Dict[str, Dict[str, float]],
    ) -> None:
        for name, values in stats.items():
            bucket = target.setdefault(name, {})
            for metric_name in ('erank', 'erank_ratio'):
                value = values.get(metric_name)
                if value is not None and np.isfinite(value):
                    bucket.setdefault(metric_name, []).append(float(value))

    @staticmethod
    def _mean_erank_stats(
        accum: Dict[str, Dict[str, List[float]]],
    ) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for name, values in accum.items():
            out[name] = {
                metric_name: float(np.mean(metric_values))
                for metric_name, metric_values in values.items()
                if metric_values
            }
        return out

    def _build_dense_param_groups(
        self,
        sparse_ptrs: "set[int]",
        dense_weight_decay: float,
    ) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
        """Build AdamW groups while excluding Embeddings from dense params."""
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, param in self.model_for_optim.named_parameters():
            if not param.requires_grad or param.data_ptr() in sparse_ptrs:
                continue
            if param.ndim <= 1 or name.endswith('.bias'):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups: List[Dict[str, Any]] = []
        if decay_params:
            groups.append({
                'params': decay_params,
                'weight_decay': dense_weight_decay,
            })
        if no_decay_params:
            groups.append({
                'params': no_decay_params,
                'weight_decay': 0.0,
            })
        dense_params = decay_params + no_decay_params
        if not dense_params:
            raise ValueError("No dense parameters found for AdamW")
        return groups, dense_params

    def _barrier(self) -> None:
        if self.distributed and dist.is_available() and dist.is_initialized():
            dist.barrier()

    def _sync_early_stop(self) -> None:
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return
        flag = torch.tensor(
            [1 if self.early_stopping.early_stop else 0],
            dtype=torch.int64,
            device=self.device,
        )
        dist.broadcast(flag, src=0)
        self.early_stopping.early_stop = bool(flag.item())

    def _sync_model_parameters(self) -> None:
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return
        for p in self.model_for_optim.parameters():
            dist.broadcast(p.data, src=0)

    def _train_steps_per_epoch(self) -> int:
        """Return the equalized per-rank step count for this epoch.

        DDP requires every rank to execute the same number of backward passes.
        Use the minimum local step count so no rank repeats samples; longer
        ranks drop a small tail when shard sizes are not perfectly balanced.
        """
        local_steps = len(self.train_loader)
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return local_steps
        min_steps_t = torch.tensor([local_steps], dtype=torch.int64, device=self.device)
        max_steps_t = torch.tensor([local_steps], dtype=torch.int64, device=self.device)
        dist.all_reduce(min_steps_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(max_steps_t, op=dist.ReduceOp.MAX)
        min_steps = int(min_steps_t.item())
        max_steps = int(max_steps_t.item())
        if min_steps <= 0:
            raise RuntimeError(
                "DDP training has at least one rank with zero batches. "
                "Reduce NPROC_PER_NODE or increase train_ratio/data size.")
        if self.is_main_process and min_steps < max_steps:
            logging.info(
                f"DDP equal-step training: local batch counts vary "
                f"(min={min_steps}, max={max_steps}); longer ranks will "
                "drop tail batches to avoid repeating samples")
        return min_steps

    def _equalized_train_iter(self, target_steps: int):
        """Yield exactly target_steps batches without repeating local samples."""
        local_steps = len(self.train_loader)
        if target_steps > local_steps:
            raise RuntimeError(
                f"target_steps={target_steps} exceeds local_steps={local_steps}; "
                "DDP step planning should use the minimum local step count.")
        yield from itertools.islice(enumerate(self.train_loader), target_steps)

    def _global_epoch_loss(self, loss_sum: float, step_count: int) -> float:
        """Aggregate epoch loss across ranks and return the global average."""
        stats = torch.tensor(
            [loss_sum, float(step_count)], dtype=torch.float64,
            device=self.device)
        if self.distributed and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        denom = max(float(stats[1].item()), 1.0)
        return float(stats[0].item() / denom)

    @staticmethod
    def _linear_warmup_scale(step: int, warmup_steps: int) -> float:
        """Linear learning-rate warmup scale for a 1-based optimizer step."""
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, max(float(step), 1.0) / float(warmup_steps))

    def _dense_decay_scale(self, step: int) -> float:
        """Return the post-warmup dense LR multiplier."""
        if self.dense_lr_schedule == 'constant':
            return 1.0
        decay_steps = max(1, self.total_schedule_steps - self.warmup_steps)
        progress = (
            max(0.0, float(step - self.warmup_steps))
            / float(decay_steps)
        )
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.dense_min_lr_ratio + (
            1.0 - self.dense_min_lr_ratio) * cosine

    def _apply_lr(self, step: int) -> Dict[str, float]:
        """Apply independent dense and sparse learning-rate schedules."""
        dense_warmup = self._linear_warmup_scale(step, self.warmup_steps)
        dense_decay = self._dense_decay_scale(step)
        dense_lr = self.base_dense_lr * dense_warmup * dense_decay
        for group in self.dense_optimizer.param_groups:
            group['lr'] = dense_lr

        sparse_warmup = self._linear_warmup_scale(
            step, self.sparse_warmup_steps)
        sparse_lr = self.base_sparse_lr * sparse_warmup
        if self.sparse_optimizer is not None:
            for group in self.sparse_optimizer.param_groups:
                group['lr'] = sparse_lr
        return {
            'dense_warmup': dense_warmup,
            'dense_decay': dense_decay,
            'dense_lr': dense_lr,
            'sparse_warmup': sparse_warmup,
            'sparse_lr': sparse_lr,
        }

    def _clip_gradients(self) -> None:
        """Clip dense and sparse gradients independently."""
        if self.dense_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.dense_params_for_clip,
                max_norm=self.dense_clip_norm,
                foreach=False,
            )
        if self.sparse_clip_norm > 0.0 and self.sparse_params_for_clip:
            torch.nn.utils.clip_grad_norm_(
                self.sparse_params_for_clip,
                max_norm=self.sparse_clip_norm,
                foreach=False,
            )

    @torch.no_grad()
    def _clear_adagrad_rows(self, reset_masks: Dict[str, torch.Tensor]) -> Dict[str, int]:
        """Clear Adagrad accumulators for exactly the reset embedding rows."""
        if self.sparse_optimizer is None or not reset_masks:
            return {"adagrad_rows_cleared": 0, "adagrad_tensors_cleared": 0}
        if not hasattr(self.model_for_optim, 'get_sparse_embedding_parameter'):
            raise ValueError("Model does not expose sparse embedding registry")

        rows_cleared = 0
        tensors_cleared = 0
        for field_key, mask in reset_masks.items():
            param = self.model_for_optim.get_sparse_embedding_parameter(field_key)
            state = self.sparse_optimizer.state.get(param)
            if not state:
                continue
            acc = state.get('sum')
            if acc is None:
                continue
            if acc.shape != param.shape:
                raise ValueError(
                    f"Adagrad accumulator shape mismatch for {field_key}: "
                    f"state={tuple(acc.shape)} param={tuple(param.shape)}")
            mask_on_acc = mask.to(device=acc.device, dtype=torch.bool)
            if mask_on_acc.shape[0] != acc.shape[0]:
                raise ValueError(
                    f"Reset mask shape mismatch for {field_key}: "
                    f"mask={tuple(mask_on_acc.shape)} acc={tuple(acc.shape)}")
            n = int(mask_on_acc.sum().item())
            if n <= 0:
                continue
            acc[mask_on_acc] = 0
            rows_cleared += n
            tensors_cleared += 1
        return {
            "adagrad_rows_cleared": rows_cleared,
            "adagrad_tensors_cleared": tensors_cleared,
        }

    @torch.no_grad()
    def _clip_sparse_rows_by_frequency(self) -> Dict[str, int]:
        """Clip low-frequency sparse row norms after Adagrad step."""
        if (
            not self.use_sparse_row_norm_clip
            or self.sparse_frequency_state is None
            or not hasattr(self.model_for_optim, '_sparse_embedding_registry')
        ):
            return {"row_norm_clipped": 0, "row_norm_fields": 0}

        counts_by_field = self.sparse_frequency_state.get("counts") or {}
        registry = self.model_for_optim._sparse_embedding_registry
        clipped_rows = 0
        clipped_fields = 0
        for field_key, entry in registry.items():
            if sparse_policy_field_is_protected(self.sparse_frequency_state, field_key):
                continue
            counts_np = counts_by_field.get(field_key)
            if counts_np is None:
                continue
            emb = entry["embedding"]
            if int(counts_np.shape[0]) != int(emb.num_embeddings):
                raise ValueError(
                    f"Row norm clip counts/embedding mismatch for {field_key}: "
                    f"counts={counts_np.shape[0]} emb={emb.num_embeddings}")
            counts = torch.as_tensor(
                counts_np.astype("int64", copy=False),
                device=emb.weight.device,
                dtype=torch.long,
            )
            mask5 = (counts > 0) & (counts <= 5)
            mask20 = (counts > 5) & (counts <= 20)
            if counts.numel() > 0:
                emb.weight.data[0, :] = 0
                if should_protect_semantic_sparse_rows(
                    self.sparse_frequency_state, field_key):
                    mask5[:SEMANTIC_NEGATIVE_ID + 1] = False
                    mask20[:SEMANTIC_NEGATIVE_ID + 1] = False

            field_clipped = 0
            for mask, max_norm in [
                (mask5, self.row_norm_count5),
                (mask20, self.row_norm_count20),
            ]:
                if max_norm <= 0.0 or not mask.any():
                    continue
                rows = emb.weight.data[mask]
                norms = rows.norm(dim=1, keepdim=True)
                scale = torch.clamp(float(max_norm) / norms.clamp(min=1e-12), max=1.0)
                changed = scale.squeeze(1) < 1.0
                if changed.any():
                    rows.mul_(scale)
                    emb.weight.data[mask] = rows
                    n = int(changed.sum().item())
                    field_clipped += n
                    clipped_rows += n
            if field_clipped > 0:
                clipped_fields += 1

        return {
            "row_norm_clipped": clipped_rows,
            "row_norm_fields": clipped_fields,
        }

    def _should_sparse_reinit(self, epoch: int) -> bool:
        return (
            self.sparse_policy in {'table_reset', 'row_reset', 'full'}
            and int(epoch) >= self.reinit_sparse_after_epoch
            and self.sparse_optimizer is not None
            and (
                self.sparse_policy == 'table_reset'
                or (
                    (int(epoch) - self.reinit_sparse_after_epoch)
                    % self.row_reset_period == 0
                )
            )
        )

    def _apply_sparse_reinit(self, epoch: int) -> None:
        """Apply the configured epoch-end sparse reset policy."""
        epoch = int(epoch)
        if not self._should_sparse_reinit(epoch):
            return
        if self.sparse_policy == 'table_reset':
            # Snapshot Adagrad state per parameter via data_ptr, so state
            # of low-cardinality embeddings can be preserved across rebuild.
            old_state: Dict[int, Any] = {}
            assert self.sparse_optimizer is not None
            for group in self.sparse_optimizer.param_groups:
                for p in group['params']:
                    if p in self.sparse_optimizer.state:
                        old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

            reinit_ptrs = self.model_for_optim.reinit_high_cardinality_params(
                self.reinit_cardinality_threshold)

            sparse_params = self.model_for_optim.get_sparse_params()
            self.sparse_params_for_clip = list(sparse_params)
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params,
                lr=self.sparse_lr,
                weight_decay=self.sparse_weight_decay,
            )
            # Restore optimizer state for low-cardinality embeddings only.
            restored = 0
            for p in sparse_params:
                if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                    self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                    restored += 1
            self._sync_model_parameters()
            if self.is_main_process:
                logging.info(
                    f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                    f"restored optimizer state for {restored}/"
                    f"{len(sparse_params)} sparse params; "
                    f"reinitialized {len(reinit_ptrs)} sparse params")
            return

        if self.sparse_policy in {'row_reset', 'full'}:
            if self.sparse_frequency_state is None:
                raise ValueError(
                    "sparse_policy=row_reset/full requires sparse_frequency_state")
            reset_masks, reset_summary = self.model_for_optim.reinit_rows_by_frequency(
                self.sparse_frequency_state,
                self.row_reset_max_count,
            )
            clear_summary = self._clear_adagrad_rows(reset_masks)
            self._sync_model_parameters()
            if self.is_main_process:
                logging.info(
                    "Row-frequency sparse reset after epoch "
                    f"{epoch}: reset_rows_total="
                    f"{reset_summary['reset_rows_total']}, "
                    f"reset_ratio={reset_summary['reset_ratio']:.6f}, "
                    f"adagrad_rows_cleared="
                    f"{clear_summary['adagrad_rows_cleared']}, "
                    f"top_reset_fields={reset_summary['top_reset_fields']}")

    def _should_refresh_progress(self, step_count: int, total_steps: int) -> bool:
        """Return whether tqdm metadata should be refreshed for this batch."""
        return (
            step_count == 1
            or step_count == total_steps
            or step_count % self.progress_update_every == 0
        )

    def _use_tqdm(self) -> bool:
        """Use dynamic tqdm only when it will not spam line-oriented logs."""
        if not self.is_main_process or self.progress_bar == 'never':
            return False
        if self.progress_bar == 'always':
            return True
        return bool(sys.stderr.isatty())

    def _should_log_progress(
        self,
        step_count: int,
        total_steps: int,
        last_log_time: float,
    ) -> bool:
        if not self.is_main_process:
            return False
        if step_count == 1 or step_count == total_steps:
            return True
        if step_count % self.progress_update_every != 0:
            return False
        return (time.time() - last_log_time) >= self.progress_min_interval

    def _autocast_context(self):
        """Return the autocast context used by train/eval forward passes."""
        if not self.use_amp:
            return nullcontext()
        try:
            return torch.amp.autocast('cuda', dtype=torch.float16)
        except (AttributeError, TypeError):
            return torch.cuda.amp.autocast(dtype=torch.float16)

    @staticmethod
    def resolve_training_state_path(resume_from: str) -> str:
        """Resolve a user-provided resume path to a training-state file.

        Accepted inputs are:
        - a direct ``training_state.pt`` / ``latest_training_state.pt`` file;
        - a ``*.best_model`` checkpoint directory;
        - a checkpoint root directory containing ``latest_training_state.pt``;
        - a ``model.pt`` file whose sibling directory has ``training_state.pt``.
        """
        path = os.path.abspath(os.path.expanduser(str(resume_from or "")))
        if not path:
            raise ValueError("resume_from is empty")

        candidates: List[str] = []
        if os.path.isdir(path):
            candidates.extend([
                os.path.join(path, LATEST_TRAINING_STATE_NAME),
                os.path.join(path, CHECKPOINT_TRAINING_STATE_NAME),
                os.path.join(os.path.dirname(path), LATEST_TRAINING_STATE_NAME),
            ])
        elif os.path.isfile(path):
            base = os.path.basename(path)
            if base in {LATEST_TRAINING_STATE_NAME, CHECKPOINT_TRAINING_STATE_NAME}:
                return path
            parent = os.path.dirname(path)
            candidates.extend([
                os.path.join(parent, CHECKPOINT_TRAINING_STATE_NAME),
                os.path.join(parent, LATEST_TRAINING_STATE_NAME),
                os.path.join(os.path.dirname(parent), LATEST_TRAINING_STATE_NAME),
            ])
        else:
            raise FileNotFoundError(f"resume_from path does not exist: {path}")

        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(
            f"No training state found for resume_from={resume_from!r}; "
            f"looked for: {candidates}")

    def _early_stopping_state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.early_stopping.patience,
            "counter": self.early_stopping.counter,
            "best_score": self.early_stopping.best_score,
            "early_stop": self.early_stopping.early_stop,
            "delta": self.early_stopping.delta,
            "best_saved_score": self.early_stopping.best_saved_score,
            "best_extra_metrics": self.early_stopping.best_extra_metrics,
            "label": self.early_stopping.label,
        }

    def _load_early_stopping_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self.early_stopping.patience = int(
            state.get("patience", self.early_stopping.patience))
        self.early_stopping.counter = int(
            state.get("counter", self.early_stopping.counter))
        self.early_stopping.best_score = state.get("best_score")
        self.early_stopping.early_stop = bool(
            state.get("early_stop", self.early_stopping.early_stop))
        self.early_stopping.delta = float(
            state.get("delta", self.early_stopping.delta))
        self.early_stopping.best_saved_score = float(
            state.get("best_saved_score", self.early_stopping.best_saved_score))
        self.early_stopping.best_extra_metrics = state.get("best_extra_metrics")

    @staticmethod
    def _rng_state_dict() -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            out["torch_cuda_all"] = torch.cuda.get_rng_state_all()
        return out

    @staticmethod
    def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"].cpu())
        cuda_states = state.get("torch_cuda_all")
        if cuda_states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])

    def _training_state_dict(
        self,
        *,
        completed_epoch: int,
        global_step: int,
        phase: str,
        pending_sparse_reset_epoch: Optional[int] = None,
        val_auc: Optional[float] = None,
        val_logloss: Optional[float] = None,
    ) -> Dict[str, Any]:
        return {
            "version": 1,
            "phase": str(phase),
            "completed_epoch": int(completed_epoch),
            "next_epoch": int(completed_epoch) + 1,
            "global_step": int(global_step),
            "total_schedule_steps": int(self.total_schedule_steps),
            "best_checkpoint_mode": self.best_checkpoint_mode,
            "pending_sparse_reset_epoch": (
                None if pending_sparse_reset_epoch is None
                else int(pending_sparse_reset_epoch)
            ),
            "val_auc": None if val_auc is None else float(val_auc),
            "val_logloss": None if val_logloss is None else float(val_logloss),
            "model_state": self.model_for_optim.state_dict(),
            "ema_state": None if self.ema is None else self.ema.state_dict(),
            "dense_optimizer_state": self.dense_optimizer.state_dict(),
            "sparse_optimizer_state": (
                None if self.sparse_optimizer is None
                else self.sparse_optimizer.state_dict()
            ),
            "scaler_state": self.scaler.state_dict(),
            "early_stopping_state": self._early_stopping_state_dict(),
            "rng_state": self._rng_state_dict(),
            "ckpt_params": dict(self.ckpt_params),
            "train_config": dict(self.train_config or {}),
        }

    def _save_training_state_file(
        self,
        path: str,
        *,
        completed_epoch: int,
        global_step: int,
        phase: str,
        pending_sparse_reset_epoch: Optional[int] = None,
        val_auc: Optional[float] = None,
        val_logloss: Optional[float] = None,
    ) -> None:
        if not (self.save_training_state and self.is_main_process):
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            self._training_state_dict(
                completed_epoch=completed_epoch,
                global_step=global_step,
                phase=phase,
                pending_sparse_reset_epoch=pending_sparse_reset_epoch,
                val_auc=val_auc,
                val_logloss=val_logloss,
            ),
            path,
        )
        logging.info(f"Saved training state to {path}")

    def _save_latest_training_state(
        self,
        *,
        completed_epoch: int,
        global_step: int,
        val_auc: Optional[float] = None,
        val_logloss: Optional[float] = None,
    ) -> None:
        self._save_training_state_file(
            os.path.join(self.save_dir, LATEST_TRAINING_STATE_NAME),
            completed_epoch=completed_epoch,
            global_step=global_step,
            phase="latest_epoch_end",
            val_auc=val_auc,
            val_logloss=val_logloss,
        )

    def _pending_sparse_reset_for_checkpoint(
        self,
        completed_epoch: Optional[int],
    ) -> Optional[int]:
        if completed_epoch is None:
            return None
        epoch = int(completed_epoch)
        return epoch if self._should_sparse_reinit(epoch) else None

    def load_training_state(self, resume_from: str) -> str:
        """Load model, optimizer, scaler, early-stopping, LR and RNG state."""
        state_path = self.resolve_training_state_path(resume_from)
        try:
            state = torch.load(
                state_path, map_location=self.device, weights_only=False)
        except TypeError:
            state = torch.load(state_path, map_location=self.device)
        if not isinstance(state, dict) or "model_state" not in state:
            raise ValueError(
                f"{state_path} is not a full training state. "
                "Use training_state.pt/latest_training_state.pt, not model.pt.")

        self.model_for_optim.load_state_dict(state["model_state"], strict=True)
        self.dense_optimizer.load_state_dict(state["dense_optimizer_state"])
        sparse_state = state.get("sparse_optimizer_state")
        if self.sparse_optimizer is not None:
            if sparse_state is None:
                raise ValueError(
                    "Resume state has no sparse optimizer state, but the current "
                    "model uses sparse parameters.")
            self.sparse_optimizer.load_state_dict(sparse_state)
        elif sparse_state is not None and self.is_main_process:
            logging.warning(
                "Resume state contains sparse optimizer state, but current "
                "model has no sparse optimizer; ignoring it.")

        scaler_state = state.get("scaler_state")
        if scaler_state:
            self.scaler.load_state_dict(scaler_state)
        self._load_early_stopping_state(state.get("early_stopping_state") or {})
        ema_state = state.get("ema_state")
        if self.ema is not None:
            if ema_state:
                loaded_ema, reset_ema = self.ema.load_state_dict(
                    ema_state,
                    self.model_for_optim,
                )
                if self.is_main_process:
                    logging.info(
                        f"Loaded EMA state: tensors={loaded_ema}, "
                        f"reset_missing_or_mismatched={len(reset_ema)}")
            else:
                self.ema.reset_to_model(self.model_for_optim)
                if self.is_main_process:
                    logging.warning(
                        "Resume state has no EMA shadow; initializing "
                        "dense-only EMA from current model weights.")
        elif ema_state is not None and self.is_main_process:
            logging.warning(
                "Resume state contains EMA shadow, but current run has "
                "--ema_decay=0; ignoring it.")

        self.resume_completed_epoch = int(state.get("completed_epoch", 0))
        self.resume_next_epoch = int(
            state.get("next_epoch", self.resume_completed_epoch + 1))
        self.resume_next_epoch = max(1, self.resume_next_epoch)
        self.resume_global_step = int(state.get("global_step", 0))
        if "total_schedule_steps" in state:
            self.total_schedule_steps = max(1, int(state["total_schedule_steps"]))
        self._restore_rng_state(state.get("rng_state"))
        pending_sparse_reset_epoch = state.get("pending_sparse_reset_epoch")
        if pending_sparse_reset_epoch is not None:
            if self.is_main_process:
                logging.info(
                    "Resume state was saved before epoch-end sparse reset; "
                    f"applying pending sparse reset for epoch "
                    f"{int(pending_sparse_reset_epoch)} before continuing.")
            self._apply_sparse_reinit(int(pending_sparse_reset_epoch))
        self.resume_state_path = state_path
        if self.is_main_process:
            logging.info(
                "Loaded training state: "
                f"path={state_path}, "
                f"completed_epoch={self.resume_completed_epoch}, "
                f"next_epoch={self.resume_next_epoch}, "
                f"global_step={self.resume_global_step}, "
                f"total_schedule_steps={self.total_schedule_steps}, "
                f"phase={state.get('phase')}")
        return state_path

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``feature_stats.json`` (copied when ``--dense_stats_path`` is set):
          dense normalization statistics needed by validation / inference.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          or ``feature_stats.json`` is copied into ``ckpt_dir``, the
          corresponding config field is rewritten to the bare filename so
          that ``infer.py`` resolves it against ``ckpt_dir`` rather than the
          original path on the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        dense_stats_copied = False
        dense_stats_path = None
        if self.train_config:
            dense_stats_path = self.train_config.get('dense_stats_path')
        if dense_stats_path and os.path.exists(dense_stats_path):
            shutil.copy2(dense_stats_path, ckpt_dir)
            dense_stats_copied = True

        sparse_freq_copied = False
        if self.sparse_freq_state_path and os.path.exists(self.sparse_freq_state_path):
            shutil.copy2(self.sparse_freq_state_path, ckpt_dir)
            sparse_freq_copied = True

        sparse_policy_copied = False
        if self.sparse_policy_path and os.path.exists(self.sparse_policy_path):
            shutil.copy2(self.sparse_policy_path, ckpt_dir)
            sparse_policy_copied = True

        feature_semantics_copied = False
        feature_semantics_path = None
        if self.train_config:
            feature_semantics_path = self.train_config.get('feature_semantics_config')
        if feature_semantics_path and os.path.exists(feature_semantics_path):
            shutil.copy2(feature_semantics_path, ckpt_dir)
            feature_semantics_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if (
                ns_groups_copied
                or dense_stats_copied
                or sparse_freq_copied
                or sparse_policy_copied
                or feature_semantics_copied
            ):
                cfg_to_dump = dict(self.train_config)
            if ns_groups_copied:
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            if dense_stats_copied:
                cfg_to_dump['dense_stats_path'] = os.path.basename(
                    dense_stats_path)
            if sparse_freq_copied:
                cfg_to_dump['sparse_freq_state_path'] = os.path.basename(
                    self.sparse_freq_state_path)
            if sparse_policy_copied:
                cfg_to_dump['sparse_policy_path'] = os.path.basename(
                    self.sparse_policy_path)
            if feature_semantics_copied:
                cfg_to_dump['feature_semantics_config'] = os.path.basename(
                    feature_semantics_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
        completed_epoch: Optional[int] = None,
        val_auc: Optional[float] = None,
        val_logloss: Optional[float] = None,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            with self._ema_weights_context():
                torch.save(
                    self.model_for_optim.state_dict(),
                    os.path.join(ckpt_dir, "model.pt"),
                )
        self._write_sidecar_files(ckpt_dir)
        if completed_epoch is not None:
            self._save_training_state_file(
                os.path.join(ckpt_dir, CHECKPOINT_TRAINING_STATE_NAME),
                completed_epoch=int(completed_epoch),
                global_step=global_step,
                phase="checkpoint",
                pending_sparse_reset_epoch=(
                    self._pending_sparse_reset_for_checkpoint(completed_epoch)
                ),
                val_auc=val_auc,
                val_logloss=val_logloss,
            )
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self, keep_dir: Optional[str] = None) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        keep_dir_abs = os.path.abspath(keep_dir) if keep_dir else None
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            if keep_dir_abs and os.path.abspath(old_dir) == keep_dir_abs:
                continue
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            elif isinstance(v, dict):
                device_batch[k] = {
                    sub_k: (
                        sub_v.to(self.device, non_blocking=True)
                        if isinstance(sub_v, torch.Tensor) else sub_v
                    )
                    for sub_k, sub_v in v.items()
                }
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
        completed_epoch: Optional[int] = None,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model_for_optim, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        with self._ema_weights_context():
            self.early_stopping(val_auc, self.model_for_optim, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step,
                is_best=True,
                skip_model_file=True,
                completed_epoch=completed_epoch,
                val_auc=val_auc,
                val_logloss=val_logloss,
            )

    def _save_last_epoch_best_checkpoint(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
        completed_epoch: int,
    ) -> None:
        """Persist the latest completed epoch as the exported best_model."""
        ckpt_dir = self._save_step_checkpoint(
            total_step,
            is_best=True,
            completed_epoch=completed_epoch,
            val_auc=val_auc,
            val_logloss=val_logloss,
        )
        self._remove_old_best_dirs(keep_dir=ckpt_dir)
        self.early_stopping.checkpoint_path = os.path.join(ckpt_dir, "model.pt")
        self.early_stopping.best_score = val_auc
        self.early_stopping.best_saved_score = val_auc
        self.early_stopping.best_extra_metrics = {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        }
        logging.info(
            f"Saved last-epoch best_model checkpoint: step={total_step}, "
            f"val_auc={val_auc}, val_logloss={val_logloss}")

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        if self.is_main_process:
            print("Start training (PCVRHyFormer)")
        self.model.train()
        if self.forward_model is not self.model:
            self.forward_model.train()
        total_step = int(self.resume_global_step)
        start_epoch = max(1, int(self.resume_next_epoch))
        if start_epoch > self.num_epochs:
            if self.is_main_process:
                logging.info(
                    f"Resume state has already completed epoch "
                    f"{start_epoch - 1}; num_epochs={self.num_epochs}, "
                    "nothing left to train.")
            return
        planned_steps_per_epoch = self._train_steps_per_epoch()
        if self.resume_state_path is None:
            schedule_epochs = (
                self.dense_lr_decay_epochs
                if self.dense_lr_decay_epochs > 0.0
                else float(self.num_epochs)
            )
            self.total_schedule_steps = max(
                1, int(math.ceil(planned_steps_per_epoch * schedule_epochs)))
        if self.is_main_process:
            logging.info(
                f"LR schedule horizon: planned_steps_per_epoch="
                f"{planned_steps_per_epoch}, total_schedule_steps="
                f"{self.total_schedule_steps}, start_epoch={start_epoch}, "
                f"start_global_step={total_step}")

        for epoch in range(start_epoch, self.num_epochs + 1):
            epoch_start = time.time()
            train_steps = (
                planned_steps_per_epoch
                if epoch == start_epoch
                else self._train_steps_per_epoch()
            )
            train_iter = self._equalized_train_iter(train_steps)
            use_tqdm = self._use_tqdm()
            if use_tqdm:
                train_iter = tqdm(train_iter, total=train_steps,
                                  dynamic_ncols=True,
                                  miniters=self.progress_update_every,
                                  mininterval=self.progress_min_interval)
            loss_sum = 0.0
            step_count = 0
            last_progress_log_time = epoch_start
            epoch_val_auc: Optional[float] = None
            epoch_val_logloss: Optional[float] = None

            for step, batch in train_iter:
                next_step = total_step + 1
                lr_state = self._apply_lr(next_step)
                loss = self._train_step(batch, global_step=next_step)
                total_step += 1
                step_count += 1
                loss_sum += loss

                if self.writer:
                    self.writer.add_scalar('Loss/train', loss, total_step)
                    self.writer.add_scalar(
                        'LR/dense', lr_state['dense_lr'], total_step)
                    if self.sparse_optimizer is not None:
                        self.writer.add_scalar(
                            'LR/sparse', lr_state['sparse_lr'], total_step)

                if self.is_main_process and use_tqdm:
                    if self._should_refresh_progress(step_count, train_steps):
                        postfix = {"loss": f"{loss:.4f}"}
                        if self.warmup_steps > 0 and lr_state['dense_warmup'] < 1.0:
                            postfix["d_warm"] = f"{lr_state['dense_warmup']:.3f}"
                        if (self.sparse_warmup_steps > 0
                                and lr_state['sparse_warmup'] < 1.0):
                            postfix["s_warm"] = f"{lr_state['sparse_warmup']:.3f}"
                        train_iter.set_postfix(postfix, refresh=False)
                elif self._should_log_progress(
                    step_count, train_steps, last_progress_log_time):
                    elapsed = time.time() - epoch_start
                    logging.info(
                        "Epoch %d train progress: step=%d/%d, "
                        "global_step=%d, loss=%.6f, dense_lr=%.6g, "
                        "sparse_lr=%.6g, elapsed_sec=%.1f",
                        epoch,
                        step_count,
                        train_steps,
                        total_step,
                        loss,
                        lr_state['dense_lr'],
                        lr_state['sparse_lr'],
                        elapsed,
                    )
                    last_progress_log_time = time.time()

                # Step-level validation is disabled in DDP mode to avoid
                # interrupting other ranks mid-epoch.
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    val_auc, val_logloss = self.evaluate(
                        epoch=epoch, global_step=total_step)
                    self.model.train()
                    if self.forward_model is not self.model:
                        self.forward_model.train()
                    torch.cuda.empty_cache()

                    logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

                    if self.writer:
                        self.writer.add_scalar('AUC/valid', val_auc, total_step)
                        self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                    if self.best_checkpoint_mode == 'auc':
                        self._handle_validation_result(
                            total_step, val_auc, val_logloss)

                        if self.early_stopping.early_stop:
                            logging.info(f"Early stopping at step {total_step}")
                            return

            avg_loss = self._global_epoch_loss(loss_sum, step_count)
            if self.is_main_process and self.train_log_mode == 'debug':
                logging.info(f"Epoch {epoch}, Average Loss: {avg_loss}")

            self._barrier()
            if self.is_main_process:
                val_auc, val_logloss = self.evaluate(
                    epoch=epoch, global_step=total_step)
                epoch_val_auc = float(val_auc)
                epoch_val_logloss = float(val_logloss)
                self.model.train()
                if self.forward_model is not self.model:
                    self.forward_model.train()
                torch.cuda.empty_cache()

                if self.train_log_mode == 'debug':
                    logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

                if self.writer:
                    self.writer.add_scalar('AUC/valid', val_auc, total_step)
                    self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                if self.best_checkpoint_mode == 'auc':
                    self._handle_validation_result(
                        total_step,
                        val_auc,
                        val_logloss,
                        completed_epoch=epoch,
                    )
                else:
                    self._save_last_epoch_best_checkpoint(
                        total_step,
                        val_auc,
                        val_logloss,
                        completed_epoch=epoch,
                    )
                if self.train_log_mode == 'compact':
                    best_auc = self.early_stopping.best_score
                    best_auc_str = "nan" if best_auc is None else f"{best_auc:.6f}"
                    logging.info(
                        f"epoch={epoch} steps={step_count} "
                        f"train_loss={avg_loss:.6f} "
                        f"val_auc={val_auc:.6f} "
                        f"val_logloss={val_logloss:.6f} "
                        f"best_auc={best_auc_str} "
                        f"dense_lr={lr_state['dense_lr']:.6g} "
                        f"sparse_lr={lr_state['sparse_lr']:.6g} "
                        f"time_sec={time.time() - epoch_start:.1f}")
            self._sync_early_stop()
            self._barrier()

            if self.early_stopping.early_stop:
                if self.is_main_process:
                    self._save_latest_training_state(
                        completed_epoch=epoch,
                        global_step=total_step,
                        val_auc=epoch_val_auc,
                        val_logloss=epoch_val_logloss,
                    )
                    logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, apply the selected sparse reset
            # policy. ``table_reset`` preserves the original vocab-level cold
            # restart. ``row_reset`` keeps high-frequency rows and only resets
            # low-frequency rows from the auto-built frequency state.
            self._apply_sparse_reinit(epoch)
            if self.is_main_process:
                self._save_latest_training_state(
                    completed_epoch=epoch,
                    global_step=total_step,
                    val_auc=epoch_val_auc,
                    val_logloss=epoch_val_logloss,
                )

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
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
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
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

    def _train_step(
        self,
        batch: Dict[str, Any],
        global_step: Optional[int] = None,
    ) -> float:
        """Run a single training step and return the scalar loss value."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        model_input = self._make_model_input(device_batch)
        capture_erank = (
            self.is_main_process
            and self.erank_log_every > 0
            and global_step is not None
            and global_step % self.erank_log_every == 0
        )
        self._set_erank_capture(capture_erank)
        with self._autocast_context():
            logits = self.forward_model(model_input)  # (B, 1)
            logits = logits.squeeze(-1)  # (B,)

            if self.loss_type == 'focal':
                per_sample_loss = sigmoid_focal_loss(
                    logits, label, alpha=self.focal_alpha, gamma=self.focal_gamma,
                    reduction='none')
            else:
                per_sample_loss = F.binary_cross_entropy_with_logits(
                    logits, label, reduction='none')
        per_sample_loss = per_sample_loss.float()
        local_loss_sum = per_sample_loss.sum()
        local_count = torch.tensor(
            [label.numel()], dtype=torch.float32, device=self.device)
        if self.distributed and dist.is_available() and dist.is_initialized():
            global_count = local_count.clone()
            global_loss_sum = local_loss_sum.detach().clone()
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_loss_sum, op=dist.ReduceOp.SUM)
            loss = local_loss_sum * self.world_size / global_count.clamp(min=1.0)
            loss_to_log = global_loss_sum / global_count.clamp(min=1.0)
        else:
            loss = local_loss_sum / local_count.clamp(min=1.0)
            loss_to_log = loss.detach()
        loss_value = loss_to_log.item()
        if capture_erank:
            self._write_erank_stats(
                self._pop_erank_stats(),
                global_step=global_step,
                phase='train',
            )
        if not math.isfinite(loss_value):
            with torch.no_grad():
                max_abs_logits = (
                    logits.detach().abs().max().item()
                    if logits.numel() > 0 else 0.0
                )
                dense_feats = device_batch.get('user_dense_feats')
                if dense_feats is not None and dense_feats.numel() > 0:
                    finite_dense = torch.isfinite(dense_feats)
                    max_abs_dense = (
                        dense_feats[finite_dense].abs().max().item()
                        if finite_dense.any() else float('nan')
                    )
                    dense_finite_ratio = finite_dense.float().mean().item()
                else:
                    max_abs_dense = 0.0
                    dense_finite_ratio = 1.0
            raise FloatingPointError(
                "Non-finite training loss detected before optimizer step: "
                f"loss={loss_value}, max_abs_logits={max_abs_logits}, "
                f"max_abs_user_dense={max_abs_dense}, "
                f"user_dense_finite_ratio={dense_finite_ratio}. "
                "If this appears only with --amp_dtype fp16, raw dense "
                "feature scale is the first thing to check.")
        self.scaler.scale(loss).backward()
        if self.use_amp:
            self.scaler.unscale_(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.unscale_(self.sparse_optimizer)
        # foreach=False inside _clip_gradients avoids a PyTorch _foreach_norm
        # CUDA kernel bug observed with certain tensor shapes in this project.
        self._clip_gradients()

        old_amp_scale = self.scaler.get_scale() if self.use_amp else None
        self.scaler.step(self.dense_optimizer)
        if self.sparse_optimizer is not None:
            self.scaler.step(self.sparse_optimizer)
            self._clip_sparse_rows_by_frequency()
        self.scaler.update()
        if (not self.use_amp) or self.scaler.get_scale() >= old_amp_scale:
            self._update_ema()

        return loss_value

    @staticmethod
    def _bucket_binary_metrics(
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute binary metrics for one validation slice."""
        valid_mask = ~torch.isnan(logits)
        logits = logits[valid_mask]
        labels = labels[valid_mask].long()
        if logits.numel() == 0:
            return {
                'count': 0.0,
                'auc': float('nan'),
                'logloss': float('nan'),
                'pos_rate': float('nan'),
                'avg_pred': float('nan'),
            }

        probs = torch.sigmoid(logits).numpy()
        labels_np = labels.numpy()
        if len(np.unique(labels_np)) < 2:
            auc = float('nan')
        else:
            auc = float(roc_auc_score(labels_np, probs))
        logloss = F.binary_cross_entropy_with_logits(
            logits, labels.float()).item()

        return {
            'count': float(logits.numel()),
            'auc': auc,
            'logloss': float(logloss),
            'pos_rate': float(labels.float().mean().item()),
            'avg_pred': float(np.mean(probs)),
        }

    def _dense_missing_bucket_masks(
        self,
        dense_missing_rate: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Bucket samples by the fraction of missing user-dense values."""
        return {
            'missing_0': dense_missing_rate <= 0.0,
            'missing_0_25': (dense_missing_rate > 0.0)
                            & (dense_missing_rate <= 0.25),
            'missing_25_50': (dense_missing_rate > 0.25)
                             & (dense_missing_rate <= 0.50),
            'missing_50_75': (dense_missing_rate > 0.50)
                             & (dense_missing_rate <= 0.75),
            'missing_75_100': dense_missing_rate > 0.75,
        }

    def _compute_dense_missing_bucket_metrics(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        dense_missing_rate: torch.Tensor,
    ) -> Dict[str, Dict[str, float]]:
        """Compute validation metrics split by user-dense missing-rate bins."""
        metrics: Dict[str, Dict[str, float]] = {}
        for bucket_name, bucket_mask in self._dense_missing_bucket_masks(
            dense_missing_rate
        ).items():
            if not bool(bucket_mask.any()):
                continue
            bucket_metrics = self._bucket_binary_metrics(
                logits[bucket_mask], labels[bucket_mask])
            bucket_metrics['missing_rate'] = float(
                dense_missing_rate[bucket_mask].mean().item())
            metrics[bucket_name] = bucket_metrics
        return metrics

    def _log_dense_missing_bucket_metrics(
        self,
        metrics: Dict[str, Dict[str, float]],
        global_step: Optional[int],
    ) -> None:
        """Write dense-missing validation buckets to logs and TensorBoard."""
        if self.train_log_mode == 'compact':
            return
        if not metrics:
            return

        lines = ["Validation dense-missing buckets:"]
        for bucket_name, bucket_metrics in metrics.items():
            count = int(bucket_metrics['count'])
            auc = bucket_metrics['auc']
            logloss = bucket_metrics['logloss']
            pos_rate = bucket_metrics['pos_rate']
            avg_pred = bucket_metrics['avg_pred']
            missing_rate = bucket_metrics['missing_rate']
            auc_str = "nan" if np.isnan(auc) else f"{auc:.6f}"
            logloss_str = "nan" if np.isnan(logloss) else f"{logloss:.6f}"
            lines.append(
                f"  {bucket_name}: count={count}, "
                f"missing_rate={missing_rate:.4f}, pos_rate={pos_rate:.4f}, "
                f"avg_pred={avg_pred:.4f}, AUC={auc_str}, "
                f"LogLoss={logloss_str}")

            if self.writer is not None and global_step is not None:
                tag_prefix = f"valid_dense_missing/{bucket_name}"
                for metric_name in [
                    'count', 'missing_rate', 'pos_rate', 'avg_pred',
                    'auc', 'logloss',
                ]:
                    value = bucket_metrics[metric_name]
                    if np.isfinite(value):
                        self.writer.add_scalar(
                            f"{metric_name}/{tag_prefix}",
                            value,
                            global_step,
                        )
        logging.info("\n".join(lines))

    def evaluate(
        self,
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
    ) -> Tuple[float, float]:
        if not self.is_main_process:
            return 0.0, float('inf')
        with self._ema_weights_context():
            return self._evaluate_impl(epoch=epoch, global_step=global_step)

    def _evaluate_impl(
        self,
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
    ) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        self.model_for_optim.eval()
        if not epoch:
            epoch = -1

        valid_iter = enumerate(self.valid_loader)
        if self._use_tqdm():
            valid_iter = tqdm(
                valid_iter,
                total=len(self.valid_loader),
                dynamic_ncols=True,
                miniters=self.progress_update_every,
                mininterval=self.progress_min_interval,
            )

        all_logits_list = []
        all_labels_list = []
        all_dense_missing_list = []
        valid_erank_accum: Dict[str, Dict[str, List[float]]] = {}

        with torch.no_grad():
            for step, batch in valid_iter:
                capture_erank = (
                    self.is_main_process
                    and self.erank_log_valid_batches > 0
                    and global_step is not None
                    and step < self.erank_log_valid_batches
                )
                self._set_erank_capture(capture_erank)
                logits, labels = self._evaluate_step(batch)
                if capture_erank:
                    self._accumulate_erank_stats(
                        valid_erank_accum,
                        self._pop_erank_stats(),
                    )
                all_logits_list.append(logits.detach().cpu())
                all_labels_list.append(labels.detach().cpu())
                dense_mask = batch.get('user_dense_valid_mask')
                if (
                    isinstance(dense_mask, torch.Tensor)
                    and dense_mask.ndim == 2
                    and dense_mask.shape[1] > 0
                ):
                    dense_missing_rate = 1.0 - dense_mask.float().mean(dim=1)
                    all_dense_missing_list.append(
                        dense_missing_rate.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()
        if all_dense_missing_list:
            all_dense_missing = torch.cat(all_dense_missing_list, dim=0)
            if all_dense_missing.shape[0] == all_logits.shape[0]:
                dense_bucket_metrics = self._compute_dense_missing_bucket_metrics(
                    all_logits, all_labels, all_dense_missing)
                self._log_dense_missing_bucket_metrics(
                    dense_bucket_metrics, global_step)
            else:
                logging.warning(
                    "Skipping dense-missing validation buckets because "
                    f"collected {all_dense_missing.shape[0]} mask rows for "
                    f"{all_logits.shape[0]} predictions")
        if valid_erank_accum:
            self._write_erank_stats(
                self._mean_erank_stats(valid_erank_accum),
                global_step=global_step,
                phase='valid',
            )

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        return auc, logloss

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        with self._autocast_context():
            logits, _ = self.model_for_optim.predict(model_input)  # (B, 1), (B, D)
        logits = logits.squeeze(-1)  # (B,)

        return logits, label
