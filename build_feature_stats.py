"""Build user dense feature statistics from train parquet files.

The output is consumed by
``PCVRParquetDataset(dense_norm_type='robust_zscore')``.  By default this
script mirrors the training split used by ``get_pcvr_data``.  In ``time_tail``
mode it applies the same sample-level timestamp cutoff inside mixed Parquet
Row Groups, so stats are built only from training rows.
"""

import argparse
import json
import math
import os
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_split import (
    make_split_row_filter,
    row_filter_mask_from_batch,
    split_row_groups,
)


def _load_user_dense_schema(schema_path: str) -> List[List[int]]:
    with open(schema_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    return raw.get('user_dense', [])


def _select_train_row_groups(
    data_dir: str,
    valid_ratio: float,
    train_ratio: float,
    split_strategy: str,
    split_time_col: str,
    max_row_groups: Optional[int] = None,
) -> Tuple[List[Tuple[str, int]], Optional[Dict[str, object]], Dict[str, object]]:
    train_rgs, _valid_rgs, split_summary = split_row_groups(
        data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
    )
    if max_row_groups is not None:
        train_rgs = train_rgs[:max_row_groups]
    row_filter = make_split_row_filter(split_summary, 'train')
    return [(f, rg) for f, rg, _ in train_rgs], row_filter, dict(split_summary)


def _iter_selected_batches(
    row_groups: List[Tuple[str, int]],
    batch_size: int,
    row_filter: Optional[Dict[str, object]] = None,
) -> Iterator[Tuple[str, int, object]]:
    for file_path, rg_idx in row_groups:
        pf = pq.ParquetFile(file_path)
        for batch in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx]):
            if row_filter:
                mask = row_filter_mask_from_batch(batch, row_filter)
                if mask is not None:
                    keep = int(mask.sum())
                    if keep <= 0:
                        continue
                    if keep < batch.num_rows:
                        batch = batch.filter(pa.array(mask))
            yield file_path, rg_idx, batch


def _collect_float_matrix(col, dim: int) -> np.ndarray:
    offsets = col.offsets.to_numpy().astype(np.int64, copy=False)
    values = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
    rows = len(offsets) - 1
    mat = np.full((rows, dim), np.nan, dtype=np.float32)
    if rows <= 0 or dim <= 0 or values.size == 0:
        return mat

    raw_lengths = np.maximum(offsets[1:rows + 1] - offsets[:rows], 0)
    use_lengths = np.minimum(raw_lengths, int(dim)).astype(np.int64, copy=False)
    total = int(use_lengths.sum())
    if total <= 0:
        return mat

    row_idx = np.repeat(np.arange(rows, dtype=np.int64), use_lengths)
    row_offsets = np.cumsum(use_lengths, dtype=np.int64) - use_lengths
    col_idx = np.arange(total, dtype=np.int64) - np.repeat(row_offsets, use_lengths)
    src_idx = np.repeat(offsets[:rows], use_lengths) + col_idx
    raw_values = values[src_idx]
    finite = np.isfinite(raw_values)
    if finite.any():
        mat[row_idx[finite], col_idx[finite]] = raw_values[finite]
    return mat


def _finite_percentile_per_dim(
    mat: np.ndarray,
    q: float,
    default: float,
) -> List[float]:
    out: List[float] = []
    for i in range(mat.shape[1]):
        col = mat[:, i]
        col = col[np.isfinite(col)]
        if col.size:
            out.append(float(np.percentile(col, q)))
        else:
            out.append(float(default))
    return out


def _finite_mean_std_per_dim(mat: np.ndarray) -> Tuple[List[float], List[float]]:
    means: List[float] = []
    stds: List[float] = []
    for i in range(mat.shape[1]):
        col = mat[:, i]
        col = col[np.isfinite(col)]
        if col.size:
            mean = float(col.mean())
            std = float(col.std(ddof=0)) if col.size > 1 else 1.0
            if not math.isfinite(std) or std < 1e-6:
                std = 1.0
            means.append(mean)
            stds.append(std)
        else:
            means.append(0.0)
            stds.append(1.0)
    return means, stds


def build_stats(
    data_dir: str,
    schema_path: str,
    batch_size: int,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    split_strategy: str = 'time_tail',
    split_time_col: str = 'timestamp',
    max_row_groups: Optional[int] = None,
) -> Dict[str, object]:
    user_dense_cols = _load_user_dense_schema(schema_path)
    selected_row_groups, row_filter, split_summary = _select_train_row_groups(
        data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
        split_time_col=split_time_col,
        max_row_groups=max_row_groups,
    )
    values_by_fid: Dict[int, List[np.ndarray]] = {
        int(fid): [] for fid, _ in user_dense_cols
    }
    total_rows = 0

    for _, _, batch in _iter_selected_batches(
        selected_row_groups,
        batch_size=batch_size,
        row_filter=row_filter,
    ):
        names = set(batch.schema.names)
        total_rows += batch.num_rows
        for fid, dim in user_dense_cols:
            col_name = f'user_dense_feats_{fid}'
            if col_name not in names:
                continue
            mat = _collect_float_matrix(
                batch.column(batch.schema.get_field_index(col_name)),
                int(dim),
            )
            if np.isfinite(mat).any():
                values_by_fid[int(fid)].append(mat)

    out: Dict[str, object] = {
        'metadata': {
            'source': os.path.abspath(data_dir),
            'schema_path': os.path.abspath(schema_path),
            'rows': int(total_rows),
            'row_groups': len(selected_row_groups),
            'valid_ratio': float(valid_ratio),
            'train_ratio': float(train_ratio),
            'split_strategy': str(split_strategy),
            'split_time_col': str(split_time_col),
            'split_summary': split_summary,
        },
        'user_dense': {},
    }
    user_dense_out = out['user_dense']
    assert isinstance(user_dense_out, dict)

    for fid, dim in user_dense_cols:
        fid = int(fid)
        if values_by_fid[fid]:
            mat = np.concatenate(values_by_fid[fid], axis=0).astype(np.float64)
            finite_count = int(np.isfinite(mat).sum())
            means, stds = _finite_mean_std_per_dim(mat)
            stat = {
                'p1': _finite_percentile_per_dim(mat, 1, 0.0),
                'p50': _finite_percentile_per_dim(mat, 50, 0.0),
                'p99': _finite_percentile_per_dim(mat, 99, 0.0),
                'mean': means,
                'std': stds,
                'valid_rate': float(finite_count / max(total_rows * int(dim), 1)),
                'count': finite_count,
                'dim': int(dim),
            }
        else:
            stat = {
                'p1': [0.0] * int(dim),
                'p50': [0.0] * int(dim),
                'p99': [0.0] * int(dim),
                'mean': [0.0] * int(dim),
                'std': [1.0] * int(dim),
                'valid_rate': 0.0,
                'count': 0,
                'dim': int(dim),
            }
        user_dense_out[str(fid)] = stat
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Build user dense feature stats')
    parser.add_argument('--train_data', required=True,
                        help='Training parquet file or directory')
    parser.add_argument('--schema_path', required=True, help='schema.json path')
    parser.add_argument('--output', required=True,
                        help='feature_stats.json output path')
    parser.add_argument('--batch_size', type=int, default=8192)
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Validation ratio used by train.py')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Training subsample ratio used by train.py')
    parser.add_argument('--split_strategy', type=str, default='time_tail',
                        choices=['row_group_tail', 'time_tail'],
                        help='Split strategy used by train.py')
    parser.add_argument('--split_time_col', type=str, default='timestamp',
                        help='Timestamp column used by --split_strategy time_tail')
    parser.add_argument('--max_row_groups', type=int, default=None,
                        help='Only scan the first N selected train Row Groups')
    args = parser.parse_args()

    stats = build_stats(
        data_dir=args.train_data,
        schema_path=args.schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        split_strategy=args.split_strategy,
        split_time_col=args.split_time_col,
        max_row_groups=args.max_row_groups,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote feature stats to {args.output}")


if __name__ == '__main__':
    main()
