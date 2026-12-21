"""Benchmark data and training-prior graph construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


@dataclass(slots=True)
class DatasetBundle:
    genes: np.ndarray
    expression: torch.Tensor
    gene_activity: torch.Tensor | None
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def build_training_prior(
    train_edges: np.ndarray,
    n_genes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the normalized directed prior graph from training positives only."""

    positives = train_edges[train_edges[:, 2] == 1, :2].astype(np.int64)
    if positives.shape[0] == 0:
        raise ValueError("Training data contains no positive TF-target edges.")
    adjacency = sp.coo_matrix(
        (np.ones(positives.shape[0], dtype=np.float32), (positives[:, 0], positives[:, 1])),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    )
    # Matches the historical implementation: A+I followed by symmetric
    # degree normalization. GATv2 also adds internal computational self-loops.
    with_loops = adjacency + sp.eye(n_genes, dtype=np.float32)
    row_sum = np.asarray(with_loops.sum(1)).reshape(-1)
    inverse_sqrt = np.zeros_like(row_sum, dtype=np.float64)
    np.power(row_sum, -0.5, out=inverse_sqrt, where=row_sum > 0)
    degree = sp.diags(inverse_sqrt)
    normalized = with_loops.dot(degree).transpose().dot(degree).tocoo()
    edge_index = torch.from_numpy(
        np.vstack([normalized.row, normalized.col]).astype(np.int64)
    )
    edge_weight = torch.from_numpy(normalized.data.astype(np.float32))
    return edge_index, edge_weight
