"""Seed handling and batched candidate scoring for SPARK-GRN."""

from __future__ import annotations

import random

import numpy as np
import torch

from .data import DatasetBundle
from .model import SPARKGRN


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def score_candidate_edges(
    model: SPARKGRN,
    bundle: DatasetBundle,
    pairs: np.ndarray,
    device: str | torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    device = torch.device(device)
    expression = bundle.expression.to(device)
    gene_activity = (
        bundle.gene_activity.to(device) if bundle.gene_activity is not None else None
    )
    features, _ = model.encode_genes(
        expression,
        bundle.edge_index.to(device),
        bundle.edge_weight.to(device),
        gene_activity,
    )
    probabilities: list[torch.Tensor] = []
    pair_tensor = torch.as_tensor(pairs, dtype=torch.long)
    for start in range(0, pair_tensor.shape[0], batch_size):
        batch = pair_tensor[start : start + batch_size].to(device)
        probabilities.append(torch.sigmoid(model.score_pairs(features, batch)).cpu())
    return torch.cat(probabilities).numpy()
