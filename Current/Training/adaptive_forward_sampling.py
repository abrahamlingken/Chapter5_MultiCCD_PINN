"""Residual-adaptive collocation sampling helpers for Chapter 5 forward PINNs."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from scipy.stats import qmc


def _next_power_of_two(value: int) -> int:
    """Return the smallest power of two that is at least ``value``."""
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _summary_stats(values: np.ndarray) -> dict[str, float]:
    """Return compact JSON-friendly statistics for positive residual scores."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "q50": 0.0,
            "q90": 0.0,
            "q95": 0.0,
            "q99": 0.0,
            "max": 0.0,
            "min": 0.0,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q50": float(np.quantile(values, 0.50)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "q99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
    }


@contextmanager
def _frozen_model_parameters(model: torch.nn.Module):
    """Temporarily freeze parameters while retaining input gradients."""
    training_state = bool(model.training)
    requires_grad_flags = [bool(param.requires_grad) for param in model.parameters()]
    try:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        yield
    finally:
        for param, requires_grad in zip(model.parameters(), requires_grad_flags):
            param.requires_grad_(requires_grad)
        model.train(training_state)


def generate_candidate_points(
    *,
    n_candidates: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate a deterministic 5D Sobol candidate pool in ``(x,y,z,theta,phi)``."""
    n_candidates = int(n_candidates)
    if n_candidates <= 0:
        return torch.empty((0, 5), dtype=torch.float32, device=device)

    sampler = qmc.Sobol(d=5, scramble=True, seed=int(seed))
    # Sobol balance is strongest for powers of two; generate that many and slice
    # so non-power-of-two experiment settings do not trigger SciPy warnings.
    n_draw = _next_power_of_two(n_candidates)
    points = sampler.random_base2(m=int(np.log2(n_draw)))[:n_candidates]
    coords = np.empty((n_candidates, 5), dtype=np.float64)
    coords[:, :3] = points[:, :3]
    coords[:, 3] = np.pi * points[:, 3]
    coords[:, 4] = 2.0 * np.pi * points[:, 4]
    return torch.tensor(coords, dtype=torch.float32, device=device)


def score_points_by_residual(
    *,
    model: torch.nn.Module,
    physics,
    points: torch.Tensor,
    score_chunk_size: int,
) -> torch.Tensor:
    """Score candidate points by absolute scaled RTE residual."""
    n_points = int(points.shape[0])
    if n_points <= 0:
        return torch.empty((0,), dtype=torch.float32, device=points.device)

    chunk_size = max(1, int(score_chunk_size))
    score_chunks: list[torch.Tensor] = []
    with _frozen_model_parameters(model):
        for start in range(0, n_points, chunk_size):
            end = min(start + chunk_size, n_points)
            chunk = points[start:end].detach().clone().requires_grad_(True)
            residual = physics.compute_res_thermal(
                model,
                chunk,
                scaled_residual=True,
            )
            score_chunks.append(torch.abs(residual.detach()).reshape(-1))
            del chunk, residual
    if points.device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(score_chunks, dim=0)


def select_adaptive_points(
    *,
    candidates: torch.Tensor,
    scores: torch.Tensor,
    n_select: int,
    topk_fraction: float,
    seed: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Select a mixture of highest-residual and residual-weighted random points."""
    n_select = min(max(0, int(n_select)), int(candidates.shape[0]))
    if n_select <= 0:
        return candidates[:0], {
            "selected_count": 0,
            "selected_topk_count": 0,
            "selected_weighted_count": 0,
            "selected_score_stats": _summary_stats(np.empty((0,), dtype=np.float64)),
        }

    score_values = scores.detach().cpu().numpy().astype(np.float64).reshape(-1)
    topk_count = int(round(n_select * float(topk_fraction)))
    topk_count = max(0, min(n_select, topk_count))
    weighted_count = n_select - topk_count

    selected_indices: list[int] = []
    if topk_count > 0:
        top_indices = np.argpartition(-score_values, topk_count - 1)[:topk_count]
        top_indices = top_indices[np.argsort(-score_values[top_indices])]
        selected_indices.extend(int(item) for item in top_indices.tolist())

    if weighted_count > 0:
        selected_mask = np.zeros(score_values.shape[0], dtype=bool)
        if selected_indices:
            selected_mask[np.asarray(selected_indices, dtype=np.int64)] = True
        remaining_indices = np.flatnonzero(~selected_mask)
        rng = np.random.default_rng(int(seed))
        if remaining_indices.size <= weighted_count:
            weighted_indices = remaining_indices
        else:
            weights = score_values[remaining_indices].copy()
            weights = np.maximum(weights, 0.0)
            weight_sum = float(np.sum(weights))
            probabilities = None if weight_sum <= 0.0 else weights / weight_sum
            weighted_indices = rng.choice(
                remaining_indices,
                size=weighted_count,
                replace=False,
                p=probabilities,
            )
        selected_indices.extend(int(item) for item in weighted_indices.tolist())

    selected_indices_array = np.asarray(selected_indices[:n_select], dtype=np.int64)
    index_tensor = torch.as_tensor(selected_indices_array, dtype=torch.long, device=candidates.device)
    selected_points = candidates.index_select(0, index_tensor).detach()
    selected_scores = score_values[selected_indices_array] if selected_indices_array.size else np.empty((0,), dtype=np.float64)
    return selected_points, {
        "selected_count": int(selected_points.shape[0]),
        "selected_topk_count": int(topk_count),
        "selected_weighted_count": int(max(0, int(selected_points.shape[0]) - topk_count)),
        "selected_score_stats": _summary_stats(selected_scores),
    }


def blend_base_and_adaptive_points(
    *,
    base_points: torch.Tensor,
    adaptive_points: torch.Tensor,
    n_total: int,
    seed: int,
) -> torch.Tensor:
    """Blend fixed baseline points with adaptive points using deterministic shuffling."""
    n_total = int(n_total)
    n_adaptive = min(int(adaptive_points.shape[0]), n_total)
    n_base = n_total - n_adaptive
    rng = np.random.default_rng(int(seed))

    if n_base > 0:
        if int(base_points.shape[0]) < n_base:
            raise ValueError("base_points does not contain enough samples for the requested blend.")
        base_indices = rng.permutation(int(base_points.shape[0]))[:n_base]
        base_index_tensor = torch.as_tensor(base_indices, dtype=torch.long, device=base_points.device)
        retained_base = base_points.index_select(0, base_index_tensor).detach()
        pieces = [retained_base, adaptive_points[:n_adaptive].detach()]
    else:
        pieces = [adaptive_points[:n_adaptive].detach()]

    blended = torch.cat(pieces, dim=0)
    if int(blended.shape[0]) != n_total:
        raise RuntimeError(f"Adaptive blend produced {blended.shape[0]} samples; expected {n_total}.")
    order = rng.permutation(n_total)
    order_tensor = torch.as_tensor(order, dtype=torch.long, device=blended.device)
    return blended.index_select(0, order_tensor).detach()


def refresh_collocation_with_residual_adaptive_points(
    *,
    model: torch.nn.Module,
    physics,
    base_collocation: torch.Tensor,
    n_collocation: int,
    adaptive_fraction: float,
    candidate_count: int,
    topk_fraction: float,
    score_chunk_size: int,
    seed: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Build a refreshed collocation batch using residual-adaptive enrichment."""
    n_collocation = int(n_collocation)
    adaptive_count = int(round(n_collocation * float(adaptive_fraction)))
    adaptive_count = max(0, min(adaptive_count, n_collocation))
    candidate_count = max(int(candidate_count), adaptive_count)
    candidate_points = generate_candidate_points(
        n_candidates=candidate_count,
        seed=int(seed),
        device=base_collocation.device,
    )
    candidate_scores = score_points_by_residual(
        model=model,
        physics=physics,
        points=candidate_points,
        score_chunk_size=int(score_chunk_size),
    )
    selected_points, selection_summary = select_adaptive_points(
        candidates=candidate_points,
        scores=candidate_scores,
        n_select=adaptive_count,
        topk_fraction=float(topk_fraction),
        seed=int(seed) + 1,
    )
    refreshed = blend_base_and_adaptive_points(
        base_points=base_collocation,
        adaptive_points=selected_points,
        n_total=n_collocation,
        seed=int(seed) + 2,
    )
    score_values = candidate_scores.detach().cpu().numpy().astype(np.float64)
    summary = {
        "enabled": True,
        "seed": int(seed),
        "n_collocation": int(n_collocation),
        "adaptive_fraction": float(adaptive_fraction),
        "adaptive_count": int(adaptive_count),
        "base_count": int(n_collocation - adaptive_count),
        "candidate_count": int(candidate_count),
        "topk_fraction": float(topk_fraction),
        "score_chunk_size": int(score_chunk_size),
        "candidate_score_stats": _summary_stats(score_values),
        **selection_summary,
    }
    return refreshed, summary
