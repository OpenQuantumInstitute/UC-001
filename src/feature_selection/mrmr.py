"""Greedy feature selectors built on the relevance & redundancy matrices.

This module is **pure NumPy** -- it never re-estimates mutual
information. The MI quantities are computed once in
``mi_estimation`` and then reused by every selector here. That keeps
the cost of trying multiple scoring rules essentially free.

Three selectors are exposed:

- ``mrmr_select(method='mid')`` -- Peng et al. (2005) MID variant:
      score(f) = R(f) − (1/|S|) · Σ_{s ∈ S} D(f, s)
- ``mrmr_select(method='miq')`` -- Peng et al. (2005) MIQ variant:
      score(f) = R(f) / (ε + (1/|S|) · Σ_{s ∈ S} D(f, s))
- ``forward_joint_mi_select`` -- exact greedy on multivariate joint
      MI:  ``argmax_f I({S ∪ f} ; y)`` using the Ross (2014) estimator.
      Slow but it is the *non-approximated* benchmark mRMR targets.

All selectors return both the ranked indices and per-step diagnostic
information so the notebook can plot how the score evolves with K.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from feature_selection.mi_estimation import joint_mi_continuous_discrete


@dataclass
class SelectionResult:
    """Output of a greedy feature selector.

    Attributes:
        ranked_indices: Indices of selected features in the order they
            were picked. Length ``k``.
        step_scores: Score of the *winning* feature at each step.
            Interpretation depends on the selector:
            - mRMR-MID: relevance minus mean redundancy.
            - mRMR-MIQ: relevance divided by mean redundancy.
            - Joint-MI: joint MI ``I(S_k ; y)`` *after* adding the
              feature at step ``k``.
        relevance_at_pick: ``R[f_t]`` at the moment feature ``f_t`` was
            picked (handy to compare with ``step_scores``).
        method: Name of the scoring rule used.
    """

    ranked_indices: List[int] = field(default_factory=list)
    step_scores: List[float] = field(default_factory=list)
    relevance_at_pick: List[float] = field(default_factory=list)
    method: str = ""


# ---------------------------------------------------------------------------
# mRMR
# ---------------------------------------------------------------------------


def mrmr_select(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
    *,
    method: str = "mid",
    start_idx: Optional[int] = None,
    forbidden: Optional[Sequence[int]] = None,
    eps: float = 1e-12,
) -> SelectionResult:
    """Greedy mRMR feature ranking.

    Args:
        relevance: ``(n_features,)`` array, ``R[i] = MI(f_i ; y)``.
        redundancy: ``(n_features, n_features)`` matrix,
            ``D[i, j] = MI(f_i ; f_j)``. Should be symmetric with zero
            diagonal (see ``mi_estimation.redundancy_matrix``).
        k: Number of features to select. Must satisfy
            ``1 <= k <= n_features - |forbidden|``.
        method: ``"mid"`` for *difference* (Peng 2005, equation 4),
            ``"miq"`` for *quotient* (equation 5). MID is the
            mathematically cleaner score; MIQ tends to be more robust
            when relevance and redundancy live on very different
            scales.
        start_idx: If provided, force the first feature to be this
            index (e.g. an operationally mandatory sensor). Defaults to
            ``argmax(relevance)``.
        forbidden: Indices that may never be selected (e.g. broken
            sensors). They are excluded from both the candidate pool
            and the average redundancy denominator.
        eps: Numerical guard for MIQ's denominator.

    Returns:
        SelectionResult with ``ranked_indices`` of length ``k``.

    Raises:
        ValueError: For shape mismatches or invalid ``method`` / ``k``.
    """
    relevance = np.asarray(relevance, dtype=np.float64).ravel()
    redundancy = np.asarray(redundancy, dtype=np.float64)
    n = relevance.shape[0]

    if redundancy.shape != (n, n):
        raise ValueError(
            f"redundancy shape {redundancy.shape} does not match "
            f"relevance length {n}"
        )
    if method not in ("mid", "miq"):
        raise ValueError(f"method must be 'mid' or 'miq', got {method!r}")

    forbidden_set = set(forbidden) if forbidden is not None else set()
    if not 1 <= k <= n - len(forbidden_set):
        raise ValueError(
            f"k must be in [1, n_features - |forbidden|] = [1, {n - len(forbidden_set)}], "
            f"got {k}"
        )

    # ``candidate_mask[i]`` is True while feature i is still eligible.
    candidate_mask = np.ones(n, dtype=bool)
    for f in forbidden_set:
        candidate_mask[f] = False

    result = SelectionResult(method=f"mrmr_{method}")

    # ------- Step 0: pick the most relevant feature (or the user's pin). -------
    if start_idx is not None:
        if not 0 <= start_idx < n:
            raise ValueError(f"start_idx {start_idx} out of range [0, {n})")
        if start_idx in forbidden_set:
            raise ValueError(f"start_idx {start_idx} is in `forbidden`")
        first = int(start_idx)
    else:
        masked_R = np.where(candidate_mask, relevance, -np.inf)
        first = int(np.argmax(masked_R))

    result.ranked_indices.append(first)
    result.step_scores.append(float(relevance[first]))
    result.relevance_at_pick.append(float(relevance[first]))
    candidate_mask[first] = False

    # ``sum_redundancy[i]`` accumulates Σ_{s ∈ S} D[i, s] for i not in S.
    sum_redundancy = np.zeros(n, dtype=np.float64)
    sum_redundancy += redundancy[:, first]

    # ------- Steps 1..k-1: greedy mRMR. -------
    for step in range(1, k):
        size_S = len(result.ranked_indices)
        mean_redundancy = sum_redundancy / size_S

        if method == "mid":
            score = relevance - mean_redundancy
        else:
            score = relevance / (eps + mean_redundancy)

        score = np.where(candidate_mask, score, -np.inf)
        winner = int(np.argmax(score))

        result.ranked_indices.append(winner)
        result.step_scores.append(float(score[winner]))
        result.relevance_at_pick.append(float(relevance[winner]))

        candidate_mask[winner] = False
        sum_redundancy += redundancy[:, winner]

    return result


# ---------------------------------------------------------------------------
# Joint-MI greedy
# ---------------------------------------------------------------------------


def forward_joint_mi_select(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    *,
    relevance: Optional[np.ndarray] = None,
    n_neighbors: int = 3,
    start_idx: Optional[int] = None,
    forbidden: Optional[Sequence[int]] = None,
    verbose: bool = False,
) -> SelectionResult:
    """Greedy forward selection that maximises ``I(S ∪ {f} ; y)``.

    Unlike mRMR, this *re-estimates the full joint MI* at every step,
    so it captures multi-way interactions that pairwise mRMR misses.
    Cost is ``O(k · (n_features) · joint_mi_cost)``, which on our
    problem (113 sensors, 565 samples) is reasonable up to ``k ≈ 10``.

    Args:
        X: ``(n_samples, n_features)`` continuous features.
        y: ``(n_samples,)`` discrete labels.
        k: Number of features to select.
        relevance: Optional ``(n_features,)`` relevance vector used to
            seed step 0. If None, step 0 calls
            ``joint_mi_continuous_discrete`` once per feature
            (slower).
        n_neighbors: Passed through to the joint MI estimator.
        start_idx: Force the first feature.
        forbidden: Indices that may never be selected.
        verbose: Print one line per accepted feature.

    Returns:
        SelectionResult where ``step_scores[t]`` is
        ``I(S_t ; y)`` *after* the t-th feature is added (monotone
        non-decreasing modulo estimator noise).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    n_samples, n_features = X.shape

    forbidden_set = set(forbidden) if forbidden is not None else set()
    if not 1 <= k <= n_features - len(forbidden_set):
        raise ValueError(
            f"k must be in [1, n_features - |forbidden|], got {k}"
        )

    candidate_mask = np.ones(n_features, dtype=bool)
    for f in forbidden_set:
        candidate_mask[f] = False

    result = SelectionResult(method="joint_mi")

    # ------- Step 0 -------
    if start_idx is not None:
        first = int(start_idx)
    elif relevance is not None:
        masked_R = np.where(candidate_mask, np.asarray(relevance), -np.inf)
        first = int(np.argmax(masked_R))
    else:
        # Compute per-feature MI from scratch -- slow but only on step 0.
        scores = np.full(n_features, -np.inf)
        for i in np.flatnonzero(candidate_mask):
            scores[i] = joint_mi_continuous_discrete(
                X[:, i:i + 1], y, n_neighbors=n_neighbors
            )
        first = int(np.argmax(scores))

    selected: List[int] = [first]
    candidate_mask[first] = False
    mi_first = joint_mi_continuous_discrete(
        X[:, [first]], y, n_neighbors=n_neighbors
    )
    result.ranked_indices.append(first)
    result.step_scores.append(mi_first)
    if relevance is not None:
        result.relevance_at_pick.append(float(relevance[first]))
    else:
        result.relevance_at_pick.append(mi_first)
    if verbose:
        print(f"[joint-mi] step 1: f={first}  I(S;y)={mi_first:.4f} nats")

    # ------- Steps 1..k-1 -------
    for step in range(1, k):
        best_score = -np.inf
        best_idx = -1
        for i in np.flatnonzero(candidate_mask):
            cand = selected + [i]
            score = joint_mi_continuous_discrete(
                X[:, cand], y, n_neighbors=n_neighbors
            )
            if score > best_score:
                best_score = score
                best_idx = i

        selected.append(best_idx)
        candidate_mask[best_idx] = False
        result.ranked_indices.append(best_idx)
        result.step_scores.append(float(best_score))
        result.relevance_at_pick.append(
            float(relevance[best_idx]) if relevance is not None else float(best_score)
        )
        if verbose:
            print(
                f"[joint-mi] step {step+1}: f={best_idx}  "
                f"I(S;y)={best_score:.4f} nats"
            )

    return result
