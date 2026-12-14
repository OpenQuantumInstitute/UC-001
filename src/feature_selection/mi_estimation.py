"""Mutual information estimators for the sensor-ranking stage.

Three quantities power the rest of the package:

- ``relevance_vector(X, y)`` : ``R[i] = MI(X[:, i] ; y)``.
  Target ``y`` is discrete (leak node id), features are continuous
  (pressure-drop derived). Uses sklearn's ``mutual_info_classif``
  which implements the Ross (2014) k-NN estimator for continuous-vs-
  discrete MI.

- ``redundancy_matrix(X)`` : ``D[i, j] = MI(X[:, i] ; X[:, j])``.
  Both features continuous. Uses ``mutual_info_regression`` (Kraskov,
  Stoegbauer & Grassberger 2004). We compute it column-by-column
  (``n_features`` sklearn calls), which is the simplest way to amortise
  the k-NN tree construction.

- ``joint_mi_continuous_discrete(X_subset, y)`` : true multivariate
  joint MI ``I(X_subset ; y)``. This is the *exact* objective that
  mRMR approximates with pairwise terms. We provide our own minimal
  implementation of the Ross (2014) estimator because sklearn's
  per-feature API only handles 1-D continuous inputs; the multivariate
  version is needed for the joint-MI greedy baseline in ``mrmr``.

All estimators are deterministic given ``random_state``, but k-NN MI is
*biased* (especially for small samples) -- treat the numbers as a
*ranking signal*, not a calibrated bits/nats measurement.

References
----------
- B. C. Ross, "Mutual Information between Discrete and Continuous Data
  Sets", PLoS ONE 9(2), 2014.
- A. Kraskov, H. Stoegbauer, P. Grassberger, "Estimating mutual
  information", Phys. Rev. E 69, 066138, 2004.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import digamma
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Relevance vector  R[i] = MI(X[:, i] ; y)
# ---------------------------------------------------------------------------


def relevance_vector(
    X: np.ndarray,
    y: np.ndarray,
    *,
    y_kind: str = "classif",
    n_neighbors: int = 3,
    random_state: Optional[int] = 0,
) -> np.ndarray:
    """Compute per-feature relevance ``MI(X[:, i] ; y)``.

    Args:
        X: ``(n_samples, n_features)`` continuous feature matrix.
        y: ``(n_samples,)`` target vector.
        y_kind: ``"classif"`` if ``y`` is discrete (leak node id),
            ``"regression"`` if ``y`` is continuous (e.g. leak lps).
        n_neighbors: ``k`` in the k-NN MI estimator. Lower ``k`` =
            lower bias, higher variance. The sklearn default of 3 is
            a sensible starting point.
        random_state: Seed for the small jitter sklearn adds to
            continuous features to break ties.

    Returns:
        ``(n_features,)`` non-negative array of MI estimates, in nats
        (sklearn returns natural-log MI).

    Raises:
        ValueError: For unknown ``y_kind`` or shape mismatch.
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but y has {y.shape[0]} -- they must match."
        )

    if y_kind == "classif":
        return mutual_info_classif(
            X, y, n_neighbors=n_neighbors, random_state=random_state
        )
    if y_kind == "regression":
        return mutual_info_regression(
            X, y, n_neighbors=n_neighbors, random_state=random_state
        )
    raise ValueError(f"y_kind must be 'classif' or 'regression', got {y_kind!r}")


# ---------------------------------------------------------------------------
# Redundancy matrix  D[i, j] = MI(X[:, i] ; X[:, j])
# ---------------------------------------------------------------------------


def redundancy_matrix(
    X: np.ndarray,
    *,
    n_neighbors: int = 3,
    random_state: Optional[int] = 0,
    symmetrize: bool = True,
    zero_diagonal: bool = True,
    progress: bool = False,
) -> np.ndarray:
    """Compute the pairwise MI matrix between feature columns.

    Strategy: for each "target" column ``j`` we call
    ``mutual_info_regression(X, X[:, j])`` *once*; that returns
    ``MI(X[:, i] ; X[:, j])`` for every ``i``. Total cost is
    ``n_features`` k-NN MI calls (each internally builds one k-NN tree
    over ``X``), which is ``n_features``× faster than looping over all
    ``n_features**2`` pairs naively.

    The k-NN MI estimator is *not* exactly symmetric -- bias depends on
    which variable's distribution is sampled first. We average
    ``(M + M.T) / 2`` by default; set ``symmetrize=False`` to inspect
    the raw asymmetry.

    The diagonal ``M[i, i]`` would be the differential entropy of
    feature ``i`` (large and meaningless for our purposes), so we zero
    it by default.

    Args:
        X: ``(n_samples, n_features)`` continuous feature matrix.
        n_neighbors: ``k`` for the Kraskov estimator.
        random_state: Seed for sklearn's tie-breaking jitter.
        symmetrize: Average with the transpose to reduce estimator
            asymmetry.
        zero_diagonal: Zero ``M[i, i]`` (the self-MI is undefined in
            this context).
        progress: If True, print a one-line progress message every
            ~10% of columns. Cheap, no extra dependency.

    Returns:
        ``(n_features, n_features)`` MI matrix in nats. Values are
        non-negative; tiny negatives are clipped to zero (the k-NN
        estimator can produce small negative numbers due to bias).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")

    n_features = X.shape[1]
    M = np.zeros((n_features, n_features), dtype=np.float64)

    # Report progress at ~10% increments.
    step = max(1, n_features // 10)

    for j in range(n_features):
        mi_col = mutual_info_regression(
            X,
            X[:, j],
            n_neighbors=n_neighbors,
            random_state=random_state,
        )
        M[:, j] = mi_col

        if progress and (j % step == 0 or j == n_features - 1):
            print(f"[redundancy_matrix] column {j+1}/{n_features}")

    if symmetrize:
        M = 0.5 * (M + M.T)
    if zero_diagonal:
        np.fill_diagonal(M, 0.0)

    # Clip tiny negative values that come from estimator bias.
    np.clip(M, a_min=0.0, a_max=None, out=M)
    return M


# ---------------------------------------------------------------------------
# Joint MI  I(X_subset ; y) for discrete y, continuous multi-D X
# ---------------------------------------------------------------------------


def joint_mi_continuous_discrete(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_neighbors: int = 3,
    eps: float = 1e-10,
) -> float:
    """Estimate the joint mutual information ``I(X ; y)``.

    Implementation of Ross (2014), eq. 5 -- the same estimator sklearn
    uses for ``mutual_info_classif``, but generalised to a multivariate
    continuous ``X`` (sklearn loops per-feature, so it cannot deliver
    the joint MI we need for the joint-MI greedy selector).

    For each sample ``i``:

      1. Among samples with the same class ``y_i``, find the distance
         ``r_i`` to the ``k``-th nearest neighbour in the full ``X``
         space (Chebyshev / L∞ metric).
      2. Let ``N_i`` be the count of *all* samples (any class) within
         distance ``r_i`` of sample ``i`` (excluding the sample
         itself).
      3. Let ``n_yi`` be the number of samples in class ``y_i``.

    Then ``I(X ; y) ≈ ψ(N) − <ψ(n_yi)> + ψ(k) − <ψ(N_i)>`` where
    ``N`` is the total sample count and ``ψ`` is the digamma function.

    Args:
        X: ``(n_samples, d)`` continuous features.
        y: ``(n_samples,)`` discrete labels.
        n_neighbors: ``k``.
        eps: Tiny additive jitter to break ties in continuous columns.

    Returns:
        Estimated joint MI in nats. The estimator can return slightly
        negative values for very weak dependence; we clip at zero.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but y has {y.shape[0]} -- they must match."
        )

    n_samples, _ = X.shape
    if n_samples <= n_neighbors + 1:
        raise ValueError(
            f"Need at least n_neighbors + 2 = {n_neighbors + 2} samples, "
            f"got {n_samples}."
        )

    rng = np.random.default_rng(0)
    # Deterministic jitter to break ties (matches sklearn's strategy).
    X = X + eps * rng.standard_normal(X.shape) * np.maximum(
        np.abs(X).mean(axis=0), 1.0
    )

    # Distance of k-th NN inside each sample's own class.
    radii = np.empty(n_samples, dtype=np.float64)
    n_class = np.empty(n_samples, dtype=np.float64)

    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        if idx.size <= n_neighbors:
            # Class too small for k-NN; fall back to distance to the
            # farthest in-class sample (rare in practice).
            X_cls = X[idx]
            # Pairwise Chebyshev distances within class.
            d = np.max(np.abs(X_cls[:, None, :] - X_cls[None, :, :]), axis=-1)
            np.fill_diagonal(d, np.inf)
            radii[idx] = d.min(axis=1) if idx.size > 1 else 0.0
        else:
            nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="chebyshev")
            nn.fit(X[idx])
            # The first neighbour is the point itself (distance 0), so we
            # ask for k+1 neighbours and keep the last column.
            dist, _ = nn.kneighbors(X[idx])
            radii[idx] = dist[:, -1]
        n_class[idx] = idx.size

    # Count, for each sample, the number of points (any class) strictly
    # closer than its in-class k-th NN. The +1 below is the standard
    # Kraskov correction.
    nn_full = NearestNeighbors(metric="chebyshev")
    nn_full.fit(X)
    # ``radius_neighbors`` includes the point itself, so we subtract 1.
    counts = nn_full.radius_neighbors(
        X, radius=radii, return_distance=False
    )
    m = np.array([len(c) - 1 for c in counts], dtype=np.float64)

    mi = (
        digamma(n_samples)
        - np.mean(digamma(n_class))
        + digamma(n_neighbors)
        - np.mean(digamma(np.maximum(m, 1.0)))
    )
    return float(max(mi, 0.0))
