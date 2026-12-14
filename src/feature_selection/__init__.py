"""Mutual-information based feature (sensor) selection.

This package consumes the wide fact table produced by the
``simulations`` package and selects a small subset of sensors that are
jointly informative about the leak location. It is the bridge between
hydraulic simulation and the downstream graph / MIS quantum stage.

Pipeline at a glance::

    fact_table_wide.parquet                                    (simulations)
        │
        ▼
    preprocessing.add_row_centered_features(df, ...)           # this package
        │
        ▼
    mi_estimation.relevance_vector(X_cent, y)                  # MI(f_i ; y)
    mi_estimation.redundancy_matrix(X_cent)                    # MI(f_i ; f_j)
        │
        ▼
    mrmr.mrmr_select(relevance, redundancy, k, method=...)     # greedy K sensors
    mrmr.forward_joint_mi_select(X_cent, y, k)                 # joint-MI baseline
        │
        ▼
    ranked sensor list  →  downstream sensor-placement / MIS stage

Why this split:

- ``preprocessing``  is pure pandas / NumPy and fast to test.
- ``mi_estimation``  is the only place we touch ``sklearn``'s k-NN MI
  estimators, so the choice of estimator (Kraskov-Stoegbauer-Grassberger
  vs. Ross 2014) is centralised.
- ``mrmr``           is pure NumPy on top of the two matrices above, so
  trying alternative scoring rules (MID, MIQ, CMIM) is a one-liner.

Public submodules
-----------------
- ``preprocessing``     row-centering + helpers to slice the fact table
- ``mi_estimation``     relevance vector, redundancy matrix, joint MI
- ``mrmr``              greedy selectors (mRMR-MID, mRMR-MIQ, joint-MI)
"""

__all__ = [
    "preprocessing",
    "mi_estimation",
    "mrmr",
]
