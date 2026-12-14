"""Map MI-ranked sensor ids onto the physical WNTR network.

In this project each ``sensor_id`` in the fact table is the **EPANET /
WNTR junction name** (a string like ``"60"``). There is no separate
sensor-to-junction lookup table — ``sensor_ids[i]`` *is* the junction id,
provided the simulation used ``sensors.mode: all_junctions`` (reservoirs
and tanks are excluded from the candidate set).

This module helps bridge the MI ranking arrays (``sensor_ids``, ``R``,
``order_rel``) back to geographic coordinates from the ``.inp`` file
and plot them on the pipe network.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr
import wntr.graphics
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def build_sensor_ranking_table(
    sensor_ids: Sequence[str],
    relevance: np.ndarray,
    order_rel: np.ndarray,
) -> pd.DataFrame:
    """Build a lookup table from MI rank to junction id.

    ``order_rel`` is typically ``np.argsort(-R)`` so that
    ``order_rel[0]`` is the matrix column index of the most relevant
    sensor and ``sensor_ids[order_rel[0]]`` is the corresponding
    junction name on the network.

    Args:
        sensor_ids: Junction names in matrix column order, length ``n``.
        relevance: Per-sensor relevance ``R[i] = MI(f_i ; y)``, shape ``(n,)``.
        order_rel: Permutation of ``0..n-1`` sorting sensors by relevance.

    Returns:
        DataFrame with columns:

        - ``mi_rank``: 0 = most relevant, ``n-1`` = least.
        - ``matrix_index``: column index in ``X`` / ``R`` / ``D``.
        - ``junction_id``: WNTR / EPANET node name (same as ``sensor_id``).
        - ``relevance_nats``: ``R[matrix_index]``.

    Raises:
        ValueError: On shape / length mismatches or invalid ``order_rel``.
    """
    sensor_ids = list(sensor_ids)
    relevance = np.asarray(relevance, dtype=float).ravel()
    order_rel = np.asarray(order_rel, dtype=int).ravel()
    n = len(sensor_ids)

    if relevance.shape != (n,):
        raise ValueError(
            f"relevance must have shape ({n},), got {relevance.shape}"
        )
    if order_rel.shape != (n,):
        raise ValueError(
            f"order_rel must have shape ({n},), got {order_rel.shape}"
        )
    if set(order_rel.tolist()) != set(range(n)):
        raise ValueError("order_rel must be a permutation of 0..n-1")

    rows = []
    for mi_rank, matrix_index in enumerate(order_rel):
        rows.append({
            "mi_rank": mi_rank,
            "matrix_index": int(matrix_index),
            "junction_id": str(sensor_ids[matrix_index]),
            "relevance_nats": float(relevance[matrix_index]),
        })
    return pd.DataFrame(rows)


def junction_id_at_rank(
    rank: int,
    sensor_ids: Sequence[str],
    order_rel: np.ndarray,
) -> str:
    """Return the junction id at MI relevance rank ``rank`` (0 = best).

    Equivalent to ``sensor_ids[order_rel[rank]]``.
    """
    order_rel = np.asarray(order_rel, dtype=int)
    if rank < 0 or rank >= len(order_rel):
        raise IndexError(f"rank must be in [0, {len(order_rel)}), got {rank}")
    return str(sensor_ids[int(order_rel[rank])])


def relevance_node_attribute(
    wn: wntr.network.WaterNetworkModel,
    sensor_ids: Sequence[str],
    relevance: np.ndarray,
) -> Dict[str, float]:
    """Map ``(sensor_ids, relevance)`` to a WNTR ``node_attribute`` dict.

    Args:
        wn: Loaded network (for validation).
        sensor_ids: Junction names in matrix column order.
        relevance: ``R`` vector aligned with ``sensor_ids``.

    Returns:
        Dict ``{junction_id: relevance_nats}`` usable with
        ``wntr.graphics.plot_network(..., node_attribute=...)``.

    Raises:
        ValueError: If a sensor id is missing from the network or is not
            a junction (e.g. a reservoir mistakenly included).
    """
    relevance = np.asarray(relevance, dtype=float).ravel()
    if relevance.shape != (len(sensor_ids),):
        raise ValueError("relevance length must match sensor_ids")

    attr: Dict[str, float] = {}
    for sid, val in zip(sensor_ids, relevance):
        sid = str(sid)
        if sid not in wn.node_name_list:
            raise ValueError(f"sensor_id {sid!r} not found in network")
        node = wn.get_node(sid)
        if not isinstance(node, wntr.network.elements.Junction):
            raise ValueError(
                f"sensor_id {sid!r} is a {type(node).__name__}, expected Junction"
            )
        attr[sid] = float(val)
    return attr


def junction_coordinates(
    wn: wntr.network.WaterNetworkModel,
    junction_ids: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Return ``(x, y)`` coordinates for junctions from the WNTR model.

    Args:
        wn: Loaded network (must contain a ``[COORDINATES]`` section).
        junction_ids: Subset to return; default = all junctions.

    Returns:
        DataFrame indexed by junction id with columns ``x``, ``y``.
    """
    coords = wn.query_node_attribute("coordinates")
    if junction_ids is None:
        junction_ids = wn.junction_name_list
    rows = []
    for jid in junction_ids:
        jid = str(jid)
        if jid not in coords:
            raise ValueError(f"junction {jid!r} has no coordinates in the .inp")
        x, y = coords[jid]
        rows.append({"junction_id": jid, "x": float(x), "y": float(y)})
    return pd.DataFrame(rows).set_index("junction_id")


def plot_ranked_sensors_on_network(
    wn: wntr.network.WaterNetworkModel,
    sensor_ids: Sequence[str],
    relevance: np.ndarray,
    order_rel: np.ndarray,
    *,
    highlight_ranks: Optional[Sequence[int]] = None,
    highlight_junctions: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (11, 9),
    title: Optional[str] = None,
    node_cmap: str = "viridis",
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes, pd.DataFrame]:
    """Plot the pipe network coloured by MI relevance; label top ranks.

    Junction ids are recovered via ``sensor_ids[order_rel[i]]``. The
    network background uses ``wntr.graphics.plot_network`` with
    ``node_attribute=relevance``; highlighted sensors get a red ring and
    an annotation ``"<rank>:<junction_id>"``.

    Args:
        wn: WNTR model loaded from the same ``.inp`` as the simulation.
        sensor_ids: Column labels for ``R`` / ``X`` (junction names).
        relevance: ``R`` vector, shape ``(len(sensor_ids),)``.
        order_rel: ``np.argsort(-R)`` (or any relevance-descending order).
        highlight_ranks: MI ranks to ring-annotate (e.g. ``range(5)`` for
            top-5). Ignored if ``highlight_junctions`` is set.
        highlight_junctions: Explicit junction ids to highlight.
        figsize: Figure size when ``ax`` is None.
        title: Plot title; auto-generated when None.
        node_cmap: Matplotlib colormap for relevance.
        ax: Optional axes to draw into.

    Returns:
        ``(fig, ax, ranking_table)`` where ``ranking_table`` is the
        output of :func:`build_sensor_ranking_table`.
    """
    ranking_table = build_sensor_ranking_table(sensor_ids, relevance, order_rel)
    node_attr = relevance_node_attribute(wn, sensor_ids, relevance)

    if highlight_junctions is None:
        if highlight_ranks is None:
            highlight_ranks = list(range(min(5, len(sensor_ids))))
        highlight_junctions = [
            junction_id_at_rank(r, sensor_ids, order_rel) for r in highlight_ranks
        ]
    highlight_junctions = [str(j) for j in highlight_junctions]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    wntr.graphics.plot_network(
        wn,
        node_attribute=node_attr,
        node_cmap=node_cmap,
        node_colorbar_label="MI relevance [nats]",
        link_width=0.8,
        link_alpha=0.35,
        node_size=25,
        ax=ax,
        show_plot=False,
        add_colorbar=True,
        title=title or f"{wn.name}: sensors coloured by MI relevance",
    )

    rank_by_junction = {
        row.junction_id: int(row.mi_rank)
        for row in ranking_table.itertuples(index=False)
    }
    coord_df = junction_coordinates(wn, highlight_junctions)

    for jid in highlight_junctions:
        x = coord_df.loc[jid, "x"]
        y = coord_df.loc[jid, "y"]
        mi_rank = rank_by_junction.get(jid, -1)
        ax.scatter(
            [x], [y],
            s=220,
            facecolors="none",
            edgecolors="#E63946",
            linewidths=2.0,
            zorder=6,
        )
        ax.annotate(
            f"{mi_rank}:{jid}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="#E63946",
            zorder=7,
        )

    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig, ax, ranking_table


def dissimilarity_from_redundancy(redundancy: np.ndarray) -> np.ndarray:
    """Convert redundancy MI matrix ``D`` to a distance matrix for clustering.

    High ``D[i,j]`` (similar sensors) → **small** distance. We use
    ``d[i,j] = max(D) - D[i,j]`` so the most redundant pair has distance
    0 and the most independent pair has distance ``max(D)``.

    Args:
        redundancy: Symmetric redundancy matrix ``(n, n)``.

    Returns:
        Non-negative distance matrix with zero diagonal.

    Raises:
        ValueError: If ``redundancy`` is not square.
    """
    D = np.asarray(redundancy, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"redundancy must be square, got shape {D.shape}")
    dmax = float(np.max(D))
    dist = dmax - D
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)
    return dist


def cluster_sensors_by_redundancy(
    redundancy: np.ndarray,
    *,
    n_clusters: int = 10,
    linkage_method: Literal["single", "complete", "average", "weighted"] = "average",
) -> np.ndarray:
    """Hierarchical clustering of sensors from pairwise redundancy ``D``.

    Uses agglomerative clustering on the dissimilarity derived from
    ``D`` (see :func:`dissimilarity_from_redundancy`). The resulting
    labels match the **block structure** visible on the redundancy
    heatmap: sensors in the same cluster have high ``D[i,j]``.

    Args:
        redundancy: ``(n, n)`` redundancy matrix aligned with
            ``sensor_ids`` column order.
        n_clusters: Number of clusters (``maxclust`` criterion).
        linkage_method: SciPy linkage method; ``average`` (UPGMA) is a
            good default for MI-derived distances.

    Returns:
        Integer labels ``(n,)`` in ``0 .. n_clusters-1``.

    Raises:
        ValueError: On invalid ``n_clusters`` or non-square ``redundancy``.
    """
    n = redundancy.shape[0]
    if n_clusters < 1 or n_clusters > n:
        raise ValueError(f"n_clusters must be in [1, {n}], got {n_clusters}")

    dist = dissimilarity_from_redundancy(redundancy)
    condensed = squareform(dist, checks=False)
    tree = linkage(condensed, method=linkage_method)
    # fcluster labels start at 1
    labels = fcluster(tree, t=n_clusters, criterion="maxclust") - 1
    return labels.astype(int)


def build_cluster_table(
    sensor_ids: Sequence[str],
    cluster_labels: np.ndarray,
    relevance: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Tabulate junction id → redundancy cluster (and optional relevance).

    Args:
        sensor_ids: Junction names in matrix column order.
        cluster_labels: Output of :func:`cluster_sensors_by_redundancy`.
        relevance: Optional ``R`` vector for sorting within cluster.

    Returns:
        DataFrame with columns ``junction_id``, ``cluster_id``, and
        optionally ``relevance_nats``, sorted by cluster then relevance.
    """
    sensor_ids = [str(s) for s in sensor_ids]
    cluster_labels = np.asarray(cluster_labels, dtype=int).ravel()
    if cluster_labels.shape != (len(sensor_ids),):
        raise ValueError("cluster_labels length must match sensor_ids")

    data: Dict[str, object] = {
        "junction_id": sensor_ids,
        "cluster_id": cluster_labels,
    }
    if relevance is not None:
        relevance = np.asarray(relevance, dtype=float).ravel()
        if relevance.shape != (len(sensor_ids),):
            raise ValueError("relevance length must match sensor_ids")
        data["relevance_nats"] = relevance

    df = pd.DataFrame(data)
    sort_cols = ["cluster_id"]
    ascending: List[bool] = [True]
    if relevance is not None:
        sort_cols.append("relevance_nats")
        ascending.append(False)
    return df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def cluster_node_attribute(
    wn: wntr.network.WaterNetworkModel,
    sensor_ids: Sequence[str],
    cluster_labels: np.ndarray,
) -> Dict[str, float]:
    """Map cluster labels to WNTR ``node_attribute`` dict (float cluster ids).

    Args:
        wn: Loaded network (for validation).
        sensor_ids: Junction names in matrix column order.
        cluster_labels: Per-sensor cluster ids.

    Returns:
        ``{junction_id: float(cluster_id)}`` for ``plot_network``.

    Raises:
        ValueError: If a sensor id is missing or not a junction.
    """
    cluster_labels = np.asarray(cluster_labels, dtype=int).ravel()
    if cluster_labels.shape != (len(sensor_ids),):
        raise ValueError("cluster_labels length must match sensor_ids")

    attr: Dict[str, float] = {}
    for sid, cid in zip(sensor_ids, cluster_labels):
        sid = str(sid)
        if sid not in wn.node_name_list:
            raise ValueError(f"sensor_id {sid!r} not found in network")
        node = wn.get_node(sid)
        if not isinstance(node, wntr.network.elements.Junction):
            raise ValueError(
                f"sensor_id {sid!r} is a {type(node).__name__}, expected Junction"
            )
        attr[sid] = float(cid)
    return attr


def plot_sensors_by_redundancy_cluster(
    wn: wntr.network.WaterNetworkModel,
    sensor_ids: Sequence[str],
    redundancy: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    n_clusters: Optional[int] = None,
    highlight_junctions: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (11, 9),
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes, pd.DataFrame]:
    """Plot the network with junctions coloured by redundancy cluster.

    Cluster ids come from :func:`cluster_sensors_by_redundancy` (or any
    label vector aligned with ``sensor_ids``). Each cluster gets a
    discrete colour from the ``tab20`` palette; this should align with
    the **block structure** on the redundancy heatmap.

    Args:
        wn: WNTR model from the campaign ``.inp``.
        sensor_ids: Column labels for ``D`` (junction names).
        redundancy: ``(n, n)`` redundancy matrix (used only for the
            colorbar title / ``n_clusters`` inference when omitted).
        cluster_labels: ``(n,)`` integer cluster per sensor.
        n_clusters: Number of distinct colours; inferred from labels
            when None.
        highlight_junctions: Optional junction ids to ring (e.g. mRMR
            top-K) with black outlines and ``C<id>:<junction>`` labels.
        figsize: Figure size when ``ax`` is None.
        title: Plot title.
        ax: Optional axes to draw into.

    Returns:
        ``(fig, ax, cluster_table)`` from :func:`build_cluster_table`.
    """
    cluster_labels = np.asarray(cluster_labels, dtype=int).ravel()
    if n_clusters is None:
        n_clusters = int(cluster_labels.max()) + 1

    cluster_table = build_cluster_table(sensor_ids, cluster_labels)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Grey pipe backdrop; candidate junctions drawn separately with
    # discrete cluster colours (plot_network's continuous colorbar is
    # misleading for categorical cluster ids).
    wntr.graphics.plot_network(
        wn,
        node_size=0,
        link_width=0.8,
        link_alpha=0.35,
        add_colorbar=False,
        ax=ax,
        show_plot=False,
        title=title or f"{wn.name}: redundancy clusters (k={n_clusters})",
    )

    cmap = ListedColormap(plt.get_cmap("tab20").colors[:n_clusters])
    norm = BoundaryNorm(np.arange(n_clusters + 1) - 0.5, n_clusters)

    coord_df = junction_coordinates(wn, sensor_ids)
    cids = cluster_labels
    xs = coord_df.loc[list(map(str, sensor_ids)), "x"].to_numpy()
    ys = coord_df.loc[list(map(str, sensor_ids)), "y"].to_numpy()

    scatter = ax.scatter(
        xs,
        ys,
        c=cids,
        cmap=cmap,
        norm=norm,
        s=55,
        edgecolors="white",
        linewidths=0.4,
        zorder=5,
    )
    cbar = fig.colorbar(scatter, ax=ax, ticks=range(n_clusters))
    cbar.set_label("redundancy cluster id")

    if highlight_junctions:
        highlight_junctions = [str(j) for j in highlight_junctions]
        hi_coord = junction_coordinates(wn, highlight_junctions)
        cluster_by_junction = {
            str(row.junction_id): int(row.cluster_id)
            for row in cluster_table.itertuples(index=False)
        }
        for jid in highlight_junctions:
            x = hi_coord.loc[jid, "x"]
            y = hi_coord.loc[jid, "y"]
            cid = cluster_by_junction.get(jid, -1)
            ax.scatter(
                [x], [y],
                s=260,
                facecolors="none",
                edgecolors="black",
                linewidths=2.0,
                zorder=7,
            )
            ax.annotate(
                f"C{cid}:{jid}",
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
                color="black",
                zorder=8,
            )

    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig, ax, cluster_table
