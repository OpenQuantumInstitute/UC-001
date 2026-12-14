"""Placement file I/O and validation.

File format (CSV):
    node_name,rank
    J_042,1
    J_117,2
    ...

Folder structure:
    root/k<n>/solver_name.csv
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import wntr

log = logging.getLogger(__name__)


def load_placement_csv(path: Path) -> list[str]:
    """Load an ordered list of node names from a placement CSV.

    Accepts:
    - Two-column CSV with header "node_name,rank" (sorted by rank)
    - Single-column CSV with just node names (order = placement order)
    - Lines starting with '#' are treated as comments
    """
    rows: list[tuple[str, int | None]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if row[0].lower() in ("node_name", "node", "name"):
                continue  # skip header
            node = row[0].strip()
            rank = int(row[1]) if len(row) >= 2 and row[1].strip().isdigit() else None
            rows.append((node, rank))

    if rows and rows[0][1] is not None:
        rows.sort(key=lambda x: x[1])  # sort by rank

    return [r[0] for r in rows]


def load_all_placements(root: str | Path, derived_k: int) -> list[dict]:
    """Walk root/k<n>/ and return all placement dicts.

    Returns:
        List of dicts with keys:
          source, k, nodes, k_mismatch, path
    """
    root = Path(root)
    placements: list[dict] = []

    if not root.exists():
        log.warning("Placements root does not exist: %s", root)
        return placements

    for kdir in sorted(root.iterdir()):
        if not kdir.is_dir() or not kdir.name.startswith("k"):
            continue
        try:
            k_val = int(kdir.name[1:])
        except ValueError:
            log.warning("  Skipping non-k<n> folder: %s", kdir.name)
            continue

        k_mismatch = k_val != derived_k
        if k_mismatch:
            log.info("  Folder %s: k=%d ≠ derived_k=%d (flagged as k_mismatch)",
                     kdir.name, k_val, derived_k)

        for csv_path in sorted(kdir.glob("*.csv")):
            source = csv_path.stem
            try:
                nodes = load_placement_csv(csv_path)
            except Exception as e:
                log.warning("  Failed to load %s: %s", csv_path, e)
                continue

            placements.append({
                "source": source,
                "k": k_val,
                "nodes": nodes,
                "k_mismatch": k_mismatch,
                "path": str(csv_path),
            })
            log.info("  Loaded: %s/k%d/%s.csv  (%d nodes)", root.name, k_val, source, len(nodes))

    log.info("Total placements loaded: %d", len(placements))
    return placements


def validate_placement(placement: dict, wn: wntr.network.WaterNetworkModel) -> dict:
    """Add invalid_nodes, duplicate_nodes, valid fields to placement dict.

    Modifies in-place and returns the same dict.
    """
    junction_set = set(wn.junction_name_list)
    nodes = placement["nodes"]

    seen: set[str] = set()
    duplicates: list[str] = []
    deduped: list[str] = []
    for n in nodes:
        if n in seen:
            duplicates.append(n)
        else:
            seen.add(n)
            deduped.append(n)

    invalid = [n for n in deduped if n not in junction_set]

    if duplicates:
        log.warning("  %s: duplicate nodes removed: %s", placement["source"], duplicates)
    if invalid:
        log.warning("  %s: invalid (not in junction list): %s", placement["source"], invalid)

    placement["nodes"] = deduped
    placement["invalid_nodes"] = invalid
    placement["duplicate_nodes"] = duplicates
    placement["valid"] = len(invalid) == 0

    return placement


def save_placement(
    nodes: list[str],
    source: str,
    k: int,
    root: str | Path,
    gains: dict | None = None,
) -> Path:
    """Save placement nodes to root/k<k>/<source>.csv.

    Returns the path written.
    """
    out_dir = Path(root) / f"k{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source}.csv"

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["node_name", "rank"])
        for rank, node in enumerate(nodes, start=1):
            writer.writerow([node, rank])

    log.info("Saved placement: %s  (%d nodes)", out_path, len(nodes))
    return out_path
