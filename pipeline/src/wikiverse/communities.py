"""Stage 4: recursive Leiden -> community hierarchy (galaxy > cluster > system ...).

Outputs in build/<dump>/communities/:
  membership.npy     int32[levels, n]; community id per level (-1 = unconnected)
  communities.parquet level, id, parent, size, label, top_titles
                     (label = most distinctive member, see distinctive_order)
"""

from __future__ import annotations

import random
import sys
import time

import igraph as ig
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

from .config import Dump
from .graph import load_graph, topical_adjacency

LEVELS = 4
MIN_SPLIT = 300  # communities smaller than this are not subdivided further
TOP_TITLES = 8  # names stored per community, most distinctive first


def _inside_share(m: sp.csr_matrix, members: np.ndarray, member_mask: np.ndarray) -> np.ndarray:
    """Per member: share of its row weight (in m) that lands on other members."""
    rows = m[members]
    row_of = np.repeat(np.arange(len(members)), np.diff(rows.indptr))
    total = np.bincount(row_of, weights=rows.data, minlength=len(members))
    inside = np.bincount(row_of, weights=rows.data * member_mask[rows.indices], minlength=len(members))
    return np.divide(inside, total, out=np.zeros_like(total), where=total > 0)


def distinctive_order(
    w: sp.csr_matrix, a: sp.csr_matrix, members: np.ndarray, member_mask: np.ndarray, pr: np.ndarray
) -> np.ndarray:
    """Members ordered by how well they name the community.

    score = PageRank x (share of topical link weight inside) x (share of own out-links inside).
    The top-PageRank member is often a generic hub whose links mostly point elsewhere
    (e.g. "Vienna" heading an Austrian-football community); the topical share favours
    articles specific to the community ("Austrian Football Bundesliga"). The out-link
    share rejects articles that infoboxes link to en masse but that are about something
    else (time zones like "Central European Time" heading a community of European places).
    """
    score = pr[members] * _inside_share(w, members, member_mask) * _inside_share(a, members, member_mask)
    return members[np.argsort(-score, kind="stable")]


def _to_igraph(w: sp.csr_matrix) -> ig.Graph:
    upper = sp.triu(w, k=1).tocoo()
    graph = ig.Graph(n=w.shape[0], edges=np.column_stack([upper.row, upper.col]), directed=False)
    graph.es["weight"] = upper.data.astype(np.float64)
    return graph


def _leiden(graph: ig.Graph, resolution: float) -> np.ndarray:
    part = graph.community_leiden(
        objective_function="modularity", weights="weight", resolution=resolution, n_iterations=-1
    )
    return np.asarray(part.membership, dtype=np.int64)


def build_communities(dump: Dump, resolution: float = 1.0, seed: int = 42) -> None:
    t0 = time.time()
    random.seed(seed)  # python-igraph draws from Python's RNG
    g = load_graph(dump)
    pr = np.load(dump.build_dir / "metrics" / "pagerank.npy")
    w = topical_adjacency(g)
    graph = _to_igraph(w)
    connected = np.diff(w.indptr) > 0

    membership = np.full((LEVELS, g.n), -1, dtype=np.int32)
    rows: list[dict] = []
    member_mask = np.zeros(g.n, dtype=bool)
    a = g.adjacency()

    def add_level(level: int, nodes: np.ndarray, local: np.ndarray, parent: int, next_id: int) -> int:
        """Assign global ids (largest community first) to a local partition of `nodes`."""
        sizes = np.bincount(local)
        for rank, c in enumerate(np.argsort(-sizes, kind="stable")):
            members = nodes[local == c]
            membership[level, members] = next_id
            member_mask[members] = True
            top = distinctive_order(w, a, members, member_mask, pr)[:TOP_TITLES]
            member_mask[members] = False
            rows.append({"level": level, "id": next_id, "parent": parent, "size": len(members),
                         "label": g.titles[top[0]], "top_titles": [g.titles[i] for i in top]})
            next_id += 1
        return next_id

    nodes0 = np.flatnonzero(connected)
    local0 = _leiden(graph.induced_subgraph(nodes0.tolist()), resolution)
    add_level(0, nodes0, local0, -1, 0)
    print(f"level 0: {local0.max() + 1} communities ({time.time() - t0:.0f}s)", file=sys.stderr)

    for level in range(1, LEVELS):
        next_id = 0
        parents = [r for r in rows if r["level"] == level - 1]
        for r in parents:
            members = np.flatnonzero(membership[level - 1] == r["id"])
            local = np.zeros(len(members), dtype=np.int64)
            if len(members) >= MIN_SPLIT:
                local = _leiden(graph.induced_subgraph(members.tolist()), resolution)
            next_id = add_level(level, members, local, r["id"], next_id)
        print(f"level {level}: {next_id} communities ({time.time() - t0:.0f}s)", file=sys.stderr)

    out = dump.build_dir / "communities"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "membership.npy", membership)
    pq.write_table(pa.Table.from_pylist(rows), out / "communities.parquet")

    print(f"unconnected nodes: {(~connected).sum():,}", file=sys.stderr)
    print("largest top-level communities:", file=sys.stderr)
    for r in [r for r in rows if r["level"] == 0][:25]:
        print(f"  {r['size']:>7,}  {' / '.join(r['top_titles'][:5])}", file=sys.stderr)
