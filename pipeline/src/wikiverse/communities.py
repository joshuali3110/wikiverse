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
# igraph's Leiden needs ~140 bytes per undirected edge (graph + weights + working memory), too much
# for enwiki's ~200M edges in 24GB. Graphs above this size go to networkit's ParallelLeiden instead
# (~80 bytes per edge). Its partitions differ from igraph's about as much as two igraph seeds do
# (simplewiki: NMI 0.83 vs 0.85). It runs on one thread: with more, the same seed gives a different
# partition every run, and on enwiki one thread is barely slower (140s vs ~110s). simplewiki stays on igraph.
NETWORKIT_MIN_EDGES = 50_000_000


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


def _upper(w: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upper-triangle edges (row < col) of a symmetric CSR matrix with sorted indices, row-major."""
    rows = np.repeat(np.arange(w.shape[0], dtype=np.int32), np.diff(w.indptr))
    keep = w.indices > rows
    return rows[keep], w.indices[keep].astype(np.int32, copy=False), w.data[keep]


def _leiden(n: int, row: np.ndarray, col: np.ndarray, data: np.ndarray, resolution: float, seed: int) -> np.ndarray:
    """Leiden (modularity) on an undirected weighted edge list; community ids 0..k-1."""
    if len(row) >= NETWORKIT_MIN_EDGES:
        import networkit as nk

        nk.setNumberOfThreads(1)  # repeatable: same seed, same partition
        nk.setSeed(seed, False)
        graph = nk.GraphFromCoo((data, (row, col)), n=n, weighted=True, directed=False)
        leiden = nk.community.ParallelLeiden(graph, randomize=True, gamma=resolution)
        leiden.run()
        part = np.asarray(leiden.getPartition().getVector(), dtype=np.int64)
        del graph, leiden
    else:
        graph = ig.Graph(n=n, edges=np.column_stack([row, col]).astype(np.int64), directed=False)
        part = np.asarray(graph.community_leiden(
            objective_function="modularity", weights=data.astype(np.float64), resolution=resolution, n_iterations=-1
        ).membership, dtype=np.int64)
    return np.unique(part, return_inverse=True)[1]


def _groups(labels: np.ndarray) -> list[np.ndarray]:
    """Node ids per label 0..max (ascending ids within each group); label -1 is skipped."""
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(labels.max() + 2))
    return [order[bounds[c]:bounds[c + 1]] for c in range(labels.max() + 1)]


def build_communities(dump: Dump, resolution: float = 1.0, seed: int = 42) -> None:
    t0 = time.time()
    random.seed(seed)  # python-igraph draws from Python's RNG
    g = load_graph(dump)
    n = g.n
    w = topical_adjacency(g)
    connected = np.diff(w.indptr) > 0
    membership = np.full((LEVELS, n), -1, dtype=np.int32)
    parents: list[list[int]] = [[] for _ in range(LEVELS)]  # parent id per community id, per level

    def add_level(level: int, nodes: np.ndarray, local: np.ndarray, parent: int, next_id: int) -> int:
        """Assign global ids (largest community first) to a local partition of `nodes`."""
        sizes = np.bincount(local)
        for c in np.argsort(-sizes, kind="stable"):
            membership[level, nodes[local == c]] = next_id
            parents[level].append(parent)
            next_id += 1
        return next_id

    # Level 0 on every connected node. Unconnected nodes have no edges, so the upper triangle
    # only needs renumbering. At enwiki scale everything else is dropped while Leiden runs.
    nodes0 = np.flatnonzero(connected)
    renum = np.cumsum(connected, dtype=np.int64) - 1
    row, col, data = _upper(w)
    row, col = renum[row].astype(np.int32), renum[col].astype(np.int32)
    big = len(row) >= NETWORKIT_MIN_EDGES
    if big:
        del w, g
    local0 = _leiden(len(nodes0), row, col, data, resolution, seed)
    del row, col, data
    add_level(0, nodes0, local0, -1, 0)
    print(f"level 0: {local0.max() + 1} communities, {'networkit' if big else 'igraph'} ({time.time() - t0:.0f}s)",
          file=sys.stderr)
    if big:
        g = load_graph(dump)
        w = topical_adjacency(g)

    for level in range(1, LEVELS):
        next_id = 0
        for pid, members in enumerate(_groups(membership[level - 1])):
            local = np.zeros(len(members), dtype=np.int64)
            if len(members) >= MIN_SPLIT:
                sub = w[members][:, members].tocsr()
                sub.sort_indices()
                local = _leiden(len(members), *_upper(sub), resolution, seed)
            next_id = add_level(level, members, local, pid, next_id)
        print(f"level {level}: {next_id} communities ({time.time() - t0:.0f}s)", file=sys.stderr)

    # Names: most distinctive member of each community (see distinctive_order).
    pr = np.load(dump.build_dir / "metrics" / "pagerank.npy")
    a = g.adjacency()
    member_mask = np.zeros(n, dtype=bool)
    rows: list[dict] = []
    for level in range(LEVELS):
        for cid, members in enumerate(_groups(membership[level])):
            member_mask[members] = True
            top = distinctive_order(w, a, members, member_mask, pr)[:TOP_TITLES]
            member_mask[members] = False
            rows.append({"level": level, "id": cid, "parent": parents[level][cid], "size": len(members),
                         "label": g.titles[top[0]], "top_titles": [g.titles[i] for i in top]})
    print(f"names ({time.time() - t0:.0f}s)", file=sys.stderr)

    out = dump.build_dir / "communities"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "membership.npy", membership)
    pq.write_table(pa.Table.from_pylist(rows), out / "communities.parquet")

    print(f"unconnected nodes: {(~connected).sum():,}", file=sys.stderr)
    print("largest top-level communities:", file=sys.stderr)
    for r in [r for r in rows if r["level"] == 0][:25]:
        print(f"  {r['size']:>7,}  {' / '.join(r['top_titles'][:5])}", file=sys.stderr)
