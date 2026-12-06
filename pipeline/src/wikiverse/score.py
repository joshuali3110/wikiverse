"""Layout quality scores, so layout tuning is judged by numbers and not only by eye.

Works on 3D positions (euclidean) or on the 128-d embedding (cosine), so an
embedding change can be checked in seconds before paying for UMAP.

Scores, each on a fixed sample of nodes:
  np      neighbour preservation: share of a node's K_TOPICAL strongest topical
          neighbours (by idf-weighted edge weight) that are among its K_SPACE
          nearest points. Reported for all sampled nodes and for the top 1% by
          PageRank ("broad" articles like Albert Einstein, the problem case).
  c0, c1  colour agreement: share of a node's K_SPACE nearest points in the same
          level-0 / level-1 Leiden community.
  core    (3D only) share of all nodes within 0.25x / 0.5x the median radius,
          and np / c0 restricted to sampled nodes inside 0.5x (mixing in the core).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .config import Dump
from .graph import load_graph, topical_adjacency

K_TOPICAL = 10
K_SPACE = 50
SAMPLE = 10_000
BROAD_FRACTION = 0.01
PROBES = ("Albert Einstein", "Photosynthesis", "Jazz", "Japan", "Association football", "Isaac Newton", "Barack Obama")


@dataclass
class ScoreContext:
    titles: list[str]
    pr: np.ndarray
    membership: np.ndarray
    sample: np.ndarray      # node ids scored
    broad: np.ndarray       # bool over sample: top 1% PageRank
    topical: list[np.ndarray]  # strongest topical neighbours per sampled node
    probes: np.ndarray      # node ids of probe articles


def load_context(dump: Dump, seed: int = 0) -> ScoreContext:
    b = dump.build_dir
    g = load_graph(dump)
    pr = np.load(b / "metrics" / "pagerank.npy")
    membership = np.load(b / "communities" / "membership.npy")
    w = topical_adjacency(g)
    deg = np.diff(w.indptr)

    eligible = np.flatnonzero((deg >= 3) & ~g.is_disambig)
    rng = np.random.default_rng(seed)
    rand = rng.choice(eligible, size=min(SAMPLE, len(eligible)), replace=False)
    cutoff = np.quantile(pr, 1 - BROAD_FRACTION)
    broad_ids = eligible[pr[eligible] >= cutoff]
    sample = np.unique(np.concatenate([rand, broad_ids]))
    broad = pr[sample] >= cutoff

    topical = []
    for i in sample:
        lo, hi = w.indptr[i], w.indptr[i + 1]
        nbrs, wts = w.indices[lo:hi], w.data[lo:hi]
        topical.append(nbrs[np.argsort(-wts, kind="stable")[:K_TOPICAL]])

    index = {t: i for i, t in enumerate(g.titles)}
    probes = np.array([index[p] for p in PROBES if p in index], dtype=np.int64)
    return ScoreContext(g.titles, pr, membership, sample, broad, topical, probes)


def _knn(points: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    """k nearest neighbours of points[queries] (excluding the query itself)."""
    if metric == "euclidean":
        from scipy.spatial import cKDTree

        _, idx = cKDTree(points).query(points[queries], k=k + 1, workers=-1)
    else:  # cosine on unit-normalised rows
        idx = np.empty((len(queries), k + 1), dtype=np.int64)
        for s in range(0, len(queries), 512):
            q = queries[s : s + 512]
            sims = points[q] @ points.T
            part = np.argpartition(-sims, k + 1, axis=1)[:, : k + 1]
            order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
            idx[s : s + 512] = np.take_along_axis(part, order, axis=1)
    out = np.empty((len(queries), k), dtype=np.int64)
    for r, (q, row) in enumerate(zip(queries, idx)):
        out[r] = row[row != q][:k]
    return out


def score(points: np.ndarray, ctx: ScoreContext, metric: str = "euclidean") -> dict[str, float]:
    if metric == "cosine":
        norms = np.linalg.norm(points, axis=1, keepdims=True)
        points = np.divide(points, norms, out=np.zeros_like(points), where=norms > 0).astype(np.float32)
    knn = _knn(points, ctx.sample, K_SPACE, metric)

    np_frac = np.array([np.isin(t, row).mean() for t, row in zip(ctx.topical, knn)])
    res = {
        "np_all": float(np_frac.mean()),
        "np_broad": float(np_frac[ctx.broad].mean()),
    }
    for level in (0, 1):
        m = ctx.membership[level]
        own = m[ctx.sample]
        agree = (m[knn] == own[:, None]).mean(axis=1)
        res[f"c{level}"] = float(agree[own >= 0].mean())
        res[f"c{level}_broad"] = float(agree[(own >= 0) & ctx.broad].mean())
    if metric == "euclidean":
        r = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        med = np.median(r)
        res["core25"] = float((r < 0.25 * med).mean())
        res["core50"] = float((r < 0.5 * med).mean())
        # Mixing inside the core: the same scores restricted to sampled nodes within 0.5x median radius.
        in_core = r[ctx.sample] < 0.5 * med
        res["np_core"] = float(np_frac[in_core].mean())
        own = ctx.membership[0][ctx.sample]
        agree = (ctx.membership[0][knn] == own[:, None]).mean(axis=1)
        res["c0_core"] = float(agree[in_core & (own >= 0)].mean())
    return res


def probe_report(points: np.ndarray, ctx: ScoreContext, metric: str = "euclidean", show: int = 8) -> str:
    """For each probe article: the most important of its nearest neighbours."""
    if metric == "cosine":
        points = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)
    knn = _knn(points, ctx.probes, K_SPACE, metric)
    lines = []
    for p, row in zip(ctx.probes, knn):
        top = row[np.argsort(-ctx.pr[row])[:show]]
        lines.append(f"  {ctx.titles[p]}: {', '.join(ctx.titles[i] for i in top)}")
    return "\n".join(lines)


def format_scores(res: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in res.items())


def run_score(dump: Dump, positions: str | None = None, embedding: bool = False) -> None:
    ctx = load_context(dump)
    b = dump.build_dir
    print(f"sample {len(ctx.sample):,} nodes ({ctx.broad.sum():,} broad), k_topical={K_TOPICAL}, k_space={K_SPACE}")
    if embedding:
        emb = np.load(b / "embed" / "fastrp.npy")
        print("embedding:", format_scores(score(emb, ctx, "cosine")))
        print(probe_report(emb, ctx, "cosine"))
    pos = np.load(positions or (b / "layout" / "positions.npy"))
    print("layout:   ", format_scores(score(pos, ctx)))
    print(probe_report(pos, ctx))
