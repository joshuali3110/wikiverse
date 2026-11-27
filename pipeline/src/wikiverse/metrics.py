"""Stage 3: node importance (PageRank on the directed link graph)."""

from __future__ import annotations

import sys

import numpy as np

from .config import Dump
from .graph import Graph, load_graph


def pagerank(g: Graph, damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    at = g.adjacency().T.tocsr()  # row = target
    out_deg = np.diff(g.out_offsets).astype(np.float64)
    dangling = out_deg == 0
    inv_out = np.divide(1.0, out_deg, out=np.zeros_like(out_deg), where=~dangling)
    x = np.full(g.n, 1.0 / g.n)
    for i in range(max_iter):
        spread = at @ (x * inv_out)
        nxt = damping * spread + (damping * x[dangling].sum() + 1.0 - damping) / g.n
        err = np.abs(nxt - x).sum()
        x = nxt
        if err < tol:
            break
    print(f"pagerank converged in {i + 1} iterations (L1 delta {err:.1e})", file=sys.stderr)
    return x


def compute_metrics(dump: Dump) -> None:
    g = load_graph(dump)
    out = dump.build_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pr = pagerank(g)
    np.save(out / "pagerank.npy", pr.astype(np.float32))
    top = np.argsort(-pr)[:15]
    print("top pagerank:", ", ".join(g.titles[i] for i in top), file=sys.stderr)
