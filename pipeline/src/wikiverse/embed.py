"""Stage 5: FastRP node embeddings from link structure.

FastRP (Chen et al. 2019): project a random matrix through a few steps of the
normalized adjacency. Nodes with overlapping multi-hop neighborhoods (i.e. the
same topic) end up with similar vectors. It's just sparse matmuls, so it scales
to enwiki without a GPU.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import scipy.sparse as sp

from .config import Dump
from .graph import load_graph, topical_adjacency


def _row_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def fastrp(w: sp.csr_matrix, dim: int, weights: tuple[float, ...], beta: float, seed: int) -> np.ndarray:
    n = w.shape[0]
    deg = np.asarray(w.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    s = (sp.diags(inv.astype(np.float32)) @ w).tocsr()  # random-walk transition matrix

    rng = np.random.default_rng(seed)
    r = rng.standard_normal((n, dim), dtype=np.float32) / np.sqrt(dim)
    # Scale each node's random vector by degree^beta (beta < 0 shrinks hubs' influence).
    r *= np.power(np.maximum(deg, 1e-9), beta, dtype=np.float64).astype(np.float32)[:, None]

    emb = np.zeros((n, dim), dtype=np.float32)
    cur = r
    for k, wk in enumerate(weights):
        if k > 0:
            cur = _row_normalize(s @ cur)
        if wk:
            emb += wk * (cur if k > 0 else _row_normalize(cur))
    return emb


def build_embedding(dump: Dump, dim: int = 512, seed: int = 42) -> None:
    t0 = time.time()
    g = load_graph(dump)
    w = topical_adjacency(g)
    # dim 512 (was 128): less random-projection noise; clearly better neighbour scores in `wikiverse score`.
    emb = fastrp(w, dim=dim, weights=(0.0, 1.0, 1.0, 1.0), beta=-0.5, seed=seed)

    # Disambiguation pages: average of the pages they link to.
    a = g.adjacency()
    dis = np.flatnonzero(g.is_disambig)
    emb[dis] = a[dis] @ emb

    # Anything still empty (isolated nodes): random direction.
    empty = np.linalg.norm(emb, axis=1) == 0
    emb[empty] = np.random.default_rng(seed + 1).standard_normal((empty.sum(), dim), dtype=np.float32)
    emb = _row_normalize(emb)

    out = dump.build_dir / "embed"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fastrp.npy", emb)
    print(f"fastrp {emb.shape}, {empty.sum():,} isolated nodes randomized ({time.time() - t0:.0f}s)", file=sys.stderr)

    # Sanity check: nearest neighbors of a few well-known articles.
    index = {t: i for i, t in enumerate(g.titles)}
    for probe in ("Photosynthesis", "Albert Einstein", "Association football", "Jazz", "Japan"):
        if probe in index:
            sims = emb @ emb[index[probe]]
            nn = np.argsort(-sims)[1:9]
            print(f"  {probe}: {', '.join(g.titles[i] for i in nn)}", file=sys.stderr)
