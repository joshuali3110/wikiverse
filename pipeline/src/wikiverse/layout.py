"""Stage 6: embeddings -> 3D positions with UMAP.

At simplewiki scale we UMAP every node directly. For enwiki this becomes the
landmark approach (UMAP the top nodes, place the rest near their neighbors).

Template clones (e.g. French communes whose only links are their department,
region and France) get near-identical embeddings. Left in, each clone group
fills its own UMAP neighbourhoods, gets cut off from the rest of the kNN graph,
and is scattered far out at an arbitrary distance. So clones are collapsed into
one representative before UMAP, then put back as a small ball around it.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import scipy.sparse as sp

from .config import Dump

# n_neighbors / min_dist chosen with `wikiverse score` (2026-12-05): vs the old 25 / 0.25 they keep
# more of each article's strongest links nearby, especially for broad articles and in the core.
MEDIAN_RADIUS = 500.0  # median distance from the center, in world units
CLONE_COSINE = 0.98  # nodes this similar to a near neighbour are merged into one clone group
CLONE_K = 16  # neighbours checked per node when finding clones
CLONE_BALL = 0.6  # clone ball sigma = CLONE_BALL * median nearest-neighbour gap * size^(1/3)
CORE_GAMMA = 0.85  # radial power inside the median radius: < 1 loosens the core (1 = off)


def spread_core(pos: np.ndarray, gamma: float = CORE_GAMMA) -> np.ndarray:
    """Push the core outward along each star's direction; leave the outskirts alone.

    Inside the median radius, r -> median * (r / median)^gamma, which stretches every
    neighbourhood by the same radial/tangential ratio (gamma). Outside it, r is
    unchanged, so far-out galaxies keep their distance. A smooth blend joins the two.
    Directions and the radial order of stars are preserved.
    """
    c = np.median(pos, axis=0)
    v = pos - c
    r = np.linalg.norm(v, axis=1)
    med = np.median(r)
    x = r / med
    h = 1.0 / (1.0 + x**6)  # ~1 in the core, ~0 beyond the median radius
    x_new = h * x**gamma + (1.0 - h) * x
    return c + v * (x_new / np.maximum(x, 1e-12))[:, None]


def find_clone_groups(emb: np.ndarray, threshold: float = CLONE_COSINE, k: int = CLONE_K) -> np.ndarray:
    """Group id per node; nodes linked by a near-neighbour cosine >= threshold share a group."""
    from pynndescent import NNDescent
    from scipy.sparse.csgraph import connected_components

    n = len(emb)
    idx, dist = NNDescent(emb, metric="cosine", n_neighbors=k, random_state=0, low_memory=True).neighbor_graph
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    keep = (1.0 - dist.ravel() >= threshold) & (rows != cols)
    a = sp.coo_matrix((np.ones(keep.sum(), dtype=np.int8), (rows[keep], cols[keep])), shape=(n, n))
    return connected_components(a, directed=False)[1]


def build_layout(dump: Dump, n_neighbors: int = 15, min_dist: float = 0.1, seed: int | None = None) -> None:
    import umap  # slow import (numba)
    from scipy.spatial import cKDTree

    t0 = time.time()
    emb = np.load(dump.build_dir / "embed" / "fastrp.npy")

    groups = find_clone_groups(emb)
    _, rep_of, size = np.unique(groups, return_inverse=True, return_counts=True)
    reps = np.zeros((len(size), emb.shape[1]), dtype=np.float32)
    np.add.at(reps, rep_of, emb)
    reps /= np.linalg.norm(reps, axis=1, keepdims=True)
    print(f"clones: {(size[rep_of] > 1).sum():,} nodes in {(size > 1).sum():,} groups (largest {size.max()}); "
          f"UMAP on {len(reps):,} points", file=sys.stderr)

    reducer = umap.UMAP(
        n_components=3, n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine",
        random_state=seed, low_memory=True, verbose=True,
    )
    rep_pos = reducer.fit_transform(reps).astype(np.float64)

    # Clones: a Gaussian ball around their representative, sized so the ball's
    # density is on the order of the surrounding layout's.
    gap = np.median(cKDTree(rep_pos).query(rep_pos, k=2)[0][:, 1])
    sigma = CLONE_BALL * gap * np.cbrt(size[rep_of])
    jitter = np.random.default_rng(0 if seed is None else seed).standard_normal((len(emb), 3))
    pos = rep_pos[rep_of] + np.where((size[rep_of] > 1)[:, None], jitter * sigma[:, None], 0.0)

    pos = spread_core(pos)
    pos -= np.median(pos, axis=0)
    pos *= MEDIAN_RADIUS / np.median(np.linalg.norm(pos, axis=1))

    out = dump.build_dir / "layout"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "positions.npy", pos.astype(np.float32))
    np.save(out / "clone_group.npy", rep_of.astype(np.int32))
    print(f"layout {pos.shape} in {time.time() - t0:.0f}s", file=sys.stderr)
