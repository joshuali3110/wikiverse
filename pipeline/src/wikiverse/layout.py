"""Stage 6: embeddings -> 3D positions with UMAP.

At simplewiki scale we UMAP every node directly. For enwiki this becomes the
landmark approach (UMAP the top nodes, place the rest near their neighbors).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .config import Dump

# n_neighbors / min_dist chosen with `wikiverse score` (2026-12-05): vs the old 25 / 0.25 they keep
# more of each article's strongest links nearby, especially for broad articles and in the core.
MEDIAN_RADIUS = 500.0  # median distance from the center, in world units (outlier islands sit far beyond)


def build_layout(dump: Dump, n_neighbors: int = 15, min_dist: float = 0.1, seed: int | None = None) -> None:
    import umap  # slow import (numba)

    t0 = time.time()
    emb = np.load(dump.build_dir / "embed" / "fastrp.npy")
    reducer = umap.UMAP(
        n_components=3, n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine",
        random_state=seed, low_memory=True, verbose=True,
    )
    pos = reducer.fit_transform(emb).astype(np.float64)
    pos -= np.median(pos, axis=0)
    pos *= MEDIAN_RADIUS / np.median(np.linalg.norm(pos, axis=1))

    out = dump.build_dir / "layout"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "positions.npy", pos.astype(np.float32))
    print(f"layout {pos.shape} in {time.time() - t0:.0f}s", file=sys.stderr)
