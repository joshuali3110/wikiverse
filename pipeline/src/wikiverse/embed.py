"""Stage 5: FastRP node embeddings from link structure.

FastRP (Chen et al. 2019): project a random matrix through a few steps of the
normalized adjacency. Nodes with overlapping multi-hop neighborhoods (i.e. the
same topic) end up with similar vectors. It's just sparse matmuls, so it scales
to enwiki without a GPU.

Memory: a dense n x 512 float32 matrix is 14GB at enwiki scale, and the plain
version holds about four of them. So it's computed in column blocks instead.
Each hop's row normalization is the only step that mixes columns, and it's just
a per-row scale. A cheap pass per hop collects those row norms first, then a
final pass computes each block through all hops with the norms known. Blocks
run in parallel threads (scipy's sparse matmul releases the GIL) and land in a
column-major temp file, which is turned into the row-major output at the end.
Peak RAM is the graph plus a few n x 16 blocks per thread.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from .config import Dump
from .graph import load_graph, topical_adjacency

BLOCK = 16  # columns per block; narrower blocks make the sparse matmul ~2x slower per column
MEM_GB = 6.0  # working memory for blocks; sets the thread count at enwiki scale
ROW_CHUNK = 100_000  # rows per step when writing the row-major output


def _inv(norm_sq: np.ndarray) -> np.ndarray:
    norm = np.sqrt(norm_sq, dtype=np.float32)
    return np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)


def fastrp_blocks(
    w: sp.csr_matrix,
    dim: int,
    weights: tuple[float, ...],
    rand_cols: Callable[[int, int], np.ndarray],
    sink: Callable[[int, int, np.ndarray], None],
    block: int = BLOCK,
    threads: int = 1,
) -> None:
    """Unnormalized FastRP sum, handed to `sink(j0, j1, columns)` one column block at a time.

    Same result as the dense form, cur_0 = R, cur_k = rownorm(D^-1 W cur_{k-1}),
    emb = sum_k weights[k] * rownorm(cur_k). D^-1 is dropped: a positive per-row scale
    is undone by the row normalization. `rand_cols(j0, j1)` returns columns j0..j1 of R
    and must be deterministic, because each block is regenerated once per pass.
    """
    starts = list(range(0, dim, block))
    spans = [(j0, min(j0 + block, dim)) for j0 in starts]
    inv: list[np.ndarray | None] = [None] * len(weights)  # 1 / row norm of each hop's raw product

    def run(span: tuple[int, int], depth: int, final: bool) -> np.ndarray | None:
        j0, j1 = span
        cur = rand_cols(j0, j1).astype(np.float32, copy=False)
        if not final and depth == 0:
            return np.einsum("ij,ij->i", cur, cur)
        acc = weights[0] * cur * inv[0][:, None] if final and weights[0] else None
        for k in range(1, depth + 1):
            raw = np.asarray(w @ cur, dtype=np.float32)
            if not final and k == depth:
                return np.einsum("ij,ij->i", raw, raw)
            raw *= inv[k][:, None]
            cur = raw
            if weights[k]:
                acc = weights[k] * cur if acc is None else acc + weights[k] * cur
        sink(j0, j1, acc if acc is not None else np.zeros_like(cur))
        return None

    last = len(weights) - 1
    with ThreadPoolExecutor(max(1, threads)) as ex:
        # Norm passes: hop 0 only matters if its own term is used; every later hop feeds the next.
        for depth in range(0 if weights[0] else 1, last + 1):
            total = None
            for part in ex.map(lambda s: run(s, depth, False), spans):
                total = part if total is None else total + part
            inv[depth] = _inv(total)
        list(ex.map(lambda s: run(s, last, True), spans))


def _column_rng(n: int, seed: int, scale: np.ndarray) -> Callable[[int, int], np.ndarray]:
    """Random projection columns, one seeded stream per column, so the result doesn't depend on the block size."""

    def cols(j0: int, j1: int) -> np.ndarray:
        out = np.empty((n, j1 - j0), dtype=np.float32)
        for t, j in enumerate(range(j0, j1)):
            out[:, t] = np.random.default_rng([seed, j]).standard_normal(n, dtype=np.float32)
        out *= scale[:, None]
        return out

    return cols


def build_embedding(dump: Dump, dim: int = 512, seed: int = 42, mem_gb: float = MEM_GB) -> None:
    t0 = time.time()
    g = load_graph(dump)
    w = topical_adjacency(g)
    n = g.n
    # Each thread holds about three n x BLOCK float32 arrays.
    threads = int(max(1, min(os.cpu_count() or 1, mem_gb * 1e9 // (3 * 4 * n * BLOCK))))

    # Random vectors scaled by degree^-0.5, so hubs' own vectors count for less.
    deg = np.asarray(w.sum(axis=1)).ravel()
    scale = (np.power(np.maximum(deg, 1e-9), -0.5) / np.sqrt(dim)).astype(np.float32)

    # Disambiguation pages: average of the pages they link to (applied per column block,
    # before normalization, which is column-separable like everything else here).
    dis = np.flatnonzero(g.is_disambig)
    a_dis = g.adjacency()[dis]
    del g.out_targets, g.in_sources  # not needed past this point; big at enwiki scale

    out_dir = dump.build_dir / "embed"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / "fastrp.cols.tmp.npy"
    cols = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(n, dim), fortran_order=True)
    norm_sq = np.zeros(n, dtype=np.float64)
    lock = threading.Lock()

    def sink(j0: int, j1: int, block: np.ndarray) -> None:
        if len(dis):
            block[dis] = a_dis @ block
        part = np.einsum("ij,ij->i", block, block)
        cols[:, j0:j1] = block
        with lock:
            norm_sq[:] += part

    # dim 512 (was 128): less random-projection noise; clearly better neighbour scores in `wikiverse score`.
    fastrp_blocks(w, dim, (0.0, 1.0, 1.0, 1.0), _column_rng(n, seed, scale), sink, threads=threads)
    cols.flush()
    t_fastrp = time.time() - t0

    # Anything still empty (isolated nodes): random direction. Then unit rows, written row-major.
    empty = norm_sq == 0
    rand_rows = np.random.default_rng(seed + 1).standard_normal((int(empty.sum()), dim), dtype=np.float32)
    rand_at = np.cumsum(empty) - 1  # row of rand_rows for each empty node
    out = np.lib.format.open_memmap(out_dir / "fastrp.npy", mode="w+", dtype=np.float32, shape=(n, dim))
    for r0 in range(0, n, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, n)
        rows = np.ascontiguousarray(cols[r0:r1])
        e = np.flatnonzero(empty[r0:r1])
        rows[e] = rand_rows[rand_at[r0 + e]]
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        out[r0:r1] = np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)
    out.flush()
    del cols
    tmp_path.unlink()
    print(f"fastrp ({n:,}, {dim}), {threads} threads x {BLOCK} columns, {empty.sum():,} isolated nodes randomized "
          f"(fastrp {t_fastrp:.0f}s, total {time.time() - t0:.0f}s)", file=sys.stderr)

    # Sanity check: nearest neighbors of a few well-known articles.
    index = {t: i for i, t in enumerate(g.titles)}
    for probe in ("Photosynthesis", "Albert Einstein", "Association football", "Jazz", "Japan"):
        if probe in index:
            sims = out @ out[index[probe]]
            nn = np.argsort(-sims)[1:9]
            print(f"  {probe}: {', '.join(g.titles[i] for i in nn)}", file=sys.stderr)
