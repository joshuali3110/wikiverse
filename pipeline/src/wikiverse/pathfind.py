"""Unweighted shortest paths on the directed link graph (Wikipedia-speedrun style).

Bidirectional BFS: forward along out-links from the source, backward along
in-links from the target, always expanding whichever frontier is cheaper (fewer
edges to scan). Each expansion processes a whole BFS level with vectorized numpy
ops, so a level touching millions of edges (hub pages at enwiki scale) is still
fast. Ties are broken deterministically (lowest node idx first).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import Dump


@dataclass
class PathResult:
    path: list[int] | None  # node idx sequence from source to target; None if unreachable
    explored: int  # nodes reached by either search
    seconds: float


def _gather(frontier: np.ndarray, offsets: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All (source, neighbor) pairs for the frontier, in CSR order."""
    starts = offsets[frontier]
    lens = offsets[frontier + 1] - starts
    total = int(lens.sum())
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    # Flattened index trick: position j in the output belongs to frontier element k
    # and maps to values[starts[k] + (j - block_start[k])].
    block_start = np.cumsum(lens) - lens
    pos = np.arange(total, dtype=np.int64) + np.repeat(starts - block_start, lens)
    return np.repeat(frontier, lens), values[pos].astype(np.int64)


class PathFinder:
    def __init__(self, out_offsets, out_targets, in_offsets, in_sources):
        self.out_offsets = np.asarray(out_offsets, dtype=np.int64)
        self.out_targets = out_targets
        self.in_offsets = np.asarray(in_offsets, dtype=np.int64)
        self.in_sources = in_sources
        self.n = len(self.out_offsets) - 1

    @classmethod
    def load(cls, dump: Dump) -> PathFinder:
        g = dump.build_dir / "graph"
        return cls(*(np.load(g / f) for f in ("out_offsets.npy", "out_targets.npy", "in_offsets.npy", "in_sources.npy")))

    def _cost(self, frontier: np.ndarray, offsets: np.ndarray) -> int:
        return int((offsets[frontier + 1] - offsets[frontier]).sum())

    def shortest_path(self, source: int, target: int) -> PathResult:
        t0 = time.perf_counter()
        if not (0 <= source < self.n and 0 <= target < self.n):
            raise ValueError(f"node idx out of range (n={self.n})")
        if source == target:
            return PathResult([source], 1, time.perf_counter() - t0)

        # dist = -1 means unseen. parent_f[x] = predecessor of x toward source;
        # parent_b[x] = successor of x toward target.
        dist_f = np.full(self.n, -1, dtype=np.int32)
        dist_b = np.full(self.n, -1, dtype=np.int32)
        parent_f = np.full(self.n, -1, dtype=np.int64)
        parent_b = np.full(self.n, -1, dtype=np.int64)
        dist_f[source] = 0
        dist_b[target] = 0
        front_f = np.array([source], dtype=np.int64)
        front_b = np.array([target], dtype=np.int64)
        explored = 2

        while front_f.size and front_b.size:
            forward = self._cost(front_f, self.out_offsets) <= self._cost(front_b, self.in_offsets)
            if forward:
                frontier, offsets, values = front_f, self.out_offsets, self.out_targets
                dist, parent, other = dist_f, parent_f, dist_b
            else:
                frontier, offsets, values = front_b, self.in_offsets, self.in_sources
                dist, parent, other = dist_b, parent_b, dist_f

            srcs, nbrs = _gather(frontier, offsets, values)
            unseen = dist[nbrs] == -1
            srcs, nbrs = srcs[unseen], nbrs[unseen]
            new, first = np.unique(nbrs, return_index=True)  # first discoverer wins
            dist[new] = dist[frontier[0]] + 1
            parent[new] = srcs[first]
            explored += new.size

            meet = new[other[new] >= 0]
            if meet.size:
                # A full level was expanded, so the best meeting node in it gives a shortest path.
                m = int(meet[np.argmin(other[meet])])
                return PathResult(self._reconstruct(m, parent_f, parent_b, source, target), explored,
                                  time.perf_counter() - t0)

            if forward:
                front_f = new
            else:
                front_b = new

        return PathResult(None, explored, time.perf_counter() - t0)

    @staticmethod
    def _reconstruct(meet: int, parent_f, parent_b, source: int, target: int) -> list[int]:
        head = [meet]
        while head[-1] != source:
            head.append(int(parent_f[head[-1]]))
        head.reverse()
        node = meet
        while node != target:
            node = int(parent_b[node])
            head.append(node)
        return head
