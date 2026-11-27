"""Bidirectional BFS must match a reference single-source BFS on random digraphs."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from wikiverse.pathfind import PathFinder


def _random_digraph(n: int, avg_degree: float, seed: int):
    rng = np.random.default_rng(seed)
    m = int(n * avg_degree)
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = src != dst
    a = sp.csr_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n))
    a.data[:] = 1
    a.sum_duplicates()
    a.data[:] = 1
    at = a.T.tocsr()
    finder = PathFinder(a.indptr, a.indices.astype(np.uint32), at.indptr, at.indices.astype(np.uint32))
    return a, finder


@pytest.mark.parametrize("n,avg_degree,seed", [(300, 1.2, 0), (2000, 3.0, 1), (2000, 8.0, 2), (50, 0.5, 3)])
def test_matches_reference_bfs(n, avg_degree, seed):
    a, finder = _random_digraph(n, avg_degree, seed)
    rng = np.random.default_rng(seed + 100)
    sources = rng.integers(0, n, 25)
    ref = shortest_path(a, unweighted=True, directed=True, indices=sources)
    for row, s in enumerate(sources):
        for t in rng.integers(0, n, 40):
            res = finder.shortest_path(int(s), int(t))
            expected = ref[row, t]
            if np.isinf(expected):
                assert res.path is None
                continue
            assert res.path is not None, (s, t)
            assert len(res.path) - 1 == expected, (s, t, res.path)
            assert res.path[0] == s and res.path[-1] == t
            for u, v in zip(res.path, res.path[1:]):
                assert a[u, v] == 1, f"{u}->{v} is not an edge"


def test_same_node_and_bounds():
    _, finder = _random_digraph(10, 2.0, 0)
    assert finder.shortest_path(3, 3).path == [3]
    with pytest.raises(ValueError):
        finder.shortest_path(0, 10)
