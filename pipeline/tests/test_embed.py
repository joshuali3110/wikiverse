"""Blocked FastRP must match the dense formula it replaces."""

import numpy as np
import pytest
import scipy.sparse as sp

from wikiverse.embed import fastrp_blocks


def _rownorm(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, n, out=np.zeros_like(m), where=n > 0)


def _dense_fastrp(w, r, weights):
    """The pre-2026-12-10 implementation: random-walk matrix D^-1 W, row-normalized every hop."""
    deg = np.asarray(w.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    s = (sp.diags(inv) @ w).tocsr()
    emb = np.zeros_like(r)
    cur = r
    for k, wk in enumerate(weights):
        if k > 0:
            cur = _rownorm(s @ cur)
        if wk:
            emb += wk * (cur if k > 0 else _rownorm(cur))
    return emb


def _random_topical(n, avg_degree, seed):
    rng = np.random.default_rng(seed)
    m = int(n * avg_degree)
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = src != dst
    a = sp.coo_matrix((rng.uniform(0.05, 3.0, keep.sum()), (src[keep], dst[keep])), shape=(n, n)).tocsr()
    return (a + a.T).tocsr()  # symmetric, weighted, with some isolated nodes at low degree


@pytest.mark.parametrize("weights", [(0.0, 1.0, 1.0, 1.0), (1.0, 0.5, 0.0, 2.0), (0.0, 1.0)])
@pytest.mark.parametrize("block,threads", [(3, 1), (4, 3), (16, 2)])
def test_matches_dense(weights, block, threads):
    n, dim = 400, 21
    w = _random_topical(n, 1.5, seed=7)
    r = np.random.default_rng(1).standard_normal((n, dim)).astype(np.float64)
    out = np.full((n, dim), np.nan)

    def sink(j0, j1, cols):
        out[:, j0:j1] = cols

    fastrp_blocks(w, dim, weights, lambda j0, j1: r[:, j0:j1], sink, block=block, threads=threads)
    ref = _dense_fastrp(w, r, weights)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)
