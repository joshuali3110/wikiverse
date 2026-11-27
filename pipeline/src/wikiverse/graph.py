"""Stage 2: resolve link titles (through redirects) into a dense directed graph.

Outputs in build/<dump>/graph/:
  nodes.parquet   idx, page_id, title, text_len, is_disambig, out_deg, in_deg
  edges.parquet   src, dst, ord, in_lead          (deduplicated, no self-loops)
  out_offsets.npy / out_targets.npy               CSR of out-links (article order)
  in_offsets.npy  / in_sources.npy                CSR of in-links
  stats.json
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass

import duckdb
import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

from .config import Dump

MAX_REDIRECT_HOPS = 5


def _csr(keys: np.ndarray, values: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Group `values` by `keys` (stable). Returns (offsets[n+1], values_sorted)."""
    order = np.argsort(keys, kind="stable")
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys, minlength=n), out=offsets[1:])
    return offsets, values[order].astype(np.uint32)


def build_graph(dump: Dump, memory_limit: str = "12GB") -> None:
    parse_dir = dump.build_dir / "parse"
    out = dump.build_dir / "graph"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tmp = dump.build_dir / "duckdb_tmp"

    t0 = time.time()
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'; SET temp_directory = '{tmp}'; SET preserve_insertion_order = false")
    con.execute(f"CREATE VIEW links AS SELECT * FROM read_parquet('{parse_dir}/links/*.parquet')")

    con.execute(f"""
        CREATE TABLE nodes AS
        SELECT (row_number() OVER (ORDER BY p.page_id) - 1)::INTEGER AS idx,
               p.page_id, p.title, p.text_len,
               d.page_id IS NOT NULL AS is_disambig
        FROM read_parquet('{parse_dir}/pages/*.parquet') p
        LEFT JOIN read_parquet('{parse_dir}/disambig.parquet') d USING (page_id)
    """)
    n = con.execute("SELECT count(*) FROM nodes").fetchone()[0]

    # title -> node idx, for articles and (transitively) redirects.
    con.execute("CREATE TABLE title_map AS SELECT title, idx FROM nodes")
    con.execute(f"""
        CREATE TABLE pending AS SELECT title, target
        FROM read_parquet('{parse_dir}/redirects/*.parquet') WHERE target IS NOT NULL
    """)
    n_redirects = con.execute("SELECT count(*) FROM pending").fetchone()[0]
    for _ in range(MAX_REDIRECT_HOPS):
        con.execute("""
            CREATE OR REPLACE TABLE resolved AS
            SELECT p.title, m.idx FROM pending p JOIN title_map m ON p.target = m.title
        """)
        if con.execute("SELECT count(*) FROM resolved").fetchone()[0] == 0:
            break
        con.execute("INSERT INTO title_map SELECT title, idx FROM resolved")
        con.execute("DELETE FROM pending WHERE title IN (SELECT title FROM resolved)")
    broken_redirects = con.execute("SELECT count(*) FROM pending").fetchone()[0]
    con.execute("CREATE TABLE page_idx AS SELECT page_id, idx FROM nodes")

    con.execute("""
        CREATE TABLE edges AS
        SELECT s.idx AS src, m.idx AS dst, min(l.ord) AS ord, arg_min(l.in_lead, l.ord) AS in_lead
        FROM links l
        JOIN page_idx s ON l.page_id = s.page_id
        JOIN title_map m ON l.target = m.title
        WHERE s.idx <> m.idx
        GROUP BY ALL
    """)
    raw_links = con.execute("SELECT count(*) FROM links").fetchone()[0]
    unresolved = con.execute("""
        SELECT count(*) FROM links l ANTI JOIN title_map m ON l.target = m.title
    """).fetchone()[0]

    arrays = con.execute("SELECT src, dst FROM edges ORDER BY src, ord").fetchnumpy()
    src = arrays["src"].astype(np.int64)
    dst = arrays["dst"].astype(np.int64)
    out_offsets, out_targets = _csr(src, dst, n)
    in_offsets, in_sources = _csr(dst, src, n)
    np.save(out / "out_offsets.npy", out_offsets)
    np.save(out / "out_targets.npy", out_targets)
    np.save(out / "in_offsets.npy", in_offsets)
    np.save(out / "in_sources.npy", in_sources)

    out_deg = np.diff(out_offsets).astype(np.int32)
    in_deg = np.diff(in_offsets).astype(np.int32)
    con.register("deg", {"idx": np.arange(n, dtype=np.int32), "out_deg": out_deg, "in_deg": in_deg})
    con.execute(f"""
        COPY (SELECT n.*, deg.out_deg, deg.in_deg FROM nodes n JOIN deg USING (idx) ORDER BY idx)
        TO '{out}/nodes.parquet' (FORMAT parquet)
    """)
    con.execute(f"COPY (SELECT * FROM edges ORDER BY src, ord) TO '{out}/edges.parquet' (FORMAT parquet)")

    top_in = con.execute("""
        SELECT n.title, deg.in_deg FROM nodes n JOIN deg USING (idx) ORDER BY deg.in_deg DESC LIMIT 25
    """).fetchall()
    stats = {
        "nodes": n,
        "disambiguation_nodes": con.execute("SELECT count(*) FROM nodes WHERE is_disambig").fetchone()[0],
        "redirects": n_redirects,
        "broken_redirects": broken_redirects,
        "raw_links": raw_links,
        "unresolved_links": unresolved,
        "edges": int(len(src)),
        "mean_out_degree": round(float(out_deg.mean()), 2),
        "nodes_no_out_links": int((out_deg == 0).sum()),
        "nodes_no_in_links": int((in_deg == 0).sum()),
        "isolated_nodes": int(((out_deg == 0) & (in_deg == 0)).sum()),
        "max_out_degree": int(out_deg.max()),
        "max_in_degree": int(in_deg.max()),
        "top_in_degree": top_in,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(stats, indent=1, ensure_ascii=False), file=sys.stderr)


# --- loading helpers for later stages -------------------------------------------


@dataclass
class Graph:
    n: int
    titles: list[str]
    is_disambig: np.ndarray  # bool[n]
    out_offsets: np.ndarray
    out_targets: np.ndarray
    in_offsets: np.ndarray
    in_sources: np.ndarray

    def adjacency(self) -> sp.csr_matrix:
        """Directed 0/1 adjacency, row = source."""
        data = np.ones(len(self.out_targets), dtype=np.float32)
        return sp.csr_matrix((data, self.out_targets, self.out_offsets), shape=(self.n, self.n))


def load_graph(dump: Dump) -> Graph:
    g = dump.build_dir / "graph"
    nodes = pq.read_table(g / "nodes.parquet", columns=["idx", "title", "is_disambig"])
    assert nodes["idx"].to_numpy()[-1] == len(nodes) - 1
    return Graph(
        n=len(nodes),
        titles=nodes["title"].to_pylist(),
        is_disambig=nodes["is_disambig"].to_numpy(),
        out_offsets=np.load(g / "out_offsets.npy"),
        out_targets=np.load(g / "out_targets.npy"),
        in_offsets=np.load(g / "in_offsets.npy"),
        in_sources=np.load(g / "in_sources.npy"),
    )


def topical_adjacency(g: Graph) -> sp.csr_matrix:
    """Symmetric weighted graph used for communities and embeddings.

    w(u,v) = (#directions linked) * idf(u) * idf(v), idf(x) = log(n / (1 + degree(x))).
    Hub edges (to "United States", years, ...) carry less topical signal, so they
    are down-weighted. Disambiguation pages are removed: their links span topics.
    """
    a = g.adjacency()
    s = (a + a.T).tocsr()
    deg = np.diff(s.indptr)
    idf = np.log(g.n / (1.0 + deg)).clip(min=0.05).astype(np.float32)
    idf[g.is_disambig] = 0.0
    d = sp.diags(idf)
    w = (d @ s @ d).tocsr()
    w.eliminate_zeros()
    return w
