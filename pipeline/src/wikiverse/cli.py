"""Command-line entry point: `uv run wikiverse <stage>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DEFAULT_DATA_DIR, DEFAULT_DATE, DEFAULT_WIKI, Dump


def _inspect(dump: Dump, title: str, limit: int) -> None:
    import duckdb
    import numpy as np

    g = dump.build_dir / "graph"
    con = duckdb.connect()
    con.execute(f"CREATE VIEW nodes AS SELECT * FROM '{g}/nodes.parquet'")
    row = con.execute("SELECT idx, out_deg, in_deg, is_disambig FROM nodes WHERE title = ?", [title]).fetchone()
    if row is None:
        print(f"no article titled {title!r}")
        return
    idx, out_deg, in_deg, is_disambig = row
    print(f"{title}  (idx {idx}, {out_deg} out-links, {in_deg} in-links{', disambiguation' if is_disambig else ''})")
    for label, offsets_f, values_f, deg in (
        ("out", "out_offsets.npy", "out_targets.npy", out_deg),
        ("in", "in_offsets.npy", "in_sources.npy", in_deg),
    ):
        offsets = np.load(g / offsets_f, mmap_mode="r")
        values = np.load(g / values_f, mmap_mode="r")
        ids = values[offsets[idx] : offsets[idx + 1]][:limit].tolist()
        titles = dict(con.execute("SELECT idx, title FROM nodes WHERE idx IN (SELECT unnest(?))", [ids]).fetchall())
        shown = ", ".join(titles[i] for i in ids)
        print(f"  {label} ({deg}): {shown}{' ...' if deg > limit else ''}")


def main() -> None:
    p = argparse.ArgumentParser(prog="wikiverse")
    p.add_argument("--wiki", default=DEFAULT_WIKI)
    p.add_argument("--date", default=DEFAULT_DATE)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in STAGES.items():
        sub.add_parser(name, help=help_text)
    sa = sub.add_parser("all", help="run every stage in order")
    sa.add_argument("--from", dest="start", choices=list(STAGES), default="fetch", help="first stage to run")
    si = sub.add_parser("inspect", help="show an article's links")
    si.add_argument("title")
    si.add_argument("--limit", type=int, default=40)
    ss = sub.add_parser("serve", help="serve the viewer, data bundle, and path-search API")
    ss.add_argument("--host", default="127.0.0.1")
    ss.add_argument("--port", type=int, default=8765)
    sc = sub.add_parser("score", help="layout quality scores (neighbour preservation, colour agreement, core density)")
    sc.add_argument("--positions", help="positions .npy to score (default: the layout stage output)")
    sc.add_argument("--embedding", action="store_true", help="also score the FastRP embedding (cosine)")
    args = p.parse_args()

    dump = Dump(args.wiki, args.date, args.data_dir)
    if args.cmd == "score":
        from .score import run_score

        run_score(dump, args.positions, args.embedding)
        return
    if args.cmd == "inspect":
        _inspect(dump, args.title, args.limit)
        return
    if args.cmd == "serve":
        from .serve import serve

        serve(dump, args.host, args.port)
        return
    names = list(STAGES)
    todo = names[names.index(args.start):] if args.cmd == "all" else [args.cmd]
    for stage in todo:
        print(f"== {stage}", file=sys.stderr)
        _run_stage(stage, dump)


STAGES = {
    "fetch": "download and verify dump files",
    "parse": "dump XML -> pages/redirects/links parquet",
    "graph": "resolve links into a dense graph + CSR arrays",
    "metrics": "PageRank",
    "communities": "recursive Leiden community hierarchy",
    "embed": "FastRP node embeddings",
    "layout": "UMAP embeddings -> 3D positions",
    "export": "bundle a dataset for the prototype viewer",
}


def _run_stage(stage: str, dump: Dump) -> None:
    if stage == "fetch":
        from .fetch import fetch as run
    elif stage == "parse":
        from .parse import parse as run
    elif stage == "graph":
        from .graph import build_graph as run
    elif stage == "metrics":
        from .metrics import compute_metrics as run
    elif stage == "communities":
        from .communities import build_communities as run
    elif stage == "embed":
        from .embed import build_embedding as run
    elif stage == "layout":
        from .layout import build_layout as run
    elif stage == "export":
        from .export import export_viewer as run
    run(dump)


if __name__ == "__main__":
    main()
