"""Stage 7 (prototype): bundle everything into flat binary files for the viewer.

This is the "one big file" viewer format: fine for simplewiki (~45MB), replaced
by octree tiles + sharded adjacency for enwiki. All arrays are little-endian.
"""

from __future__ import annotations

import colorsys
import json
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq

from .config import Dump
from .graph import load_graph

GOLDEN = 0.618033988749895
LABEL_MIN_SIZE = {0: 400, 1: 250}  # communities big enough to get a floating label


def _wiki_base(wiki: str) -> str:
    lang = wiki.removesuffix("wiki")
    return f"https://{lang}.wikipedia.org/wiki/"


def _importance(pr: np.ndarray) -> np.ndarray:
    """PageRank -> 0..1 on a log scale (5th percentile .. max)."""
    lp = np.log(pr)
    lo, hi = np.percentile(lp, 5), lp.max()
    return ((lp - lo) / (hi - lo)).clip(0, 1)


def export_viewer(dump: Dump) -> None:
    b = dump.build_dir
    g = load_graph(dump)
    pos = np.load(b / "layout" / "positions.npy")
    pr = np.load(b / "metrics" / "pagerank.npy")
    membership = np.load(b / "communities" / "membership.npy")
    comms = pq.read_table(b / "communities" / "communities.parquet").to_pylist()
    imp = _importance(pr)

    # Color: hue per top-level community, nudged per level-1 sub-community so
    # galaxies have internal texture; brightness by importance.
    c0, c1 = membership[0], membership[1]
    n0 = int(c0.max()) + 1
    base_hue = (np.arange(n0) * GOLDEN) % 1.0
    jitter = ((np.maximum(c1, 0) * 0.37) % 1.0 - 0.5) * 0.06
    hue = np.where(c0 >= 0, base_hue[np.maximum(c0, 0)] + jitter, 0.0) % 1.0
    sat = np.where(c0 >= 0, 0.55, 0.0)
    val = 0.35 + 0.65 * imp
    rgb = np.array([colorsys.hsv_to_rgb(h, s, v) for h, s, v in zip(hue, sat, val)], dtype=np.float32)
    colors = (rgb * 255).round().astype(np.uint8)

    # Star diameter in world units (the layout radius is 1000).
    sizes = (1.2 + 14.0 * imp**2.2).astype(np.float32)

    out = b / "viewer"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pos.astype("<f4").tofile(out / "positions.f32")
    colors.tofile(out / "colors.u8")
    sizes.astype("<f4").tofile(out / "sizes.f32")
    g.out_offsets.astype("<u4").tofile(out / "out_offsets.u32")
    g.out_targets.astype("<u4").tofile(out / "out_targets.u32")
    g.in_offsets.astype("<u4").tofile(out / "in_offsets.u32")
    g.in_sources.astype("<u4").tofile(out / "in_sources.u32")
    c0.astype("<i4").tofile(out / "community0.i32")
    c1.astype("<i4").tofile(out / "community1.i32")
    (out / "titles.json").write_text(json.dumps(g.titles, ensure_ascii=False, separators=(",", ":")))

    communities = {0: {}, 1: {}}
    labels = []
    for r in comms:
        if r["level"] not in communities:
            continue
        communities[r["level"]][r["id"]] = r["label"]
        if r["size"] >= LABEL_MIN_SIZE[r["level"]]:
            members = membership[r["level"]] == r["id"]
            labels.append({"level": r["level"], "text": r["label"], "size": r["size"],
                           "pos": np.median(pos[members], axis=0).round(1).tolist()})

    meta = {
        "dump": dump.name,
        "n": g.n,
        "edges": int(len(g.out_targets)),
        "wiki_base": _wiki_base(dump.wiki),
        "communities": {str(k): {str(i): t for i, t in v.items()} for k, v in communities.items()},
        "labels": labels,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"viewer bundle: {total / 1e6:.0f} MB, {len(labels)} labels -> {out}", file=sys.stderr)
