"""Stage 1: dump XML -> pages / redirects / raw links as Parquet parts.

The multistream dump is a concatenation of independent bz2 streams (~100 pages
each) and the index file gives every stream's byte offset, so we can split the
file into byte ranges and parse them in parallel worker processes. Each worker
writes its own Parquet part; nothing large passes back to the parent.
"""

from __future__ import annotations

import bz2
import gzip
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import Dump
from .wikitext import TitleNormalizer, extract_links

CHUNK_BYTES = 8 << 20  # compressed bytes per worker task

PAGES_SCHEMA = pa.schema([("page_id", pa.int64()), ("title", pa.string()), ("text_len", pa.int32())])
REDIRECTS_SCHEMA = pa.schema([("page_id", pa.int64()), ("title", pa.string()), ("target", pa.string())])
LINKS_SCHEMA = pa.schema(
    [("page_id", pa.int64()), ("target", pa.string()), ("ord", pa.int32()), ("in_lead", pa.bool_())]
)


def read_stream_offsets(index_path: Path) -> list[int]:
    offsets: set[int] = set()
    with bz2.open(index_path, "rt", encoding="utf-8") as f:
        for line in f:
            offsets.add(int(line.split(":", 1)[0]))
    return sorted(offsets)


def read_namespaces(articles_path: Path, first_offset: int) -> dict[str, int]:
    """The first bz2 stream holds only the <siteinfo> header."""
    with open(articles_path, "rb") as f:
        header = bz2.decompress(f.read(first_offset)).decode("utf-8")
    start = header.index("<siteinfo>")
    end = header.index("</siteinfo>") + len("</siteinfo>")
    siteinfo = ET.fromstring(header[start:end])
    return {(ns.text or ""): int(ns.get("key")) for ns in siteinfo.iter("namespace") if ns.text}


def make_chunks(offsets: list[int], file_size: int) -> list[tuple[int, int]]:
    bounds = offsets + [file_size]
    chunks, start = [], bounds[0]
    for b in bounds[1:]:
        if b - start >= CHUNK_BYTES or b == file_size:
            chunks.append((start, b))
            start = b
    return chunks


_normalize: TitleNormalizer | None = None


def _init_worker(namespaces: dict[str, int]) -> None:
    global _normalize
    _normalize = TitleNormalizer(namespaces)


def _parse_chunk(task: tuple[str, int, int, str, int]) -> dict[str, int]:
    articles_path, start, end, out_dir, part = task
    normalize = _normalize
    with open(articles_path, "rb") as f:
        f.seek(start)
        xml = bz2.decompress(f.read(end - start)).decode("utf-8")
    xml = xml.replace("</mediawiki>", "")
    root = ET.fromstring(f"<pages>{xml}</pages>")

    pages = {k: [] for k in PAGES_SCHEMA.names}
    redirects = {k: [] for k in REDIRECTS_SCHEMA.names}
    links = {k: [] for k in LINKS_SCHEMA.names}

    for page in root.iterfind("page"):
        if page.findtext("ns") != "0":
            continue
        page_id = int(page.findtext("id"))
        title = page.findtext("title")
        redirect = page.find("redirect")
        if redirect is not None:
            redirects["page_id"].append(page_id)
            redirects["title"].append(title)
            redirects["target"].append(normalize(redirect.get("title", "")))
            continue
        text = page.findtext("revision/text") or ""
        pages["page_id"].append(page_id)
        pages["title"].append(title)
        pages["text_len"].append(len(text))
        for target, ordinal, in_lead in extract_links(text, normalize):
            links["page_id"].append(page_id)
            links["target"].append(target)
            links["ord"].append(ordinal)
            links["in_lead"].append(in_lead)

    out = Path(out_dir)
    name = f"part-{part:05d}.parquet"
    pq.write_table(pa.table(pages, schema=PAGES_SCHEMA), out / "pages" / name)
    pq.write_table(pa.table(redirects, schema=REDIRECTS_SCHEMA), out / "redirects" / name)
    pq.write_table(pa.table(links, schema=LINKS_SCHEMA), out / "links" / name)
    return {"pages": len(pages["page_id"]), "redirects": len(redirects["page_id"]), "links": len(links["page_id"])}


_DISAMBIG_RE = re.compile(rb"\((\d+),'disambiguation',")


def read_disambiguation(page_props_path: Path) -> list[int]:
    ids: list[int] = []
    # Rows may be packed into one INSERT line or one-per-line; scan everything.
    with gzip.open(page_props_path, "rb") as f:
        for line in f:
            ids.extend(int(m) for m in _DISAMBIG_RE.findall(line))
    return ids


def parse(dump: Dump, workers: int | None = None) -> None:
    out = dump.build_dir / "parse"
    if out.exists():
        shutil.rmtree(out)
    for sub in ("pages", "redirects", "links"):
        (out / sub).mkdir(parents=True)

    articles = dump.raw("articles")
    offsets = read_stream_offsets(dump.raw("index"))
    namespaces = read_namespaces(articles, offsets[0])
    (out / "namespaces.json").write_text(json.dumps(namespaces, indent=1, ensure_ascii=False))

    chunks = make_chunks(offsets, articles.stat().st_size)
    tasks = [(str(articles), s, e, str(out), i) for i, (s, e) in enumerate(chunks)]
    workers = workers or os.cpu_count()
    print(f"parsing {len(offsets):,} streams in {len(tasks)} chunks with {workers} workers", file=sys.stderr)

    t0 = time.time()
    totals = {"pages": 0, "redirects": 0, "links": 0}
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(namespaces,)) as ex:
        for i, counts in enumerate(ex.map(_parse_chunk, tasks), 1):
            for k, v in counts.items():
                totals[k] += v
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} chunks, {totals['pages']:,} pages, "
                      f"{totals['links']:,} links, {time.time() - t0:.0f}s", file=sys.stderr)

    disambig = read_disambiguation(dump.raw("page_props"))
    pq.write_table(pa.table({"page_id": pa.array(disambig, pa.int64())}), out / "disambig.parquet")
    totals["disambiguation_props"] = len(disambig)
    totals["seconds"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(totals, indent=1))
    print(json.dumps(totals), file=sys.stderr)
