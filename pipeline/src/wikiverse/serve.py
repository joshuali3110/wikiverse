"""Local dev server: the viewer, its data bundle, and the path-search API.

  GET /                       -> redirect to /viewer/
  GET /viewer/...             -> static viewer files
  GET /data/build/...         -> static data bundles
  GET /api/path?from=&to=     -> shortest path (node idx or exact title for each end)

Only /viewer/ and /data/build/ are served statically; nothing else in the repo is exposed.
"""

from __future__ import annotations

import json
import sys
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pyarrow.parquet as pq

from .config import REPO_ROOT, Dump
from .pathfind import PathFinder

STATIC_PREFIXES = ("/viewer/", "/data/build/")


class _State:
    def __init__(self, dump: Dump):
        t0 = time.time()
        self.dump = dump
        self.finder = PathFinder.load(dump)
        self.titles: list[str] = pq.read_table(dump.build_dir / "graph" / "nodes.parquet", columns=["title"])[
            "title"
        ].to_pylist()
        self.index = {t: i for i, t in enumerate(self.titles)}
        print(f"loaded {dump.name}: {self.finder.n:,} nodes in {time.time() - t0:.1f}s", file=sys.stderr)

    def resolve(self, value: str) -> int:
        if value.isdigit():
            i = int(value)
            if i < self.finder.n:
                return i
        if value in self.index:
            return self.index[value]
        raise KeyError(value)

    def degree(self, i: int, direction: str) -> int:
        off = self.finder.out_offsets if direction == "out" else self.finder.in_offsets
        return int(off[i + 1] - off[i])


class Handler(SimpleHTTPRequestHandler):
    state: _State  # set on a subclass by serve()

    def end_headers(self) -> None:
        # Static files: make the browser revalidate every time (cheap 304 via Last-Modified),
        # so a re-exported bundle shows up on a normal reload instead of a heuristically cached copy.
        if urlparse(self.path).path.startswith(STATIC_PREFIXES):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/viewer/")
            self.end_headers()
        elif url.path == "/api/path":
            self._path(parse_qs(url.query))
        elif url.path.startswith(STATIC_PREFIXES):
            super().do_GET()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _path(self, qs: dict[str, list[str]]) -> None:
        st = self.state
        dump = qs.get("dump", [st.dump.name])[0]
        if dump != st.dump.name:
            return self._json(400, {"error": f"server has {st.dump.name} loaded, not {dump}"})
        if "from" not in qs or "to" not in qs:
            return self._json(400, {"error": "usage: /api/path?from=<title or idx>&to=<title or idx>"})
        try:
            source = st.resolve(qs["from"][0])
            target = st.resolve(qs["to"][0])
        except KeyError as err:
            return self._json(404, {"error": f"unknown article: {err.args[0]}"})
        res = st.finder.shortest_path(source, target)
        body = {
            "from": source,
            "to": target,
            "path": res.path,
            "titles": [st.titles[i] for i in res.path] if res.path else None,
            "hops": len(res.path) - 1 if res.path else None,
            "explored": res.explored,
            "ms": round(res.seconds * 1000, 2),
        }
        if res.path is None:
            if st.degree(source, "out") == 0:
                body["reason"] = f"“{st.titles[source]}” has no outgoing links."
            elif st.degree(target, "in") == 0:
                body["reason"] = f"Nothing links to “{st.titles[target]}”."
            else:
                body["reason"] = f"No chain of links leads from “{st.titles[source]}” to “{st.titles[target]}”."
        self._json(200, body)

    def log_message(self, fmt: str, *args) -> None:
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)


def serve(dump: Dump, host: str = "127.0.0.1", port: int = 8765) -> None:
    state = _State(dump)
    handler = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer((host, port), partial(handler, directory=str(REPO_ROOT)))
    print(f"serving http://{host}:{port}/viewer/  (Ctrl-C to stop)", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
