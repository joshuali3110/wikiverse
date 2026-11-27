"""Stage 0: download dump files and verify their md5 checksums."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from .config import FILES, Dump

USER_AGENT = "wikiverse-pipeline/0.1 (personal data visualization project)"
CHUNK = 1 << 20


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=60)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(CHUNK * 8):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    with _open(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.0
        while block := resp.read(CHUNK):
            out.write(block)
            done += len(block)
            if total and done / total >= next_report:
                print(f"  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", file=sys.stderr)
                next_report += 0.1
    tmp.rename(dest)


def fetch(dump: Dump) -> None:
    dump.raw_dir.mkdir(parents=True, exist_ok=True)
    with _open(dump.url("md5sums.txt")) as resp:
        sums = {}
        for line in resp.read().decode().splitlines():
            if line.strip():
                digest, fname = line.split()
                sums[fname] = digest

    for role in FILES:
        dest = dump.raw(role)
        expected = sums.get(dest.name)
        if expected is None:
            raise RuntimeError(f"{dest.name} not listed in md5sums for {dump.name}")
        if dest.exists() and _md5(dest) == expected:
            print(f"ok (cached) {dest.name}")
            continue
        print(f"downloading {dest.name}")
        _download(dump.url(FILES[role]), dest)
        actual = _md5(dest)
        if actual != expected:
            dest.unlink()
            raise RuntimeError(f"md5 mismatch for {dest.name}: {actual} != {expected}")
        print(f"ok {dest.name}")
