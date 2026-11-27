"""Paths and naming for a single Wikipedia dump snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Pinned snapshot; bump manually when refreshing.
DEFAULT_WIKI = "simplewiki"
DEFAULT_DATE = "20261101"

# Repo root is three levels above this file: pipeline/src/wikiverse/config.py
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data"

# Dump files the pipeline needs, keyed by role.
FILES = {
    "articles": "pages-articles-multistream.xml.bz2",
    "index": "pages-articles-multistream-index.txt.bz2",
    "page_props": "page_props.sql.gz",
}


@dataclass(frozen=True)
class Dump:
    wiki: str
    date: str
    data_dir: Path = DEFAULT_DATA_DIR

    @property
    def name(self) -> str:
        return f"{self.wiki}-{self.date}"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / self.name

    @property
    def build_dir(self) -> Path:
        return self.data_dir / "build" / self.name

    def raw(self, role: str) -> Path:
        return self.raw_dir / f"{self.name}-{FILES[role]}"

    def url(self, filename_suffix: str) -> str:
        return f"https://dumps.wikimedia.org/{self.wiki}/{self.date}/{self.name}-{filename_suffix}"
