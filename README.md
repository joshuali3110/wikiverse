# wikiverse

A 3D, outer-space-style map of the Wikipedia link graph.

## Pipeline

The offline pipeline lives in `pipeline/`. Its outputs go to `data/`, which is gitignored.

```sh
cd pipeline
uv run wikiverse fetch      # download the dump into data/raw/<wiki>-<date>/ and verify md5s
uv run wikiverse parse      # wikitext -> pages / redirects / body links (parallel, multistream)
uv run wikiverse graph      # resolve redirects -> nodes.parquet, edges.parquet, CSR .npy arrays
uv run wikiverse metrics    # PageRank
uv run wikiverse communities  # recursive Leiden hierarchy (4 levels)
uv run wikiverse embed      # FastRP embeddings on the hub-down-weighted undirected graph
uv run wikiverse layout     # collapse template clones, UMAP -> 3D positions
uv run wikiverse export     # flat binary bundle for the prototype viewer
uv run wikiverse all --from metrics   # run everything from a stage onward
uv run wikiverse inspect "Photosynthesis"
uv run wikiverse score --embedding   # layout quality: neighbour preservation, colour agreement, core density
```

The default dump is `simplewiki-20261101`. Use `--wiki enwiki --date YYYYMMDD` to run on English Wikipedia.

| Stage | Output (`data/build/<dump>/`) |
|---|---|
| parse | `parse/{pages,redirects,links}/part-*.parquet`, `disambig.parquet`, `namespaces.json` |
| graph | `graph/nodes.parquet` (idx, page_id, title, text_len, is_disambig, out_deg, in_deg), `graph/edges.parquet` (src, dst, ord, in_lead), `graph/{out,in}_{offsets,targets,sources}.npy` |
| metrics | `metrics/pagerank.npy` |
| communities | `communities/membership.npy` (int32[levels, n]), `communities/communities.parquet` |
| embed | `embed/fastrp.npy` (float32[n, 512]) |
| layout | `layout/positions.npy` (float32[n, 3], median radius 500), `layout/clone_group.npy` (int32[n], template-clone group per node) |
| export | `viewer/*` (positions, colors, sizes, CSR links, titles, meta.json) |

Edges are links written in the article's own wikitext: prose, infobox fields, lists and `{{Main}}`/`{{See also}}`. Links that templates add (navboxes, sidebars, flags) are left out, as are links inside `<ref>` citations.

## Prototype viewer and path search

```sh
cd pipeline
uv run wikiverse serve            # http://127.0.0.1:8765/viewer/  (viewer + data + path API)
```

`serve` loads the graph's CSR arrays and serves three things: `/viewer/`, `/data/build/`, and `GET /api/path?from=<title|idx>&to=<title|idx>`. That endpoint returns the shortest chain of links using a bidirectional BFS, which takes under a millisecond on simplewiki. A plain static server still runs the viewer, but path search then shows a "start the API server" message.

Viewer URL params:
- `?article=Jazz` selects an article and flies to it.
- `?from=Jazz&to=Photosynthesis` runs a path search on load.
- `?bloom=1` starts with bloom on (it is off by default; press B to toggle).
- `?dump=<wiki>-<date>` loads a different bundle.

Keys: `/` search, `Esc` clear selection, `L` labels, `B` bloom, `I` in-link arcs, `P` path panel. You can tune the visuals in the `STYLE` block at the top of `viewer/main.js`.

This viewer loads the whole graph at once, which works for simplewiki. Running enwiki needs octree tiles and sharded adjacency data.

## Tests

```sh
cd pipeline && uv run pytest -q
```
