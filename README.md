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
uv run wikiverse layout     # UMAP -> 3D positions
uv run wikiverse export     # flat binary bundle for the prototype viewer
uv run wikiverse all --from metrics   # run everything from a stage onward
uv run wikiverse inspect "Photosynthesis"
```

The default dump is `simplewiki-20261101`. Use `--wiki enwiki --date YYYYMMDD` to run on English Wikipedia.

| Stage | Output (`data/build/<dump>/`) |
|---|---|
| parse | `parse/{pages,redirects,links}/part-*.parquet`, `disambig.parquet`, `namespaces.json` |
| graph | `graph/nodes.parquet` (idx, page_id, title, text_len, is_disambig, out_deg, in_deg), `graph/edges.parquet` (src, dst, ord, in_lead), `graph/{out,in}_{offsets,targets,sources}.npy` |
| metrics | `metrics/pagerank.npy` |
| communities | `communities/membership.npy` (int32[levels, n]), `communities/communities.parquet` |
| embed | `embed/fastrp.npy` (float32[n, 128]) |
| layout | `layout/positions.npy` (float32[n, 3], median radius 500) |
| export | `viewer/*` (positions, colors, sizes, CSR links, titles, meta.json) |

Edges are links written in the article's own wikitext: prose, infobox fields, lists and `{{Main}}`/`{{See also}}`. Links that templates add (navboxes, sidebars, flags) are left out, as are links inside `<ref>` citations.

## Prototype viewer

```sh
python3 -m http.server 8765 --bind 127.0.0.1   # from the repo root
open http://127.0.0.1:8765/viewer/
```

URL params: `?article=Jazz` selects an article and flies to it, `?bloom=1` starts with bloom on (it is off by default; press B to toggle), and `?dump=<wiki>-<date>` loads a different bundle. You can tune the visuals in the `STYLE` block at the top of `viewer/main.js`.

This viewer loads the whole graph at once, which works for simplewiki. Running enwiki needs octree tiles and sharded adjacency data.
