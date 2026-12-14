"""A two-dimensional map of a collection from its embedding vectors, and a check of what it keeps.

`project` places every recording in the plane by t-SNE on its vector (PCA to 50 dimensions
first), so that recordings whose vectors are near each other, such as CLAP vectors of recordings
that sound alike, lie near each other on the map. t-SNE keeps local neighbourhoods and gives up
global distances: the axes mean nothing, and the position of one island relative to another is
not to be read.

`neighbour_check` measures what survives the step from many dimensions to two: the share of each
recording's nearest neighbours that stay its neighbours on the map, and, given a label such as a
genre tag, the share of neighbours with the same label in both spaces, against the same labels
shuffled. Given a group such as the album, it also counts the neighbours from the recording's
own group and the label agreement among the neighbours from other groups, since tracks of one
album share both a tag and a sound.

`collection_map` does all of this for a collection database with stored vectors
(`musiscape.collection.add_embeddings`) and writes a self-contained HTML page (zoom, search,
colour by genre, decade, tempo, mode or pulse, click to play when the audio is reachable), a
PNG and a JSON file of the check. The page loads nothing from the network.

Requires the ``map`` extra (``pip install musiscape[map]``): scikit-learn and DuckDB.
"""
from __future__ import annotations

import json
from collections import Counter
from importlib import resources
from pathlib import Path

import numpy as np

#: Colours for the named labels, in order of frequency; the rest are grey.
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#bcbd22", "#17becf", "#393b79", "#e7ba52", "#637939", "#ad494a", "#7b4173",
           "#3182bd", "#a55194"]


def _require(module: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("musiscape.soundmap needs the map extra: "
                          "pip install 'musiscape[map]'") from e


def project(vectors, *, perplexity: float = 50, pca_dims: int = 50, seed: int = 0,
            n_jobs: int = 8) -> np.ndarray:
    """Coordinates in the plane, one row per vector, by t-SNE after PCA.

    Args:
        vectors: array (n, dim), such as unit CLAP vectors.
        perplexity: t-SNE's effective number of neighbours. 50 suits tens of thousands of
            recordings; it is lowered to ``(n - 1) / 3`` for small sets, which t-SNE requires.
        pca_dims: dimensions kept by PCA before t-SNE; fewer than ``dim`` speeds it up and
            drops noise. Skipped when the vectors have no more dimensions than this.
        seed: random state of PCA and t-SNE, so that the same vectors give the same map.
        n_jobs: threads for the neighbour search.

    Returns:
        Array (n, 2), float32.
    """
    _require("sklearn")
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    X = np.asarray(vectors, dtype=np.float32)
    if X.ndim != 2 or len(X) < 4:
        raise ValueError("vectors must be (n, dim) with at least four rows")
    k = min(pca_dims, X.shape[1], len(X))
    P = PCA(n_components=k, random_state=seed).fit_transform(X) if X.shape[1] > k else X
    perp = min(float(perplexity), (len(X) - 1) / 3)
    xy = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
              random_state=seed, n_jobs=n_jobs).fit_transform(P)
    return xy.astype(np.float32)


def _same_label_share(Z, labels, metric, k):
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(Z).kneighbors(
        Z, return_distance=False)[:, 1:]
    return float((labels[idx] == labels[:, None]).mean())


def neighbour_check(vectors, xy, labels=None, groups=None, *, k: int = 10,
                    sample: int = 5000, seed: int = 0) -> dict:
    """What the map keeps of the neighbourhoods in the full space.

    Args:
        vectors: the vectors the map was made from, (n, dim); compared by cosine.
        xy: the map, (n, 2), from `project`.
        labels: optional label per recording, such as the main genre; ``None`` or ``""``
            marks a recording without one, left out of the label measures.
        groups: optional group per recording, such as the album folder; ``None`` marks a
            recording that belongs to no group.
        k: neighbours counted.
        sample: recordings sampled for the neighbours-kept and same-group measures.
        seed: random state of the sample and of the shuffled control.

    Returns:
        A dict with ``n``, ``k`` and ``kept``, the mean share of the ``k`` nearest neighbours
        in the full space that are among the ``k`` nearest on the map. With labels:
        ``n_labelled``, ``label_full`` and ``label_map``, the share of the ``k`` nearest
        labelled neighbours with the same label in each space, and ``label_chance``, the same on
        the map with the labels shuffled. With groups too: ``same_group``, the share of map
        neighbours from the recording's own group, and ``label_other_groups``, the label
        agreement among the ``k`` nearest labelled map neighbours from other groups.
    """
    _require("sklearn")
    from sklearn.neighbors import NearestNeighbors
    X = np.asarray(vectors, dtype=np.float32)
    xy = np.asarray(xy, dtype=np.float32)
    n = len(X)
    if xy.shape != (n, 2):
        raise ValueError("xy must be (n, 2) with one row per vector")
    k = min(k, n - 1)
    rng = np.random.default_rng(seed)
    sub = rng.choice(n, size=min(sample, n), replace=False)
    a = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X).kneighbors(
        X[sub], return_distance=False)[:, 1:]
    map_nn = NearestNeighbors(n_neighbors=k + 1).fit(xy)
    b = map_nn.kneighbors(xy[sub], return_distance=False)[:, 1:]
    out = {"n": n, "k": k,
           "kept": float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))}
    if groups is not None:
        # one string per group, so that a tuple of columns stays a single value
        # a recording without a group is a group of its own, never a neighbour's
        g = np.asarray(["\x00%d" % i if x is None else
                        "\x1f".join(map(str, x)) if isinstance(x, tuple) else str(x)
                        for i, x in enumerate(groups)], dtype=object)
        out["same_group"] = float((g[b] == g[sub][:, None]).mean())
    if labels is None:
        return out
    lab = np.asarray(["" if v is None else str(v) for v in labels], dtype=object)
    has = np.flatnonzero(lab != "")
    if len(has) <= k:
        return out
    L = lab[has]
    out["n_labelled"] = int(len(has))
    out["label_full"] = _same_label_share(X[has], L, "cosine", k)
    out["label_map"] = _same_label_share(xy[has], L, "euclidean", k)
    out["label_chance"] = _same_label_share(xy[has], rng.permutation(L), "euclidean", k)
    if groups is not None:
        reach = min(len(has) - 1, 6 * k + 1)
        nn = NearestNeighbors(n_neighbors=reach + 1).fit(xy[has]).kneighbors(
            xy[has], return_distance=False)[:, 1:]
        gh = g[has]
        agree = []
        for i, row in enumerate(nn):
            other = row[gh[row] != gh[i]][:k]
            if len(other) == k:
                agree.append(np.mean(L[other] == L[i]))
        if agree:
            out["label_other_groups"] = float(np.mean(agree))
            out["n_other_groups"] = len(agree)
    return out


def group_spread(xy, groups, *, min_size: int = 3, seed: int = 0) -> dict:
    """How tightly the groups of a map, such as albums, sit together, against chance.

    Args:
        xy: the map, (n, 2).
        groups: a group per recording; ``None`` leaves a recording out. Tuples name a group
            by several columns.
        min_size: smallest group measured.
        seed: random state of the control.

    Returns:
        A dict with ``n_groups``, ``median_spread`` (the median over groups of the mean
        distance of the members to their centre), ``median_random`` (the same for one random
        set of recordings of each group's size) and ``ratio``, the first over the second: near 1
        when groups are scattered like random sets, near 0 when each forms a tight island.
        Empty when no group reaches ``min_size``.
    """
    xy = np.asarray(xy, dtype=np.float64)
    keyed = {}
    for i, gv in enumerate(groups):
        if gv is None:
            continue
        keyed.setdefault("\x1f".join(map(str, gv)) if isinstance(gv, tuple) else str(gv), []).append(i)
    members = [np.asarray(v) for v in keyed.values() if len(v) >= min_size]
    if not members:
        return {}
    rng = np.random.default_rng(seed)
    spread = lambda idx: float(np.linalg.norm(xy[idx] - xy[idx].mean(0), axis=1).mean())
    own = [spread(m) for m in members]
    rand = [spread(rng.choice(len(xy), size=len(m), replace=False)) for m in members]
    med, medr = float(np.median(own)), float(np.median(rand))
    return {"n_groups": len(members), "median_spread": med, "median_random": medr,
            "ratio": med / medr if medr else None}


def neighbour_graph(vectors, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` nearest neighbours of every vector by cosine, as the edges of a sound graph.

    Returns:
        ``(index, distance)``, each (n, k): the neighbours of row ``i`` and their cosine
        distances, nearest first, the row itself left out.
    """
    _require("sklearn")
    from sklearn.neighbors import NearestNeighbors
    X = np.asarray(vectors, dtype=np.float32)
    k = min(k, len(X) - 1)
    d, idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X).kneighbors(X)
    return idx[:, 1:].astype(np.int32), d[:, 1:].astype(np.float32)


def sound_path(index, distance, start: int, end: int) -> list[int]:
    """A chain of near neighbours from one recording to another.

    The graph is `neighbour_graph`, made symmetric, and each step costs its cosine distance
    squared, so that many small steps are preferred to a few large jumps: the path moves
    through sounds in between rather than across the gaps. The page `collection_map` writes
    runs the same search in the browser.

    Returns:
        The rows from ``start`` to ``end``, both included; empty when no chain joins them.
    """
    import heapq
    index = np.asarray(index)
    distance = np.asarray(distance, dtype=np.float64)
    n = len(index)
    adj = [dict() for _ in range(n)]
    for i in range(n):
        for j, dij in zip(index[i], distance[i]):
            c = dij * dij
            j = int(j)
            if c < adj[i].get(j, np.inf):
                adj[i][j] = c
                adj[j][i] = c
    best = {start: 0.0}
    prev = {}
    heap = [(0.0, start)]
    while heap:
        c, i = heapq.heappop(heap)
        if i == end:
            break
        if c > best.get(i, np.inf):
            continue
        for j, w in adj[i].items():
            cj = c + w
            if cj < best.get(j, np.inf):
                best[j] = cj
                prev[j] = i
                heapq.heappush(heap, (cj, j))
    if end not in best:
        return []
    path = [end]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


def main_labels(values, n_named: int = 14) -> tuple[list[str], list[str]]:
    """One label per recording from a tag column, and the labels that get a colour.

    Args:
        values: per recording, a list of tags (such as ``tracks.genres``), a single string,
            or ``None``.
        n_named: how many labels are named: the most common first tags.

    Returns:
        ``(labels, named)``: each recording's first tag among ``named``, ``"other"`` when it has
        tags but none of them is named, or ``""`` when it has none; and the named labels, most
        common first.
    """
    tags = [[] if v is None else ([v] if isinstance(v, str) else list(v)) for v in values]
    tags = [[t for t in ts if t] for ts in tags]
    named = [t for t, _ in Counter(ts[0] for ts in tags if ts).most_common(n_named)]
    ok = set(named)
    labels = [next((t for t in ts if t in ok), "other") if ts else "" for ts in tags]
    return labels, named


_FIELDS = ("title", "artist", "album", "release_year", "tempo_bpm", "has_pulse", "key", "path")


def collection_map(db, out, *, name: str = "clap", table: str | None = None,
                   label_column: str = "genres", group_column="album",
                   audio_root: str | None = None, title: str = "Collection map",
                   perplexity: float = 50, seed: int = 0, n_named: int = 14,
                   key: str = "audio_sha256", path_k: int = 10, max_group: int = 100) -> dict:
    """Map a collection database by its stored vectors, check the map and write the page.

    Args:
        db: a collection database with a ``<name>_vectors`` table.
        out: output folder; created if missing.
        name: the set of vectors (`musiscape.collection.add_embeddings`).
        table: the table or view describing the recordings; ``tracks`` when the database has
            it, otherwise ``recordings``.
        label_column: the column the colours and the label check use, a list of tags or a
            string; ``genres``, then ``genre``, when present.
        group_column: the column the same-group check uses, such as ``album``, or a tuple of
            columns that together name a group, such as ``("folder_artist", "folder_album")``
            where one album title recurs across artists; skipped when a column is absent.
        audio_root: folder the ``path`` column is relative to; with it, a click on the page
            plays the recording from disk.
        title: the page's title.
        perplexity, seed: passed to `project`.
        n_named: labels named in the colours (`main_labels`).
        key: the recording identifier shared by the vectors and the table.
        max_group: a group with more recordings than this is no group: such a folder is a
            placeholder of the ripping software ("Unknown Album") or a collection of albums, not
            one album. The default sits above the largest box sets on one disc folder.
        path_k: neighbours per recording in the graph the page searches for a sound path
            (`neighbour_graph`, `sound_path`); 0 leaves the path out and the page smaller.

    Returns:
        The check (`neighbour_check`, with ``group_spread`` when there are groups) with the
        named labels and the paths written:
        ``coords.npz`` (identifiers and coordinates; reused when the identifiers match),
        ``map.html``, ``map.png`` and ``map-check.json``.
    """
    duckdb = _require("duckdb")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db), read_only=True)
    try:
        con.execute("SET enable_progress_bar = false")
        tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables() UNION "
                                            "SELECT view_name FROM duckdb_views()").fetchall()}
        if table is None:
            table = "tracks" if "tracks" in tables else "recordings"
        cols = {r[0] for r in con.execute("SELECT column_name FROM duckdb_columns() "
                                          "WHERE table_name = ?", [table]).fetchall()}
        if label_column not in cols and label_column == "genres" and "genre" in cols:
            label_column = "genre"
        want = [c for c in _FIELDS if c in cols]
        if "release_year" not in cols and "year" in cols:
            want.append("year")
        gcols = (group_column,) if isinstance(group_column, str) else tuple(group_column or ())
        has_groups = bool(gcols) and all(c in cols for c in gcols)
        extra = [c for c in (label_column, *gcols) if c in cols and c not in want]
        sel = ", ".join(f't."{c}"' for c in want + extra)
        rows = con.execute(f"SELECT v.{key}, v.vec, {sel} FROM {name}_vectors v "
                           f"JOIN {table} t USING ({key}) ORDER BY v.{key}").fetchall()
    finally:
        con.close()
    if not rows:
        raise ValueError(f"no recording in {name}_vectors joins {table}")
    names = want + extra
    keys = [r[0] for r in rows]
    X = np.asarray([r[1] for r in rows], dtype=np.float32)
    meta = [dict(zip(names, r[2:])) for r in rows]

    cache = out / "coords.npz"
    xy = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if z["keys"].tolist() == keys:
            xy = z["xy"]
    if xy is None:
        xy = project(X, perplexity=perplexity, seed=seed)
        np.savez(cache, keys=np.asarray(keys), xy=xy)

    if label_column in cols:
        labels, named = main_labels([m.get(label_column) for m in meta], n_named)
    else:
        labels, named = [""] * len(meta), []
    groups = ([m.get(gcols[0]) if len(gcols) == 1 else tuple(m.get(c) for c in gcols)
               for m in meta] if has_groups else None)
    if groups is not None:
        size = Counter(groups)
        groups = [None if size[gv] > max_group else gv for gv in groups]
    check = neighbour_check(X, xy, labels if named else None, groups, seed=seed)
    if groups is not None:
        check["group_spread"] = group_spread(xy, groups, seed=seed)
    graph = neighbour_graph(X, k=path_k) if path_k else None
    check.update(named=named, label_column=label_column if named else None,
                 group_column=list(gcols) if groups is not None else None,
                 perplexity=perplexity, vectors=name)
    (out / "map-check.json").write_text(json.dumps(check, indent=1))
    _write_png(xy, labels, named, out / "map.png", f"{len(xy):,} recordings placed by their "
               f"{name} vectors (t-SNE)" + (f", coloured by {label_column}" if named else ""))
    _write_html(xy, meta, labels, named, out / "map.html", title, audio_root,
                groups, graph)
    check["files"] = [str(out / f) for f in ("coords.npz", "map.html", "map.png", "map-check.json")]
    return check


def _write_png(xy, labels, named, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = np.asarray(labels, dtype=object)
    fig, ax = plt.subplots(figsize=(14, 14), dpi=120)
    for lab, col, txt in (("", "#d0d0d0", "untagged"), ("other", "#9a9a9a", "other")):
        m = labels == lab
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=1.5, c=col, alpha=0.5, linewidths=0, label=txt)
    for i, g in enumerate(named):
        m = labels == g
        ax.scatter(xy[m, 0], xy[m, 1], s=2.5, c=PALETTE[i % len(PALETTE)], alpha=0.8,
                   linewidths=0, label=g)
    ax.set_axis_off()
    ax.set_title(title, loc="left")
    if named:
        ax.legend(markerscale=6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _num(v, nd=None):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    return round(f, nd) if nd else round(f)


def _write_html(xy, meta, labels, named, path, title, audio_root, groups=None,
                graph=None):
    lo, hi = xy.min(0), xy.max(0)
    span = float((hi - lo).max()) or 1.0
    gid = {}
    if groups is not None:
        sizes = Counter(groups)
        gid = {gv: i for i, gv in enumerate(gv for gv in sizes if gv is not None and sizes[gv] >= 3)}
    recs = []
    for r, ((x, y), m, lab) in enumerate(zip(xy, meta, labels)):
        year = m.get("release_year", m.get("year"))
        pulse = m.get("has_pulse")
        recs.append([round(float((x - lo[0]) / span), 4),
                     round(float((hi[1] - y) / span), 4),      # screen y grows downwards
                     m.get("title") or "", m.get("artist") or "", m.get("album") or "",
                     _num(year), lab or "untagged",
                     ", ".join(map(str, m["genres"])) if isinstance(m.get("genres"), list)
                     else str(m.get("genre") or ""),
                     _num(m.get("tempo_bpm")), None if pulse is None else bool(pulse),
                     m.get("key") or "", m.get("path") or "",
                     gid.get(groups[r], -1) if groups is not None else -1])
    present = {"genre": bool(named),
               "decade": any(r[5] for r in recs), "tempo": any(r[8] is not None for r in recs),
               "mode": any(r[10] for r in recs), "pulse": any(r[9] is not None for r in recs)}
    tpl = resources.files("musiscape").joinpath("data/soundmap.html").read_text(encoding="utf-8")
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
    html = (tpl.replace("__TITLE__", esc(title))
               .replace("__DATA__", json.dumps(recs, ensure_ascii=False, separators=(",", ":"))
                        .replace("</", "<\\/"))
               .replace("__GENRES__", json.dumps(named, ensure_ascii=False).replace("</", "<\\/"))
               .replace("__PALETTE__", json.dumps(PALETTE))
               .replace("__MODES__", json.dumps([m for m, ok in present.items() if ok]))
               .replace("__ROOT__", json.dumps(audio_root))
               .replace("__GRAPH__", "null" if graph is None else json.dumps(
                   {"i": graph[0].ravel().tolist(), "d": np.round(graph[1].ravel(), 3).tolist(),
                    "k": int(graph[0].shape[1])}, separators=(",", ":"))))
    Path(path).write_text(html, encoding="utf-8")
