#!/usr/bin/env python
"""Morphing a set of surface contacts into another set, along the forearm.

Shared by ``interpolate_contact_points.py`` (which morphs contact positions) and
``interpolate_depth_field.py`` (which morphs the per-vertex penetration depth
that sits on those positions). Both face the same problem: the kinect samples
one frame per ~33 rows of the neural recording, and the rows in between have to
be filled by carrying one measured frame into the next *across the surface*,
never through the arm and never off it.

The pieces, in the order a caller uses them:

    vertices = load_forearm_vertices(ply)
    graph    = build_surface_graph(vertices, k)          # kNN, euclidean weights
    geo      = GeodesicCache(graph, max_cached_sources)  # single-source, on demand
    tree     = cKDTree(vertices)

    mode  = detect_contact_mode(frames, ...)             # 'single' or 'multi'
    morph = morph_paths(vertices, geo, tree, start, end, cluster_eps)
    v     = walk_fraction(morph.paths[0], vertices, 0.5) # vertex halfway along

Geodesics are computed per source vertex, on demand, and kept in a bounded LRU
cache (Basil, 2026-09-23). Haonan's original precomputed the all-pairs matrices
once, which needs ~4 GB for the 17 929-vertex ST16-05 forearm; a single-source
Dijkstra row is exactly the row of the all-pairs result, so the numbers are
identical (see ``test_geodesic_cache_matches_all_pairs``).

``morph_paths`` is the core. It returns one vertex path per matched contact,
running source -> target over the surface, so ``path[0]`` is the source vertex
and ``path[-1]`` the target. That is enough to interpolate the position (walk
the path) *and* any per-vertex quantity measured at the two endpoints (blend
between ``path[0]``'s value and ``path[-1]``'s).

Contact mode (one finger vs whole hand)
---------------------------------------
A one-finger touch puts a single blob on the arm; a whole hand puts down 2-4
separate finger patches with gaps between them. Matching contacts globally would
let points drift from one finger into the next, smearing material across those
gaps. So contacts are first clustered (single linkage at ``cluster_eps``) and the
morph is confined to *corresponding* clusters.

Which regime a block is in is decided **once per block** from its early frames
and then held fixed:

* ``single`` - the whole patch is one group (a lone finger patch can briefly
  break in two from sensor noise; clustering it would only add jitter).
* ``multi``  - every frame is clustered and clusters are paired before matching.
  When two clusters merge into one (or one splits in two) the shared cluster is
  divided between its claimants along a geodesic nearest-cluster boundary, so a
  merge closes the gap from both sides instead of teleporting points across it.

Failure policy
--------------
Invalid input raises instead of degrading: a malformed or non-string
``contact_points`` cell, an unreachable geodesic, a non-finite matching cost
and a mode detection with no contacts all raise ``ValueError`` /
``RuntimeError``. Two degenerate cases are kept by design, each documented at
its call-site:

* ``cluster_points`` - all clusters below the minimum size -> one patch;
* ``nearest_share``  - an empty nearest-cluster share -> the single
  geodesically-nearest vertex. It is not silent: every occurrence is counted
  and returned by ``morph_paths`` (``MorphPaths.empty_share_single_vertex``).
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

DEFAULT_K = 10
_NO_PATH = -9999

# Clustering. Contact points sit ~1 mm apart within a patch and the cloud's own
# vertices ~0.6 mm apart, while the gaps between fingers are several mm — 4 mm
# splits fingers reliably without fragmenting a single patch.
DEFAULT_CLUSTER_EPS = 4.0  # in the coordinate units of the data (mm here)
DEFAULT_MIN_CLUSTER = 3  # smaller specks are absorbed into their nearest neighbour cluster
DETECT_SAMPLE = 200  # early anchor frames inspected when auto-detecting the block's mode
DETECT_MIN_SHARE = 0.05  # a cluster must hold this share of a frame's points to count
DETECT_MIN_FRAC = 0.25  # ...in this fraction of the inspected frames -> "multi"

Point = Tuple[float, float, float]


# --------------------------------------------------------------------- format
# Matches the pipeline's own serialisation: "[[x y z] [x y z] ...]" / "[]".

# Whole-cell shape: an outer bracket holding zero or more bracketed triplets.
# Checked before the triplets are read, so text outside a triplet cannot be
# silently ignored by the per-triplet regex below.
_CELL_SHAPE = re.compile(r"\[\s*(?:\[[^\[\]]*\]\s*)*\]")


def _contact_triplet_fields(cell) -> List[str]:
    """The coordinate fields of one cell, 3 per point, as strings.

    Raises ``ValueError`` on anything that is not a well-formed cell: a
    non-string (NaN included), a cell of the wrong shape, or a triplet that
    does not hold exactly three fields.
    """
    if not isinstance(cell, str):
        raise ValueError(
            f"contact_points cell is {type(cell).__name__} ({cell!r}), expected a "
            "string such as '[[x y z] ...]' or '[]'"
        )
    stripped = cell.strip()
    if not _CELL_SHAPE.fullmatch(stripped):
        raise ValueError(f"contact_points cell is not of the form '[[x y z] ...]': {cell!r}")
    if not stripped[1:-1].strip():
        return []  # '[]' (or '[ ]'): a frame measured with no contact

    fields: List[str] = []
    for match in re.findall(r"\[([^\]]+)\]", stripped):
        # lstrip("[") drops the outer bracket captured with the first triplet.
        parts = match.strip().lstrip("[").replace(",", " ").split()
        if len(parts) != 3:
            raise ValueError(
                f"contact_points triplet {match!r} holds {len(parts)} field(s), "
                f"expected 3, in cell {cell!r}"
            )
        fields.extend(parts)
    return fields


def _fields_to_coords(fields: List[str], context: str) -> np.ndarray:
    """Convert a flat list of coordinate strings to a finite (M, 3) array."""
    try:
        coords = np.array(fields, dtype=np.float64).reshape(-1, 3)
    except ValueError as exc:
        raise ValueError(f"{context}: non-numeric contact coordinate ({exc})") from exc
    if not np.isfinite(coords).all():
        raise ValueError(f"{context}: non-finite contact coordinate")
    return coords


def parse_contact_points(cell) -> List[Point]:
    """Parse one ``contact_points`` cell into a list of (x, y, z) tuples.

    ``'[]'`` is an empty list. Anything that is not a well-formed cell raises
    ``ValueError`` (see :func:`_contact_triplet_fields`).
    """
    coords = _fields_to_coords(_contact_triplet_fields(cell), f"cell {cell!r}")
    return [(float(x), float(y), float(z)) for x, y, z in coords]


def parse_contact_point_cells(
    cells: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bulk-parse many cells into one (M, 3) array plus per-cell offsets.

    Points of ``cells[i]`` are ``coords[offsets[i]:offsets[i + 1]]``. The fields
    are gathered into one flat list and converted in a single
    ``reshape(-1, 3)``, so no array is allocated per cell (see the knowledge-base
    note ``bug-rf-explorer-contact-parsing-scale.md``). Raises ``ValueError``
    naming the first bad cell by ``labels[i]`` (or ``cell #i`` if not given).
    """
    if labels is not None and len(labels) != len(cells):
        raise ValueError(f"{len(labels)} label(s) for {len(cells)} cell(s)")

    def name(position: int) -> str:
        return labels[position] if labels is not None else f"cell #{position}"

    fields: List[str] = []
    offsets = np.zeros(len(cells) + 1, dtype=np.int64)
    for position, cell in enumerate(cells):
        try:
            fields.extend(_contact_triplet_fields(cell))
        except ValueError as exc:
            raise ValueError(f"{name(position)}: {exc}") from exc
        offsets[position + 1] = len(fields) // 3
    try:
        coords = _fields_to_coords(fields, "bulk parse")
    except ValueError:
        # Diagnostic pass only: re-parse cell by cell to name the offending one.
        for position, cell in enumerate(cells):
            try:
                parse_contact_points(cell)
            except ValueError as exc:
                raise ValueError(f"{name(position)}: {exc}") from exc
        raise
    return coords, offsets


def serialize_contact_points(points: Sequence[Point], precision: Optional[int] = None) -> str:
    """Re-serialise (x, y, z) tuples back into the pipeline's cell format.

    If ``precision`` is given, coordinates are rounded to that many decimals —
    keeps the output small and matches the input's ~0.1 mm precision.
    """
    if len(points) == 0:
        return "[]"
    coords = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if precision is not None:
        # One vectorised np.round (the same rounding as the per-value
        # np.float64.__round__ it replaces, which dominated the runtime).
        coords = np.round(coords, precision)
    inner = " ".join(f"[{x} {y} {z}]" for x, y, z in coords.tolist())
    return f"[{inner}]"


def load_forearm_vertices(ply_path: Path) -> np.ndarray:
    """Load the forearm point cloud S as an (N, 3) array.

    Read with ``plyfile`` (already a pinned requirement) rather than open3d, so
    this module needs no geometry engine. The vertex order is the file's, which
    is the order ``vertex_id`` indexes.
    """
    from plyfile import PlyData

    ply = PlyData.read(str(ply_path))
    if "vertex" not in ply:
        raise ValueError(f"Forearm PLY has no 'vertex' element: {ply_path}")
    vertex = ply["vertex"]
    missing = [axis for axis in ("x", "y", "z") if axis not in vertex.data.dtype.names]
    if missing:
        raise ValueError(f"Forearm PLY vertices lack {missing}: {ply_path}")
    vertices = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    if vertices.size == 0:
        raise ValueError(f"Forearm PLY contains no points: {ply_path}")
    logger.info("Loaded forearm cloud: %d points from %s", len(vertices), ply_path.name)
    return vertices


FOREARM_COLOUR_CHANNELS = ("red", "green", "blue")


def load_forearm_colours(ply_path: Path) -> np.ndarray:
    """The forearm's per-vertex colour as an (N, 3) uint8 RGB array.

    Read from the same PLY as :func:`load_forearm_vertices`, so row ``i`` is
    the colour of vertex ``i`` (the vertex ``vertex_id == i`` names). Raises if
    the file has no ``red``/``green``/``blue`` vertex properties or they are
    not uint8: a forearm without colours is not drawn in made-up ones.
    """
    from plyfile import PlyData

    ply = PlyData.read(str(ply_path))
    if "vertex" not in ply:
        raise ValueError(f"Forearm PLY has no 'vertex' element: {ply_path}")
    vertex = ply["vertex"]
    names = vertex.data.dtype.names
    missing = [channel for channel in FOREARM_COLOUR_CHANNELS if channel not in names]
    if missing:
        raise ValueError(f"Forearm PLY vertices lack colour properties {missing} "
                         f"(found {list(names)}): {ply_path}")
    wrong = {c: str(vertex.data.dtype[c]) for c in FOREARM_COLOUR_CHANNELS
             if vertex.data.dtype[c] != np.uint8}
    if wrong:
        raise ValueError(f"Forearm PLY colour properties must be uint8, got {wrong}: {ply_path}")
    colours = np.column_stack([vertex[c] for c in FOREARM_COLOUR_CHANNELS]).astype(np.uint8)
    if len(colours) == 0:
        raise ValueError(f"Forearm PLY contains no points: {ply_path}")
    return colours


# ---------------------------------------------------------------- surface graph

def build_surface_graph(vertices: np.ndarray, k: int = DEFAULT_K) -> csr_matrix:
    """Symmetric kNN graph over S, edge weight = euclidean distance."""
    n_points = len(vertices)
    k_eff = min(k, n_points - 1)
    if k_eff < 1:
        raise ValueError("Forearm cloud needs at least 2 points.")

    distances, indices = cKDTree(vertices).query(vertices, k=k_eff + 1)  # col 0 == self
    rows = np.repeat(np.arange(n_points), k_eff)
    cols = indices[:, 1:].ravel()
    weights = distances[:, 1:].ravel()

    graph = csr_matrix((weights, (rows, cols)), shape=(n_points, n_points))
    return graph.maximum(graph.T)  # undirected


class GeodesicCache:
    """Single-source geodesics over the surface graph, computed on demand.

    Row ``s`` (distances from vertex ``s`` to every vertex, plus the Dijkstra
    predecessors) is computed with ``scipy.sparse.csgraph.dijkstra(indices=...)``
    the first time it is asked for and then kept in a least-recently-used cache
    of at most ``max_cached_sources`` rows. Each row is exactly the row ``s`` of
    the all-pairs result, so every value is identical to Haonan's precomputed
    matrices while memory stays at ``max_cached_sources x N x 12`` bytes instead
    of ``N x N x 12`` (~4 GB at N = 17 929).

    The row orientation of the original code is kept: ``distances(a, b)`` is
    read from the rows of ``a``, as ``geo_dist[np.ix_(a, b)]`` was.

    The cache is two preallocated slabs (distances, predecessors) addressed by
    slot, so a lookup is one vectorised ``np.ix_`` gather, not a Python loop.
    """

    def __init__(self, graph: csr_matrix, max_cached_sources: int):
        if int(max_cached_sources) < 1:
            raise ValueError(f"max_cached_sources must be >= 1, got {max_cached_sources!r}")
        self._graph = graph
        n_vertices = int(graph.shape[0])
        self._capacity = min(int(max_cached_sources), n_vertices)
        self._dist = np.empty((self._capacity, n_vertices), dtype=np.float64)
        self._pred = np.empty((self._capacity, n_vertices), dtype=np.int32)
        self._slot_of = np.full(n_vertices, -1, dtype=np.int64)  # vertex -> slot
        self._source_of = np.full(self._capacity, -1, dtype=np.int64)  # slot -> vertex
        self._last_used = np.full(self._capacity, -1, dtype=np.int64)  # free slots first
        self._tick = 0
        self.hits = 0
        self.misses = 0

    @property
    def n_vertices(self) -> int:
        return int(self._graph.shape[0])

    @property
    def capacity(self) -> int:
        """Rows the cache holds: ``min(max_cached_sources, n_vertices)``."""
        return self._capacity

    def _check(self, vertices: np.ndarray, what: str) -> None:
        if vertices.size and (vertices.min() < 0 or vertices.max() >= self.n_vertices):
            raise IndexError(f"{what} vertex outside [0, {self.n_vertices}): {vertices}")

    def _store(self, sources: np.ndarray, distances: np.ndarray, predecessors: np.ndarray) -> None:
        """Cache freshly computed rows, evicting the least recently used."""
        keep = min(len(sources), self._capacity)
        sources, distances, predecessors = sources[-keep:], distances[-keep:], predecessors[-keep:]
        # Free slots carry last_used = -1, so they are taken before any eviction.
        slots = np.argsort(self._last_used, kind="stable")[:keep]
        evicted = self._source_of[slots]
        self._slot_of[evicted[evicted >= 0]] = -1
        self._dist[slots] = distances
        self._pred[slots] = predecessors
        self._source_of[slots] = sources
        self._slot_of[sources] = slots
        self._last_used[slots] = self._tick

    def _rows(self, sources: np.ndarray, columns: Optional[np.ndarray]) -> np.ndarray:
        """Distance rows of the unique ``sources`` at ``columns`` (all if None)."""
        self._tick += 1
        slots = self._slot_of[sources]
        hit = slots >= 0
        n_cols = self.n_vertices if columns is None else len(columns)
        out = np.empty((len(sources), n_cols), dtype=np.float64)
        if hit.any():
            hit_slots = slots[hit]
            out[hit] = self._dist[hit_slots] if columns is None                 else self._dist[np.ix_(hit_slots, columns)]
            self._last_used[hit_slots] = self._tick
            self.hits += int(hit.sum())
        missing = sources[~hit]
        if missing.size:
            self.misses += int(missing.size)
            distances, predecessors = dijkstra(
                self._graph, directed=False, indices=missing, return_predecessors=True,
            )
            distances = np.atleast_2d(distances)
            predecessors = np.atleast_2d(predecessors)
            out[~hit] = distances if columns is None else distances[:, columns]
            self._store(missing, distances, predecessors)
        return out

    def distances(self, sources: Sequence[int], targets: Sequence[int]) -> np.ndarray:
        """Geodesic distances, shape ``(len(sources), len(targets))``."""
        sources = np.asarray(sources, dtype=np.int64).reshape(-1)
        targets = np.asarray(targets, dtype=np.int64).reshape(-1)
        self._check(sources, "source")
        self._check(targets, "target")
        unique, inverse = np.unique(sources, return_inverse=True)
        return self._rows(unique, targets)[inverse.reshape(-1)]

    def predecessors(self, source: int) -> np.ndarray:
        """The Dijkstra predecessor row of ``source``."""
        source_arr = np.asarray([int(source)], dtype=np.int64)
        self._check(source_arr, "source")
        if self._slot_of[source_arr[0]] < 0:
            self._rows(source_arr, np.empty(0, dtype=np.int64))  # computes and caches it
        else:
            self.hits += 1
        slot = int(self._slot_of[source_arr[0]])
        self._tick += 1
        self._last_used[slot] = self._tick
        return self._pred[slot]

    def path(self, source: int, target: int) -> List[int]:
        """Vertex path ``source -> target`` (see :func:`reconstruct_path`)."""
        return reconstruct_path(self.predecessors(source), int(source), int(target))


@dataclass(frozen=True)
class SurfaceModel:
    """Everything the morph needs about S, built once per forearm."""

    vertices: np.ndarray  # (N, 3)
    geodesics: GeodesicCache  # on-demand single-source geodesics
    tree: cKDTree  # over ``vertices``


def build_surface_model(vertices: np.ndarray, k: int, max_cached_sources: int) -> SurfaceModel:
    """kNN graph + on-demand geodesics + KD-tree over ``vertices``."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got shape {vertices.shape}")
    geodesics = GeodesicCache(build_surface_graph(vertices, k=k), max_cached_sources)
    logger.info(
        "Surface model: %d vertices, k=%d, geodesic cache of up to %d source rows (~%.0f MB)",
        len(vertices), k, geodesics.capacity, geodesics.capacity * len(vertices) * 12 / 1e6,
    )
    return SurfaceModel(vertices, geodesics, cKDTree(vertices))


def snap_to_surface(points: Sequence[Point], tree: cKDTree) -> np.ndarray:
    """Indices of the nearest surface vertex for each contact point."""
    if len(points) == 0:
        return np.empty(0, dtype=int)
    _, indices = tree.query(np.asarray(points, dtype=np.float64))
    return np.atleast_1d(indices).astype(int)


# ------------------------------------------------------------------- clusters
# One finger leaves a single patch; a whole hand leaves several with gaps in
# between. Clustering is done on the *raw* contact points (finer than the cloud)
# and the labels are carried over to the snapped vertices.

def _compact(labels: np.ndarray) -> np.ndarray:
    """Relabel to a contiguous 0..k-1 range."""
    _, compacted = np.unique(labels, return_inverse=True)
    return compacted.astype(int)


def cluster_points(
    points: Sequence[Point],
    eps: float = DEFAULT_CLUSTER_EPS,
    min_size: int = DEFAULT_MIN_CLUSTER,
) -> np.ndarray:
    """Label contact points into contiguous patches (single linkage at ``eps``).

    Two points join the same patch when they are within ``eps`` of each other,
    transitively — i.e. connected components of the eps-neighbourhood graph.
    Patches holding fewer than ``min_size`` points are absorbed into the nearest
    surviving patch so a stray speck never becomes a group of its own.
    """
    n_points = len(points)
    if n_points == 0:
        return np.empty(0, dtype=int)

    coords = np.asarray(points, dtype=np.float64)
    pairs = np.asarray(list(cKDTree(coords).query_pairs(eps)), dtype=int).reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_points, n_points)
    )
    _, labels = connected_components(graph, directed=False)

    sizes = np.bincount(labels)
    keep = np.flatnonzero(sizes >= min_size)
    if len(keep) == 0:
        # Deliberately kept degenerate case (plan contact-interpolation-import,
        # Approach B), not a silent fallback: when every cluster is below
        # ``min_size`` there is no substantial patch to absorb the specks into,
        # so the contact set is defined as a single patch.
        return np.zeros(n_points, dtype=int)  # nothing substantial -> one group
    if len(keep) == len(sizes):
        return _compact(labels)

    stray = ~np.isin(labels, keep)
    solid = np.flatnonzero(~stray)
    _, nearest = cKDTree(coords[solid]).query(coords[stray])
    labels = labels.copy()
    labels[stray] = labels[solid[np.atleast_1d(nearest)]]
    return _compact(labels)


def cluster_vertex_sets(
    points: Sequence[Point],
    tree: cKDTree,
    eps: Optional[float],
    min_size: int = DEFAULT_MIN_CLUSTER,
) -> List[np.ndarray]:
    """Snap contacts onto S, grouped by patch: one unique-vertex array per patch.

    ``eps=None`` disables clustering — the whole contact set becomes one group,
    which is the single-finger behaviour.
    """
    if len(points) == 0:
        return []
    snapped = snap_to_surface(points, tree)
    if eps is None:
        return [np.unique(snapped)]
    labels = cluster_points(points, eps, min_size)
    # Distinct patches can share a vertex where the cloud is coarser than the
    # gap; harmless, the vertex is simply walked along both patches' paths.
    return [np.unique(snapped[labels == g]) for g in range(int(labels.max()) + 1)]


def detect_contact_mode(
    frames: Sequence[Sequence[Point]],
    eps: float = DEFAULT_CLUSTER_EPS,
    min_size: int = DEFAULT_MIN_CLUSTER,
    sample: int = DETECT_SAMPLE,
) -> str:
    """Decide ``'single'`` vs ``'multi'`` for a whole block from its early frames.

    Deliberately *not* re-decided per frame: the regime is a property of the
    block (one finger tip / whole hand), and a whole-hand frame legitimately
    collapses to one cluster at the start and end of a tap, when only part of
    the hand is down. Sampling many early frames rides over that.
    """
    inspected = [points for points in frames if len(points)][:sample]
    if not inspected:
        raise ValueError(
            f"cannot detect the contact mode: none of the {len(frames)} frame(s) "
            "holds a contact point. Pass the mode explicitly, or do not ask for "
            "one when there is nothing to interpolate."
        )

    n_multi = 0
    for points in inspected:
        sizes = np.bincount(cluster_points(points, eps, min_size))
        floor = max(min_size, DETECT_MIN_SHARE * len(points))
        if np.count_nonzero(sizes >= floor) >= 2:
            n_multi += 1

    share = n_multi / len(inspected)
    mode = "multi" if share >= DETECT_MIN_FRAC else "single"
    logger.info(
        "  cluster detection: %d/%d early frames hold >=2 patches (%.0f%%) -> %s",
        n_multi, len(inspected), 100 * share, mode,
    )
    return mode


# ------------------------------------------------------------------ geodesics

def reconstruct_path(predecessors: np.ndarray, source: int, target: int) -> List[int]:
    """Vertex path source -> target from a Dijkstra predecessor row.

    Raises ``RuntimeError`` when ``target`` cannot be reached from ``source``
    (the two lie on disconnected components of the surface graph) or when the
    predecessor chain is malformed.
    """
    if target == source:
        return [source]

    path = [target]
    limit = len(predecessors) + 1
    while path[-1] != source:
        previous = predecessors[path[-1]]
        if previous < 0:  # unreachable (includes _NO_PATH)
            raise RuntimeError(
                f"no geodesic from vertex {source} to vertex {target}: they lie on "
                "disconnected components of the surface graph"
            )
        path.append(int(previous))
        if len(path) > limit:
            raise RuntimeError(
                f"malformed predecessor chain from vertex {source} to vertex {target}"
            )
    path.reverse()
    return path


def walk_fractions(
    path: Sequence[int], vertices: np.ndarray, fractions: Sequence[float]
) -> List[int]:
    """Vertices at several fractions along ``path``, measured by arc length.

    Arc length is computed once for the path rather than once per fraction — a
    span is walked at ~32 fractions (one per row of the gap), so recomputing it
    each time dominates the runtime.
    """
    if len(path) == 1:
        return [path[0]] * len(fractions)

    points = vertices[list(path)]
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segments)])
    total = cumulative[-1]
    if total <= 0:
        return [path[0]] * len(fractions)

    last = len(path) - 1
    out = []
    for t in fractions:
        position = int(np.searchsorted(cumulative, t * total, side="left"))
        out.append(path[min(max(position, 0), last)])
    return out


def walk_fraction(path: Sequence[int], vertices: np.ndarray, t: float) -> int:
    """Vertex a fraction ``t`` along ``path``, measured by arc length."""
    return walk_fractions(path, vertices, (t,))[0]


def match_sets(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Pair every row with a column and every column with a row.

    Hungarian gives the optimal one-to-one core; whatever is left over on the
    larger side is attached to its cheapest counterpart, which reproduces the
    split/merge behaviour of optimal transport without the extra dependency.
    """
    n_rows, n_cols = cost.shape
    finite = np.isfinite(cost)
    if not finite.all():
        raise RuntimeError(
            f"{int((~finite).sum())} of {cost.size} matching cost(s) are not finite: "
            "some contacts cannot reach each other over the surface graph "
            "(disconnected components), so no geodesic morph exists between them"
        )
    workable = cost

    rows, cols = linear_sum_assignment(workable)
    pairs = list(zip(rows.tolist(), cols.tolist()))

    for i in set(range(n_rows)) - set(rows.tolist()):
        pairs.append((i, int(np.argmin(workable[i, :]))))
    for j in set(range(n_cols)) - set(cols.tolist()):
        pairs.append((int(np.argmin(workable[:, j])), j))
    return pairs


def nearest_share(
    members: np.ndarray,
    claimants: Sequence[np.ndarray],
    which: int,
    geodesics: GeodesicCache,
) -> Tuple[np.ndarray, bool]:
    """The part of ``members`` geodesically closest to ``claimants[which]``.

    Used when several clusters are paired with the same counterpart (two fingers
    merging into one patch, or one splitting in two): the shared patch is divided
    along a geodesic nearest-cluster boundary so each claimant morphs only into
    its own side of it.

    Returns ``(part, used_single_vertex)``. ``used_single_vertex`` is True when
    the nearest-cluster share was empty and the single-vertex rule below was
    applied; callers count it, so the rule is never silent.
    """
    # Distance from every member to each claimant cluster = min over that cluster.
    distances = np.stack(
        [geodesics.distances(cluster, members).min(axis=0) for cluster in claimants]
    )
    part = members[np.argmin(distances, axis=0) == which]
    if len(part) == 0:
        # Documented exception to the fail-fast rule (Basil's decision,
        # 2026-09-23): every vertex of the shared patch is geodesically closer
        # to another claimant, so this claimant gets Haonan's rule — the single
        # geodesically-nearest vertex — and still morphs somewhere. It occurs in
        # ~29% of the whole-hand gaps of ST13-01 block 02 (498 of 1743), so it is
        # a normal data situation, not an error. Counted per gap as
        # ``empty_share_single_vertex`` and reported in the log and the
        # interpolation report. Alternative kept as a potential upgrade: leave
        # such gaps unfilled, see
        # docs/development/plans/ideas/empty-share-leave-unfilled.md.
        return members[[int(np.argmin(distances[which]))]], True
    return part, False


def pair_clusters(
    sources: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    geodesics: GeodesicCache,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    """Pair start clusters with end clusters, splitting any that are shared.

    Returns the pairs and the number of shares that fell back to a single
    vertex (see :func:`nearest_share`).
    """
    if len(sources) == 1 and len(targets) == 1:
        return [(sources[0], targets[0])], 0

    # Cluster-level cost = mean geodesic distance between the two vertex sets.
    # Mean (rather than min) tracks patch *identity*: it stays large for two
    # fingers that happen to touch, so they are not confused with each other.
    cost = np.empty((len(sources), len(targets)), dtype=np.float64)
    for a, source in enumerate(sources):
        for b, target in enumerate(targets):
            block = geodesics.distances(source, target)
            finite = block[np.isfinite(block)]
            cost[a, b] = finite.mean() if finite.size else np.inf

    pairs = match_sets(cost)
    source_claims = Counter(a for a, _ in pairs)
    target_claims = Counter(b for _, b in pairs)

    paired: List[Tuple[np.ndarray, np.ndarray]] = []
    n_single_vertex = 0
    for a, b in pairs:
        source, target = sources[a], targets[b]
        if target_claims[b] > 1:  # merge: several fingers -> one patch
            claimants = [x for x, y in pairs if y == b]
            target, single = nearest_share(
                target, [sources[x] for x in claimants], claimants.index(a), geodesics
            )
            n_single_vertex += int(single)
        if source_claims[a] > 1:  # split: one patch -> several fingers
            claimants = [y for x, y in pairs if x == a]
            source, single = nearest_share(
                source, [targets[y] for y in claimants], claimants.index(b), geodesics
            )
            n_single_vertex += int(single)
        paired.append((source, target))
    return paired, n_single_vertex


# ----------------------------------------------------------------- the morph

@dataclass(frozen=True)
class MorphPaths:
    """The result of :func:`morph_paths`.

    ``paths`` holds one vertex path per matched contact (``path[0]`` source,
    ``path[-1]`` target). ``empty_share_single_vertex`` counts the cluster
    shares that were empty and got the single-vertex rule of
    :func:`nearest_share`.
    """

    paths: List[List[int]]
    empty_share_single_vertex: int


def morph_paths(
    vertices: np.ndarray,
    geodesics: GeodesicCache,
    tree: cKDTree,
    start_points: Sequence[Point],
    end_points: Sequence[Point],
    cluster_eps: Optional[float] = None,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER,
) -> MorphPaths:
    """One surface path per matched contact, carrying ``start`` into ``end``.

    ``path[0]`` is the source vertex and ``path[-1]`` the target, so a caller can
    interpolate both the position (walk the path) and anything measured at the
    two endpoints (blend the two endpoint values).

    With ``cluster_eps`` set (whole-hand blocks) each endpoint's contacts are
    split into patches and matching is confined to paired patches, so no point
    crosses the gap between two fingers. ``None`` treats the contacts as a single
    patch, which is the single-finger behaviour.

    ``paths`` is [] when either side has no contacts.
    """
    # A contact patch is a *set* of surface vertices — dedupe before matching.
    sources = [c for c in cluster_vertex_sets(start_points, tree, cluster_eps, min_cluster_size)
               if len(c)]
    targets = [c for c in cluster_vertex_sets(end_points, tree, cluster_eps, min_cluster_size)
               if len(c)]
    if not sources or not targets:
        return MorphPaths([], 0)

    paths: List[List[int]] = []
    paired, n_single_vertex = pair_clusters(sources, targets, geodesics)
    for source, target in paired:
        for i, j in match_sets(geodesics.distances(source, target)):
            s, t = int(source[i]), int(target[j])
            paths.append(geodesics.path(s, t))
    return MorphPaths(paths, n_single_vertex)
