"""Render stem search results as a query-centered star graph."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape
from math import atan2, cos, degrees, gcd, hypot, radians, sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .search import SearchResult
    from .stem_umap import Neighborhood



@dataclass(frozen=True)
class NodePosition:
    x: float
    y: float
    radius: float


_CANVAS_SIZE = 900
_CENTER = _CANVAS_SIZE / 2
_SCORE_RADII = (
    (1.0, 50.0),
    (0.9, 92.0),
    (0.7, 165.0),
    (0.5, 214.0),
    (0.4, 300.0),
    (0.3, 370.0),
    (0.2, 395.0),
    (0.0, 410.0),
    (-1.0, 420.0),
)


def _score_radius(score: float) -> float:
    """Keep strong matches near the query and use the remaining space for lower scores."""
    similarity = max(-1.0, min(1.0, score))
    for (high_score, near), (low_score, far) in zip(_SCORE_RADII, _SCORE_RADII[1:]):
        if similarity >= low_score:
            fraction = (high_score - similarity) / (high_score - low_score)
            return near + fraction * (far - near)
    return _SCORE_RADII[-1][1]


def node_positions(scores: Sequence[float]) -> list[NodePosition]:
    """Map similarity to radius and spread decorative angles around the query."""
    if len(scores) == 1:
        angles = (-90,)
    elif len(scores) == 2:
        angles = (-150, -30)
    elif len(scores) == 3:
        angles = (-145, -35, 90)
    else:
        count = len(scores)
        step = max(1, round(count * 0.382))
        while gcd(step, count) != 1:
            step += 1
        angles = tuple(-90 + 360 * ((index * step) % count) / count
                       for index in range(count))

    positions = []
    for score, angle in zip(scores, angles):
        radius = _score_radius(score)
        theta = radians(angle)
        positions.append(NodePosition(
            _CENTER + radius * cos(theta),
            _CENTER + radius * sin(theta),
            radius,
        ))
    return positions


def _time_label(seconds: float) -> str:
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes:02d}:{remainder:02d}"


def render_query_graph(
    query_title: str,
    query_artist: str,
    selected_stem: str,
    results: Sequence["SearchResult"],
) -> str:
    """Return a star graph with one accessible song node per result."""
    positions = node_positions([result.similarity for result in results])
    edges = "\n".join(
        '<span class="graph-edge" aria-hidden="true" '
        f'style="left:50%;top:50%;width:{position.radius / _CANVAS_SIZE * 100:.2f}%;'
        f'transform:rotate({degrees(atan2(position.y - _CENTER, position.x - _CENTER)):.1f}deg)"'
        '></span>'
        for position in positions
    )

    nodes = []
    for rank, (result, position) in enumerate(zip(results, positions), 1):
        detail = (f"Rank {rank}: {result.title} by {result.display_artist}; "
                  f"{result.stem} stem; similarity {result.similarity:.3f}")
        window_start = result.match_start_seconds
        window_duration = result.match_duration_seconds
        if window_start is not None and window_duration is not None:
            detail += (f"; matching {_time_label(window_start)}–"
                       f"{_time_label(window_start + window_duration)}")
        detail = escape(detail, quote=True)
        featured = rank <= 3
        node_class = "graph-node graph-match-node"
        if featured:
            node_class += " graph-featured-node"
        nodes.append(
            f'<button type="button" class="{node_class}" '
            f'style="left:{position.x / _CANVAS_SIZE * 100:.2f}%;'
            f'top:{position.y / _CANVAS_SIZE * 100:.2f}%" '
            f'aria-label="{detail}" title="{detail}" data-detail="{detail}">'
            f'{rank if featured else ""}</button>'
        )

    group_label = escape(
        f"{selected_stem.capitalize()} stem matches for {query_title} by {query_artist}. "
        "Each song connects only to the input. Closer means more similar. "
        "Direction has no meaning.", quote=True,
    )
    count = len(results)
    figure_class = "similarity-graph graph-dense" if count > 100 else "similarity-graph"
    return (
        f'<figure class="{figure_class}">'
        f'<div class="graph-heading">{count} most similar '
        f'{"song" if count == 1 else "songs"}</div>'
        f'<div class="graph-canvas" role="group" aria-label="{group_label}">'
        f'{edges}'
        '<span class="graph-node graph-query-node" aria-hidden="true" '
        'style="left:50%;top:50%">'
        '<span class="graph-query-mark">♫</span><span class="graph-query-label">INPUT</span>'
        '</span>'
        f'{"".join(nodes)}'
        '</div>'
        '<figcaption>Scores of 0.900 or higher sit close to the input; lower scores '
        'spread farther out. Direction has no meaning. Hover or focus a dot for song details.</figcaption>'
        '</figure>'
    )


def _map_position(x: float, y: float) -> str:
    return f"left:{x / 5.6:.3f}%;top:{y / 5.6:.3f}%"


@dataclass(frozen=True)
class CatalogMap:
    html: str
    windows: dict[int, tuple[str, str, int]]


def render_umap_neighborhood(stem: str, neighborhood: "Neighborhood",
                             results: Sequence["SearchResult"],
                             song_metadata: Callable[[str, str], tuple[str, str | None]]) -> CatalogMap:
    """Show the upload at the center of an equally scaled crop of the stem map."""
    import numpy as np

    center = 280
    points = neighborhood.points - neighborhood.query
    finite = np.isfinite(points).all(axis=1)
    matches = neighborhood.matches - neighborhood.query
    visible_matches = np.isfinite(matches).all(axis=1)
    distances = np.where(finite, np.max(np.abs(points), axis=1), np.inf)
    local_distances = distances[finite]
    nearby = min(79, len(local_distances) - 1)
    local_radius = np.partition(local_distances, nearby)[nearby] if nearby >= 0 else 0
    match_radius = np.abs(matches[visible_matches]).max(initial=0)
    radius = max(local_radius, match_radius, 0.05)
    scale = (center - 54) / radius
    shown_points = np.flatnonzero(distances <= center / scale)
    if len(shown_points) > 1000:
        shown_points = shown_points[np.linspace(0, len(shown_points) - 1, 1000, dtype=int)]
    catalog = {}
    dots = []
    for point in shown_points:
        dataset, track, start = neighborhood.windows[point]
        song = (dataset, track)
        if song not in catalog:
            catalog[song] = song_metadata(*song)
        title, artist = catalog[song]
        detail = escape(f"{title} · {artist or 'Unknown Artist'} · {stem.capitalize()} stem · "
                        f"{_time_label(start // 1000)}", quote=True)
        x, y = points[point]
        tab_index = -1 if dots else 0
        dots.append(f'<button type="button" class="umap-dot" tabindex="{tab_index}" '
                    f'data-point="{point}" aria-label="{detail}" aria-pressed="false" '
                    f'style="{_map_position(center + x * scale, center - y * scale)}"></button>')
    labels = [(center, center), (center, center + 29)]
    markers = []
    missing = []
    for rank, (result, (x, y), visible) in enumerate(zip(results, matches, visible_matches), 1):
        if not visible:
            missing.append(str(rank))
            continue
        x, y = center + x * scale, center - y * scale
        # Keep badges legible when more than one result projects to the same spot.
        options = [(x + r * cos(angle), y + r * sin(angle))
                   for r in (27, 39) for angle in (0, -1.57, 3.14, 1.57, -.78, -2.36, 2.36, .78)]
        lx, ly = max(options, key=lambda point: min(
            min((point[0] - a) ** 2 + (point[1] - b) ** 2, 36 ** 2) for a, b in labels
        ))
        labels.append((lx, ly))
        dx, dy = lx - x, ly - y
        width = hypot(dx, dy) / 5.6
        angle = degrees(atan2(dy, dx))
        title = escape(f"Rank {rank}: {result.title} by {result.display_artist} · "
                       f"search score {result.similarity:.3f}")
        markers.append(
            f'<span class="umap-connector" style="{_map_position(x, y)};width:{width:.3f}%;'
            f'transform:rotate({angle:.2f}deg)"></span>'
            f'<span class="umap-match" style="{_map_position(x, y)}"></span>'
            f'<span class="umap-rank" style="{_map_position(lx, ly)}" title="{title}">{rank}</span>'
        )
    missing_note = f' Could not place rank {", ".join(missing)} on the map.' if missing else ""
    html = (
        '<figure class="similarity-graph umap-graph">'
        f'<div class="graph-heading">{escape(stem.capitalize())} neighborhood · UMAP</div>'
        '<div class="umap-canvas" role="group" aria-label="UMAP neighborhood. '
        'Use the arrow keys to move between catalog excerpts.">'
        f'{"".join(dots)}'
        f'{"".join(markers)}'
        '<span class="umap-query"></span><span class="umap-upload">Upload</span>'
        '</div>'
        '<div class="umap-details">Hover for details or select a gray dot to play its stem.</div>'
        '<figcaption>Gray dots are catalog excerpts. Numbers show search rank. '
        f'Map distance reflects projected rhythm and timbre.{missing_note}</figcaption>'
        '</figure>'
    )
    return CatalogMap(html, {int(point): neighborhood.windows[point] for point in shown_points})
