"""Render the UMAP neighborhood for stem search results."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape
from math import atan2, cos, degrees, hypot, sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dp3.query.search import SearchResult
    from dp3.query.stem_umap import Neighborhood


def _time_label(seconds: float) -> str:
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes:02d}:{remainder:02d}"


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
        '<figure class="umap-graph">'
        f'<div class="umap-heading">{escape(stem.capitalize())} neighborhood · UMAP</div>'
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
