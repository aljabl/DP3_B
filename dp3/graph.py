"""Render stem search results as a query-centered star graph."""

from dataclasses import dataclass
from html import escape
from math import atan2, cos, degrees, gcd, radians, sin
from typing import Protocol, Sequence


class GraphResult(Protocol):
    title: str
    display_artist: str
    stem: str
    similarity: float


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
    results: Sequence[GraphResult],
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
        window_start = getattr(result, "match_start_seconds", None)
        window_duration = getattr(result, "match_duration_seconds", None)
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
