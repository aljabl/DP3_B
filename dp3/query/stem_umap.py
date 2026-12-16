"""Offline UMAP models and out-of-sample projection for 15-second Features search."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import logging
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from dp3 import config
from .search import SearchError, SearchResult, SimilarityIndex, _facet_scaling
from dp3.library.window_index import FEATURE_VERSION, load_window_index

if TYPE_CHECKING:
    from umap import UMAP


STEMS = config.STEM_NAMES
FACETS = (config.RHYTHM, config.TIMBRE)
MAP_VERSION = ("stem-umap-15-v1", FEATURE_VERSION)
_projection_lock = Lock()
logger = logging.getLogger(__name__)

WindowKey = tuple[str, str, int, bytes]
Scaling = dict[str, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Neighborhood:
    points: np.ndarray
    query: np.ndarray
    matches: np.ndarray
    windows: dict[int, tuple[str, str, int]]


def map_path(data_root: Path, stem: str) -> Path:
    return data_root / "index" / f"umap_15_{stem}.pkl"


def _normalized_features(features: dict[str, np.ndarray],
                         scaling: Scaling) -> tuple[np.ndarray, np.ndarray]:
    """Normalize each facet so joint cosine reproduces the mean facet cosine."""
    blocks = []
    valid = np.ones(len(features[config.RHYTHM]), dtype=bool)
    for facet in FACETS:
        center, weight = scaling[facet]
        block = (features[facet] - center) * weight
        norms = np.linalg.norm(block, axis=1)
        usable = np.isfinite(norms) & (norms >= 1e-12) & np.any(features[facet], axis=1)
        if facet == config.TIMBRE:
            valid &= usable
        normalized = block / np.where(usable, norms, 1)[:, None]
        blocks.append(np.where(usable[:, None], normalized, 0))
    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False), valid


def _window_key(dataset: str, track: str, start: float, features: dict[str, np.ndarray]) -> WindowKey:
    # A rebuild can change the descriptors at an existing start time.
    digest = blake2b(digest_size=16)
    for facet in FACETS:
        digest.update(features[facet].astype("<f4", copy=False).tobytes())
    return dataset, track, round(start * 1000), digest.digest()


def _row_features(index: SimilarityIndex, row: int) -> dict[str, np.ndarray]:
    return {facet: index.vectors[facet][row] for facet in FACETS}


def build_map(index: SimilarityIndex, stem: str, *, workers: int = 4) -> int:
    """Fit one stem map and atomically publish it for the app."""
    from umap import UMAP

    windows = load_window_index(index, stem, seconds=15)
    features = {facet: windows.vectors[facet] for facet in FACETS}
    finite = np.logical_and.reduce([np.isfinite(features[facet]).all(axis=1) for facet in FACETS])
    if finite.sum() < 3:
        raise SearchError(f"At least three usable {stem} windows are needed for UMAP.")
    scaling = {}
    for facet, values in features.items():
        active = finite & np.any(values, axis=1)
        scaling[facet] = (_facet_scaling(values[active], facet) if active.any()
                          else (np.zeros(values.shape[1]), np.ones(values.shape[1])))
    vectors, valid = _normalized_features(features, scaling)
    rows = windows.rows.loc[valid, ["dataset", "track_id", "window_start_seconds", "row"]]
    if len(rows) < 3:
        raise SearchError(f"At least three usable {stem} windows are needed for UMAP.")
    model = UMAP(n_neighbors=min(15, len(rows) - 1), metric="cosine", n_jobs=workers,
                 init="spectral" if len(rows) > 3 else "random").fit(vectors[valid])
    lookup = {
        _window_key(dataset, track, start, _row_features(windows, row)): position
        for position, (dataset, track, start, row) in enumerate(rows.itertuples(index=False, name=None))
        if np.isfinite(model.embedding_[position]).all()
    }
    if len(lookup) < 3:
        raise SearchError(f"UMAP could not place enough {stem} windows.")
    path = map_path(index.data_root, stem)
    # The app loads only artifacts produced by this local builder.
    output = NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            pickle.dump((MAP_VERSION, model, scaling, lookup), output, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(lookup)


@lru_cache(maxsize=len(STEMS))
def _load_map(path: Path, mtime_ns: int) -> tuple["UMAP", Scaling, dict[WindowKey, int]]:
    with path.open("rb") as source:
        version, model, scaling, lookup = pickle.load(source)
    if version != MAP_VERSION:
        raise ValueError("This UMAP was built with a different feature version.")
    return model, scaling, lookup


def project_neighborhood(stem: str, index: SimilarityIndex, query: dict[str, np.ndarray],
                         matches: Sequence[SearchResult]) -> Neighborhood:
    """Project the upload and any featured excerpts outside the offline snapshot."""
    path = map_path(index.data_root, stem)
    model, scaling, lookup = _load_map(path, path.stat().st_mtime_ns)
    positions = np.full((len(matches), 2), np.nan, dtype=np.float32)
    to_project = [query]
    pending = []
    for i, match in enumerate(matches):
        if match.aligned_features is not None:
            features = match.aligned_features
        elif match.window_row is not None and match.match_start_seconds is not None:
            features = _row_features(index, match.window_row)
            key = _window_key(match.dataset, match.track_id, match.match_start_seconds, features)
            if key in lookup:
                positions[i] = model.embedding_[lookup[key]]
                continue
        else:
            continue
        to_project.append(features)
        pending.append(i)

    vectors, valid = _normalized_features(
        {facet: np.stack([features[facet] for features in to_project]) for facet in FACETS}, scaling,
    )
    if not valid[0]:
        raise SearchError("The upload could not be placed on the UMAP.")
    with _projection_lock:
        projected = model.transform(vectors[valid])
    if not np.isfinite(projected[0]).all():
        raise SearchError("The upload could not be placed on the UMAP.")
    positions[np.asarray(pending, dtype=int)[valid[1:]]] = projected[1:]
    windows = {point: (dataset, track, start) for (dataset, track, start, _), point in lookup.items()}
    return Neighborhood(model.embedding_, projected[0], positions, windows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", action="append", choices=STEMS, help="Build only this stem (repeatable)")
    parser.add_argument("--workers", type=int, default=4, help="UMAP workers (default: 4)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    index = SimilarityIndex.load()
    failed = False
    for stem in dict.fromkeys(args.stem or STEMS):
        print(f"Fitting {stem} UMAP…", flush=True)
        try:
            count = build_map(index, stem, workers=args.workers)
        except SearchError as exc:
            failed = True
            logger.error("%s", exc)
        else:
            print(f"Saved {count:,} {stem} windows to {map_path(index.data_root, stem)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
