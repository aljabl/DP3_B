"""Resumable 15-second search index built from the saved 30-second stems."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import Callable

import numpy as np
import pandas as pd

from . import config
from .features import FeatureExtractor, load_mono
from .search import SearchError, SimilarityIndex


WINDOW_SECONDS = 15
WINDOW_STEP_SECONDS = 5
INDEX_VERSION = "search-windows-15-v1"
FEATURE_VERSION = "ordered-pitch-1"


def window_starts(duration: float) -> list[float]:
    """Cover a saved clip with overlapping windows, including its final 15 seconds."""
    last = duration - WINDOW_SECONDS
    if last < -0.1:
        return []
    last = round(max(0.0, last), 3)
    starts = [float(start) for start in range(0, int(last) + 1, WINDOW_STEP_SECONDS)]
    if not starts or last - starts[-1] > 0.001:
        starts.append(last)
    return starts


def _songs(index: SimilarityIndex) -> list[tuple[str, str, tuple[str, ...]]]:
    rows = index.rows[index.rows["status"] == "ok"]
    return [
        (str(dataset), str(track_id), tuple(sorted(set(group["stem"].astype(str)))))
        for (dataset, track_id), group in rows.groupby(["dataset", "track_id"], sort=True)
    ]


def _connect(path: Path) -> sqlite3.Connection:
    """Open the index for its resumable build, creating tables as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS windows (
            dataset TEXT NOT NULL, track_id TEXT NOT NULL, stem TEXT NOT NULL,
            start_ms INTEGER NOT NULL, timbre BLOB NOT NULL, rhythm BLOB NOT NULL,
            melody BLOB,
            PRIMARY KEY (dataset, track_id, stem, start_ms)
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS windows_by_stem ON windows(stem)")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS completed (
            dataset TEXT NOT NULL, track_id TEXT NOT NULL, signature TEXT NOT NULL,
            PRIMARY KEY (dataset, track_id)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS failures (
            dataset TEXT NOT NULL, track_id TEXT NOT NULL, error TEXT NOT NULL,
            PRIMARY KEY (dataset, track_id)
        )
    """)
    current = connection.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
    if current is None:
        connection.execute("INSERT INTO meta VALUES ('version', ?)", (INDEX_VERSION,))
        connection.commit()
    elif current[0] != INDEX_VERSION:
        connection.close()
        raise SearchError("The 15-second index format changed. Remove it and rebuild it.")
    # Leave existing windows playable while the resumable build adds melody.
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if not _has_melody_column(connection):
            connection.execute("ALTER TABLE windows ADD COLUMN melody BLOB")
    return connection


def _read_connection(path: Path) -> sqlite3.Connection:
    """Read a completed index without creating WAL or temporary disk files."""
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA temp_store=MEMORY")
    return connection


def _has_melody_column(connection: sqlite3.Connection) -> bool:
    return any(column[1] == "melody" for column in connection.execute("PRAGMA table_info(windows)"))


def _paths(index: SimilarityIndex, dataset: str, track_id: str,
           stems: tuple[str, ...]) -> tuple[Path | None, dict[str, Path]]:
    return index._mix_path(dataset, track_id), {
        stem: index.data_root / "stems" / dataset / track_id / f"{stem}.flac"
        for stem in stems
    }


def _signature(mix_path: Path | None, stem_paths: dict[str, Path]) -> str:
    digest = sha256(f"{INDEX_VERSION}:{FEATURE_VERSION}".encode())
    for path in (mix_path, *stem_paths.values()):
        if path is None or not path.is_file():
            digest.update(b"missing")
        else:
            stat = path.stat()
            digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _extract_song(mix_path: Path | None, stem_paths: dict[str, Path],
                  extractor: FeatureExtractor) -> list[tuple]:
    if mix_path is None or not mix_path.is_file():
        return []
    stems = {name: load_mono(path) for name, path in stem_paths.items() if path.is_file()}
    if not stems:
        return []
    mix = load_mono(mix_path)
    sample_rate = config.ANALYSIS_SR
    duration = min([len(mix), *(len(audio) for audio in stems.values())]) / sample_rate
    output = []
    for start in window_starts(duration):
        first = round(start * sample_rate)
        last = first + WINDOW_SECONDS * sample_rate
        mix_window = mix[first:last]
        stem_windows = {name: audio[first:last] for name, audio in stems.items()}
        try:
            vectors = extractor.analyze_search_window(mix_window, stem_windows)
        except ValueError:  # Too few detectable beats in this particular window.
            continue
        for stem, facets in vectors.items():
            if not all(facet in facets for facet in (config.TIMBRE, config.RHYTHM)):
                continue
            melody = facets.get(config.MELODY)
            output.append((stem, round(start * 1000),
                           np.asarray(facets[config.TIMBRE], dtype="<f4").tobytes(),
                           np.asarray(facets[config.RHYTHM], dtype="<f4").tobytes(),
                           np.asarray(melody, dtype="<f4").tobytes() if melody is not None else None))
    return output


def _extract_task(task: tuple) -> tuple[list[tuple], str | None]:
    _, _, _, mix_path, stem_paths = task
    try:
        return _extract_song(mix_path, stem_paths, FeatureExtractor()), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def index_progress(index: SimilarityIndex) -> tuple[int, int]:
    """Return the number of indexed songs and the number needed for full search."""
    songs = _songs(index)
    path = index.data_root / "index" / "windows_15.sqlite3"
    if not path.exists():
        return 0, len(songs)
    with closing(_read_connection(path)) as connection:
        complete = set(connection.execute("SELECT dataset, track_id FROM completed"))
    return sum((dataset, track_id) in complete for dataset, track_id, _ in songs), len(songs)


def index_failure_count(index: SimilarityIndex) -> int:
    path = index.data_root / "index" / "windows_15.sqlite3"
    if not path.exists():
        return 0
    with closing(_read_connection(path)) as connection:
        return connection.execute("SELECT COUNT(*) FROM failures").fetchone()[0]


def build_window_index(index: SimilarityIndex, *, limit: int | None = None, workers: int = 1,
                       progress: Callable[[int, int, str], None] | None = None) -> tuple[int, int]:
    """Index saved clips one song at a time so an interrupted build can resume."""
    songs = _songs(index)
    path = index.data_root / "index" / "windows_15.sqlite3"
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("workers and limit must be positive")
    with closing(_connect(path)) as connection:
        pending = []
        for dataset, track_id, stem_names in songs:
            mix_path, stem_paths = _paths(index, dataset, track_id, stem_names)
            signature = _signature(mix_path, stem_paths)
            saved = connection.execute(
                "SELECT signature FROM completed WHERE dataset=? AND track_id=?",
                (dataset, track_id),
            ).fetchone()
            if saved != (signature,):
                pending.append((dataset, track_id, signature, mix_path, stem_paths))
        completed_before = len(songs) - len(pending)
        if limit is not None:
            pending = pending[:limit]

        def save_results(iterator):
            for number, (task, result) in enumerate(zip(pending, iterator), 1):
                dataset, track_id, signature, _, _ = task
                windows, error = result
                with connection:
                    connection.execute("DELETE FROM windows WHERE dataset=? AND track_id=?",
                                       (dataset, track_id))
                    connection.executemany(
                        "INSERT INTO windows (dataset, track_id, stem, start_ms, timbre, rhythm, melody) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        ((dataset, track_id, *window) for window in windows),
                    )
                    connection.execute(
                        "INSERT OR REPLACE INTO completed VALUES (?, ?, ?)",
                        (dataset, track_id, signature),
                    )
                    if error:
                        connection.execute("INSERT OR REPLACE INTO failures VALUES (?, ?, ?)",
                                           (dataset, track_id, error))
                    else:
                        connection.execute("DELETE FROM failures WHERE dataset=? AND track_id=?",
                                           (dataset, track_id))
                if progress and (number % 10 == 0 or number == len(pending)):
                    progress(min(completed_before + number, len(songs)), len(songs), track_id)

        if workers == 1:
            save_results(map(_extract_task, pending))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                save_results(pool.map(_extract_task, pending))
    return completed_before + len(pending), len(songs)


def load_window_index(index: SimilarityIndex, stem: str) -> SimilarityIndex:
    """Load the complete window index for one stem into the existing score engine."""
    complete, total = index_progress(index)
    if complete < total:
        raise SearchError(f"The 15-second index is incomplete ({complete}/{total} songs).")
    path = index.data_root / "index" / "windows_15.sqlite3"
    with closing(_read_connection(path)) as connection:
        melody_column = "melody" if _has_melody_column(connection) else "NULL"
        saved = connection.execute(
            f"SELECT dataset, track_id, start_ms, timbre, rhythm, {melody_column} "
            "FROM windows WHERE stem=? ORDER BY dataset, track_id, start_ms",
            (stem,),
        ).fetchall()
    saved = [row for row in saved
             if row[0] != "user_added" or (row[0], row[1]) in index.source_paths]
    if not saved:
        raise SearchError(f"No 15-second {stem} windows could be indexed.")
    rows = pd.DataFrame([
        {"dataset": dataset, "track_id": track_id, "stem": stem, "status": "ok",
         "row": number, "window_start_seconds": start_ms / 1000}
        for number, (dataset, track_id, start_ms, *_) in enumerate(saved)
    ])
    vectors = {
        config.TIMBRE: np.stack([np.frombuffer(item[3], dtype="<f4") for item in saved]),
        config.RHYTHM: np.stack([np.frombuffer(item[4], dtype="<f4") for item in saved]),
    }
    if any(item[5] is not None for item in saved):
        empty = np.zeros(config.MELODY_DIM, dtype=np.float32)
        vectors[config.MELODY] = np.stack([
            np.frombuffer(item[5], dtype="<f4") if item[5] is not None else empty for item in saved
        ])
    user_paths = {track_id: source for (dataset, track_id), source in index.source_paths.items()
                  if dataset == "user_added"}
    return SimilarityIndex(rows, vectors, index.data_root, index.policy,
                           user_paths, index.user_artists, index.user_titles, index.user_song_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or resume the 15-second stem window index")
    parser.add_argument("--limit", type=int, help="Process at most this many new songs")
    parser.add_argument("--workers", type=int, default=4, help="Parallel extraction workers (default: 4)")
    arguments = parser.parse_args()
    index = SimilarityIndex.load()
    complete, total = build_window_index(
        index, limit=arguments.limit, workers=arguments.workers,
        progress=lambda done, count, track: print(f"{done}/{count}: {track}", flush=True),
    )
    print(f"15-second windows indexed for {complete}/{total} songs")
    failures = index_failure_count(index)
    if failures:
        print(f"{failures} songs could not be decoded or analyzed; see the failures table")


if __name__ == "__main__":
    main()
