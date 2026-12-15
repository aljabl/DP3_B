"""Resumable window search indexes built from saved stems."""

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


WINDOW_STEPS = {15: 5, 30: 15}
FEATURE_VERSION = "ordered-pitch-1"


def window_index_path(data_root: Path, seconds: int) -> Path:
    if seconds not in WINDOW_STEPS:
        raise ValueError("Window length must be 15 or 30 seconds.")
    return data_root / "index" / f"windows_{seconds}.sqlite3"


def window_starts(duration: float, seconds: int = 15) -> list[float]:
    """Cover a clip with overlapping windows, including its final window."""
    stride = WINDOW_STEPS[seconds]
    last = duration - seconds
    if last < -0.1:
        return []
    last = round(max(0.0, last), 3)
    starts = [float(start) for start in range(0, int(last) + 1, stride)]
    if not starts or last - starts[-1] > 0.001:
        starts.append(last)
    return starts


def _included_rows(index: SimilarityIndex, seconds: int,
                   datasets: set[str] | None = None) -> pd.DataFrame:
    rows = index.rows[(index.rows["status"] == "ok") & index.rows["stem"].isin(config.STEM_NAMES)]
    if seconds == 30 and "clip_seconds" in rows:
        rows = rows[rows["clip_seconds"] != 15]
    if datasets is not None:
        rows = rows[rows["dataset"].isin(datasets)]
    return rows


def _songs(index: SimilarityIndex, seconds: int = 15,
           datasets: set[str] | None = None) -> list[tuple[str, str, tuple[str, ...]]]:
    rows = _included_rows(index, seconds, datasets)
    return [
        (str(dataset), str(track_id), tuple(sorted(set(group["stem"].astype(str)))))
        for (dataset, track_id), group in rows.groupby(["dataset", "track_id"], sort=True)
    ]


def _connect(path: Path, seconds: int) -> sqlite3.Connection:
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
    version = f"search-windows-{seconds}-v1"
    with connection:
        connection.execute("INSERT OR IGNORE INTO meta VALUES ('version', ?)", (version,))
    current = connection.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
    if current != (version,):
        connection.close()
        raise SearchError(f"{path.name} uses a different window index format.")
    # Leave existing windows playable while the resumable build adds melody.
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if not _has_melody_column(connection):
            connection.execute("ALTER TABLE windows ADD COLUMN melody BLOB")
    return connection


def _read_connection(path: Path) -> sqlite3.Connection:
    """Read a completed index without creating WAL or temporary disk files."""
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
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


def _signature(mix_path: Path | None, stem_paths: dict[str, Path], seconds: int) -> str:
    digest = sha256(f"search-windows-{seconds}-v1:{FEATURE_VERSION}".encode())
    if seconds == 30:
        digest.update(repr((WINDOW_STEPS[seconds], config.ANALYSIS_SR, config.HOP,
                            config.FACETS_BY_STEM, config.FACET_DIMENSIONS)).encode())
    for path in (mix_path, *stem_paths.values()):
        if path is None or not path.is_file():
            digest.update(b"missing")
        else:
            stat = path.stat()
            digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _extract_song(mix_path: Path | None, stem_paths: dict[str, Path],
                  extractor: FeatureExtractor, seconds: int = 15) -> list[tuple]:
    if mix_path is None or not mix_path.is_file():
        return []
    stems = {name: load_mono(path) for name, path in stem_paths.items() if path.is_file()}
    if not stems:
        return []
    mix = load_mono(mix_path)
    sample_rate = config.ANALYSIS_SR
    duration = min([len(mix), *(len(audio) for audio in stems.values())]) / sample_rate
    output = []
    starts = window_starts(duration, seconds)
    if not starts and seconds == 30 and duration > 0:
        starts = [0.0]
    for start in starts:
        first = round(start * sample_rate)
        last = first + seconds * sample_rate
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
    _, _, _, mix_path, stem_paths, seconds = task
    try:
        return _extract_song(mix_path, stem_paths, FeatureExtractor(), seconds), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def index_progress(index: SimilarityIndex, seconds: int = 15) -> tuple[int, int]:
    """Return the number of indexed songs and the number needed for full search."""
    songs = set(_included_rows(index, seconds)[["dataset", "track_id"]].astype(str)
                .itertuples(index=False, name=None))
    path = window_index_path(index.data_root, seconds)
    if not path.exists():
        return 0, len(songs)
    with closing(_read_connection(path)) as connection:
        complete = set(connection.execute("SELECT dataset, track_id FROM completed"))
    return len(songs & complete), len(songs)


def index_failure_count(index: SimilarityIndex, seconds: int = 15,
                        *, output: Path | None = None) -> int:
    path = window_index_path(index.data_root, seconds) if output is None else output
    if not path.exists():
        return 0
    with closing(_read_connection(path)) as connection:
        return connection.execute("SELECT COUNT(*) FROM failures").fetchone()[0]


def build_window_index(index: SimilarityIndex, *, seconds: int = 15,
                       limit: int | None = None, workers: int = 1,
                       datasets: set[str] | None = None, output: Path | None = None,
                       progress: Callable[[int, int, str], None] | None = None) -> tuple[int, int]:
    """Index saved clips one song at a time so an interrupted build can resume."""
    default_path = window_index_path(index.data_root, seconds)
    path = output or default_path
    songs = _songs(index, seconds, datasets)
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("workers and limit must be positive")
    with closing(_connect(path, seconds)) as connection:
        pending = []
        for dataset, track_id, stem_names in songs:
            mix_path, stem_paths = _paths(index, dataset, track_id, stem_names)
            signature = _signature(mix_path, stem_paths, seconds)
            saved = connection.execute(
                "SELECT signature FROM completed WHERE dataset=? AND track_id=?",
                (dataset, track_id),
            ).fetchone()
            if saved != (signature,):
                pending.append((dataset, track_id, signature, mix_path, stem_paths, seconds))
        completed_before = len(songs) - len(pending)
        if limit is not None:
            pending = pending[:limit]

        def save_results(iterator):
            for number, (task, result) in enumerate(zip(pending, iterator), 1):
                dataset, track_id, signature, *_ = task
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


def load_window_index(index: SimilarityIndex, stem: str | None, seconds: int = 15) -> SimilarityIndex:
    """Load indexed windows for the requested stem types into the score engine."""
    if stem is not None and stem not in config.STEM_NAMES:
        raise SearchError(f"Unsupported stem: {stem}.")
    complete, total = index_progress(index, seconds)
    if complete < total:
        raise SearchError(f"The {seconds}-second index is incomplete ({complete}/{total} songs).")
    path = window_index_path(index.data_root, seconds)
    if not path.is_file():
        raise SearchError(f"The {seconds}-second index has no saved windows.")
    with closing(_read_connection(path)) as connection:
        melody_column = "melody" if _has_melody_column(connection) else "NULL"
        where = "WHERE stem=?" if stem is not None else ""
        saved = connection.execute(
            f"SELECT dataset, track_id, stem, start_ms, timbre, rhythm, {melody_column} "
            f"FROM windows {where} ORDER BY dataset, track_id, start_ms, stem",
            (stem,) if stem is not None else (),
        ).fetchall()
    saved = [row for row in saved
             if row[2] in config.STEM_NAMES
             and (row[0] != "user_added" or (row[0], row[1]) in index.source_paths)]
    if not saved:
        scope = stem or "stem"
        raise SearchError(f"No {seconds}-second {scope} windows could be indexed.")
    rows = pd.DataFrame([
        {"dataset": dataset, "track_id": track_id, "stem": name, "status": "ok",
         "row": number, "window_start_seconds": start_ms / 1000, "window_duration_seconds": seconds}
        for number, (dataset, track_id, name, start_ms, *_) in enumerate(saved)
    ])
    vectors = {
        config.TIMBRE: np.stack([np.frombuffer(item[4], dtype="<f4") for item in saved]),
        config.RHYTHM: np.stack([np.frombuffer(item[5], dtype="<f4") for item in saved]),
    }
    if any(item[6] is not None for item in saved):
        empty = np.zeros(config.MELODY_DIM, dtype=np.float32)
        vectors[config.MELODY] = np.stack([
            np.frombuffer(item[6], dtype="<f4") if item[6] is not None else empty for item in saved
        ])
    user_paths = {track_id: source for (dataset, track_id), source in index.source_paths.items()
                  if dataset == "user_added"}
    return SimilarityIndex(rows, vectors, index.data_root, index.policy,
                           user_paths, index.user_artists, index.user_titles, index.user_song_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or resume a stem window index")
    parser.add_argument("--seconds", type=int, choices=WINDOW_STEPS, default=15)
    parser.add_argument("--limit", type=int, help="Process at most this many new songs")
    parser.add_argument("--workers", type=int, default=4, help="Parallel extraction workers (default: 4)")
    parser.add_argument("--dataset", action="append", help="Process only this dataset (repeatable)")
    parser.add_argument("--output", type=Path, help="Use a separate database for a trial or benchmark")
    arguments = parser.parse_args()
    index = SimilarityIndex.load()
    complete, total = build_window_index(
        index, seconds=arguments.seconds, limit=arguments.limit, workers=arguments.workers,
        datasets=set(arguments.dataset) if arguments.dataset else None, output=arguments.output,
        progress=lambda done, count, track: print(f"{done}/{count}: {track}", flush=True),
    )
    print(f"{arguments.seconds}-second windows indexed for {complete}/{total} songs")
    failures = index_failure_count(index, arguments.seconds, output=arguments.output)
    if failures:
        print(f"{failures} songs could not be decoded or analyzed; see the failures table")


if __name__ == "__main__":
    main()
