"""Resumable window search indexes built from saved stems."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import copy
from hashlib import sha256
from math import floor
from pathlib import Path
import sqlite3
from typing import Callable

import numpy as np
import pandas as pd

from dp3 import config
from dp3.audio.features import FeatureExtractor, load_mono
from dp3.query.search import SearchError, SimilarityIndex


WINDOW_STEPS = {15: 5, 30: 15}
FEATURE_VERSION = "ordered-pitch-1-pulse-2"
WINDOW_LAYOUT_VERSION = "complete-windows-1"


def window_index_path(data_root: Path, seconds: int) -> Path:
    if seconds not in WINDOW_STEPS:
        raise ValueError("Window length must be 15 or 30 seconds.")
    return data_root / "index" / f"windows_{seconds}.sqlite3"


def window_starts(duration: float, seconds: int = 15) -> list[float]:
    """Cover a clip with overlapping windows, including its final window."""
    # Match the query's duration so search compares like-sized excerpts.
    # The 5-second stride gives 15-second windows 10 seconds of overlap, so a
    # phrase near one window's edge can appear closer to the center of another.
    stride = WINDOW_STEPS[seconds]
    last = duration - seconds
    if seconds == config.SEARCH_CLIP_SECONDS:
        if last < 0:
            return []
        # Round down to millisecond precision so the final window still fits.
        last = floor(last * 1000 + 1e-8) / 1000
    else:
        if last < -0.1:
            return []
        last = round(max(0.0, last), 3)
    starts = [float(start) for start in range(0, int(last) + 1, stride)]
    # Add a complete window at the end if the regular grid leaves a tail.
    if last > starts[-1]:
        starts.append(last)
    return starts


def _included_rows(index: SimilarityIndex, seconds: int,
                   datasets: set[str] | None = None) -> pd.DataFrame:
    rows = index.rows[index.rows["stem"].isin(config.STEM_NAMES)]
    if seconds != config.SEARCH_CLIP_SECONDS:
        rows = rows[rows["status"] == "ok"]
    if seconds == 30 and "clip_seconds" in rows:
        rows = rows[rows["clip_seconds"] != 15]
    if datasets is not None:
        rows = rows[rows["dataset"].isin(datasets)]
    return rows


def _songs(index: SimilarityIndex, seconds: int = 15,
           datasets: set[str] | None = None) -> list[tuple[str, str, tuple[str, ...]]]:
    rows = _included_rows(index, seconds, datasets)
    tracks = {(str(dataset), str(track)): set(group["stem"].astype(str))
              for (dataset, track), group in rows.groupby(["dataset", "track_id"], sort=True)}
    if seconds == config.SEARCH_CLIP_SECONDS:
        stem_root = index.data_root / "stems"
        enabled = datasets if datasets is not None else {"fma", "harmonix", "previews", "user_added", "other"}
        for dataset in enabled:
            for folder in (stem_root / dataset).iterdir() if (stem_root / dataset).is_dir() else ():
                source = index._mix_path(dataset, folder.name)
                if not folder.is_dir() or source is None or not source.is_file():
                    continue
                # A failed fixed-preview extraction should not exclude the source's search windows.
                names = {path.stem for path in folder.glob("*.flac") if path.stem in config.STEM_NAMES}
                if names:
                    tracks.setdefault((dataset, folder.name), set()).update(names)
    return [(dataset, track, tuple(sorted(names))) for (dataset, track), names in sorted(tracks.items())]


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


def _signature(mix_path: Path | None, stem_paths: dict[str, Path], seconds: int,
               *, complete_layout: bool = True) -> str:
    digest = sha256(f"search-windows-{seconds}-v1:{FEATURE_VERSION}".encode())
    if seconds == config.SEARCH_CLIP_SECONDS and complete_layout:
        digest.update(WINDOW_LAYOUT_VERSION.encode())
    if seconds == 30:
        digest.update(repr((WINDOW_STEPS[seconds], config.ANALYSIS_SR, config.HOP,
                            config.FACETS_BY_STEM, config.FACET_DIMENSIONS)).encode())
    for path in (mix_path, *stem_paths.values()):
        if path is None or not path.is_file():
            digest.update(b"missing")
        else:
            stat = path.stat()
            digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return f"{FEATURE_VERSION}:{digest.hexdigest()}"


def _extract_song(mix_path: Path | None, stem_paths: dict[str, Path],
                  extractor: FeatureExtractor, seconds: int = 15) -> list[tuple]:
    """Slice a separated song and extract its searchable window features."""
    # Convert the mix and stems to mono at the same rate before slicing
    # so each timestamp maps to the same sample index.
    if mix_path is None or not mix_path.is_file():
        return []
    stems = {name: load_mono(path) for name, path in stem_paths.items() if path.is_file()}
    if not stems:
        return []
    mix = load_mono(mix_path)
    sample_rate = config.ANALYSIS_SR
    by_start: dict[float, dict[str, np.ndarray]] = {}
    if seconds == config.SEARCH_CLIP_SECONDS:
        window_frames = seconds * sample_rate
        # Each stem is limited by its own duration and the mix duration, so
        # a truncated stem leaves the other stems' later windows available.
        for name, audio in stems.items():
            stops = window_starts(min(len(mix), len(audio)) / sample_rate, seconds)
            # A nonempty mix shorter than 15 seconds gets one padded window.
            if not stops and 0 < len(mix) < window_frames and len(audio):
                stops = [0.0]
            for start in stops:
                by_start.setdefault(start, {})[name] = audio
    else:
        duration = min([len(mix), *(len(audio) for audio in stems.values())]) / sample_rate
        starts = window_starts(duration, seconds)
        if not starts and duration > 0:
            starts = [0.0]
        by_start = dict.fromkeys(starts, stems)
    output = []
    # Analyze aligned excerpts, then pack each stem's descriptors for SQLite.
    for start, window_stems in sorted(by_start.items()):
        # Slice at the same time so the mix's beat grid describes these stems.
        first = round(start * sample_rate)
        last = first + seconds * sample_rate
        mix_window = mix[first:last]
        stem_windows = {name: audio[first:last] for name, audio in window_stems.items()}
        if seconds == config.SEARCH_CLIP_SECONDS and len(mix_window) < seconds * sample_rate:
            mix_window = np.pad(mix_window, (0, seconds * sample_rate - len(mix_window)))
            stem_windows = {name: np.pad(audio, (0, seconds * sample_rate - len(audio)))
                            for name, audio in stem_windows.items()}
        try:
            vectors = extractor.analyze_search_window(mix_window, stem_windows)
        except ValueError:
            if seconds == config.SEARCH_CLIP_SECONDS:
                raise
            continue
        for stem, facets in vectors.items():
            if not all(facet in facets for facet in (config.TIMBRE, config.RHYTHM)):
                continue
            melody = facets.get(config.MELODY)
            # Keep the timestamp with the descriptors so search can locate
            # the best-matching part of a song.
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
    songs = {(dataset, track) for dataset, track, _ in _songs(index, seconds)}
    path = window_index_path(index.data_root, seconds)
    if not path.exists():
        return 0, len(songs)
    with closing(_read_connection(path)) as connection:
        complete = set(connection.execute(
            "SELECT dataset, track_id FROM completed WHERE instr(signature, ?) = 1",
            (f"{FEATURE_VERSION}:",),
        ))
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
                       refresh_existing: bool = True,
                       progress: Callable[[int, int, str], None] | None = None) -> tuple[int, int]:
    """Index saved clips one song at a time so an interrupted build can resume."""
    default_path = window_index_path(index.data_root, seconds)
    path = output or default_path
    songs = _songs(index, seconds, datasets)
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("workers and limit must be positive")
    with closing(_connect(path, seconds)) as connection:
        completed = {(dataset, track_id): signature for dataset, track_id, signature
                     in connection.execute("SELECT dataset, track_id, signature FROM completed")}
        failed = set(connection.execute("SELECT dataset, track_id FROM failures"))
        legacy_stems = {}
        # Carry forward compatible entries built with the earlier stem layout.
        if seconds == config.SEARCH_CLIP_SECONDS and not refresh_existing:
            rows = _included_rows(index, seconds, datasets)
            for (dataset, track), group in rows[rows["status"] == "ok"].groupby(["dataset", "track_id"]):
                legacy_stems[(dataset, track)] = tuple(sorted(set(group["stem"])))
        # Schedule new or changed tracks and retry recorded failures.
        pending = []
        for dataset, track_id, stem_names in songs:
            mix_path, stem_paths = _paths(index, dataset, track_id, stem_names)
            signature = _signature(mix_path, stem_paths, seconds)
            key = (dataset, track_id)
            previous = None if key in failed else completed.get(key)
            if previous == signature:
                continue
            old_names = legacy_stems.get((dataset, track_id))
            if previous and old_names:
                _, old_paths = _paths(index, dataset, track_id, old_names)
                if previous == _signature(mix_path, old_paths, seconds, complete_layout=False):
                    continue
            pending.append((dataset, track_id, signature, mix_path, stem_paths, seconds))
        completed_before = len(songs) - len(pending)
        if limit is not None:
            pending = pending[:limit]

        def save_results(iterator):
            """Write extraction results and progress from the parent process."""
            for number, (task, result) in enumerate(zip(pending, iterator), 1):
                dataset, track_id, signature, *_ = task
                windows, error = result
                # Replace a track's windows on success and record failures for retry.
                with connection:
                    if error is None:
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

        if not pending:
            return completed_before, len(songs)
        if workers == 1:
            save_results(map(_extract_task, pending))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                save_results(pool.map(_extract_task, pending))
    return completed_before + len(pending), len(songs)


def load_window_index(index: SimilarityIndex, stem: str, seconds: int = 15) -> SimilarityIndex:
    """Load indexed windows for the selected stem type into the score engine."""
    if stem not in config.STEM_NAMES:
        raise SearchError(f"Unsupported stem: {stem}.")
    complete, total = index_progress(index, seconds)
    if complete < total:
        raise SearchError(f"The {seconds}-second index is incomplete ({complete}/{total} songs).")
    path = window_index_path(index.data_root, seconds)
    if not path.is_file():
        raise SearchError(f"The {seconds}-second index has no saved windows.")

    # Read windows for the selected stem, including indexes created before melody was stored.
    with closing(_read_connection(path)) as connection:
        melody_column = "melody" if _has_melody_column(connection) else "NULL"
        saved = connection.execute(
            f"SELECT dataset, track_id, stem, start_ms, timbre, rhythm, {melody_column} "
            "FROM windows WHERE stem=? ORDER BY dataset, track_id, start_ms",
            (stem,),
        ).fetchall()
    saved = [row for row in saved
             if row[0] != "user_added" or (row[0], row[1]) in index.source_paths]
    if not saved:
        raise SearchError(f"No {seconds}-second {stem} windows could be indexed.")

    # Rebuild the in-memory rows and vectors while retaining catalog metadata.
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
    windows = copy(index)
    windows.rows = rows
    windows.vectors = vectors
    return windows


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
