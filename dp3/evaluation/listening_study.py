"""Build and record the single-listener PREVIEWS study."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import copy
import csv
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np
import pandas as pd
import soundfile as sf

from dp3 import config
from dp3.audio.features import FeatureExtractor, load_mono, pool
from dp3.query.search import SimilarityIndex
from dp3.library.stem_service import DATA_ROOT
from dp3.audio.upload import song_identity, song_tags_from_media, wav_bytes
from dp3.library.window_index import _read_connection, window_index_path


STEMS = ("vocals", "bass", "drums", "other")
ALGORITHMS = ("chroma_mfcc", "timbre_rhythm", "timbre_rhythm_melody")
SESSION_COUNT = 5
ANCHORS_PER_STEM = 10
RANK_SECONDS = 15
PLAY_SECONDS = 10
PLAY_OFFSET = (RANK_SECONDS - PLAY_SECONDS) / 2
CONFIDENCE = ("Guessing", "Somewhat sure", "Very sure")
SEED = 41075


def study_path(root: Path) -> Path:
    return root / "listening" / "previews_study.sqlite3"


def stem_path(root: Path, track: str, stem: str) -> Path:
    return root / "stems" / "previews" / track / f"{stem}.flac"


def _legacy_features(job):
    """Use the historical beat-synchronous descriptors on each full 15 s window."""
    track, mix_path, stems = job
    extractor = FeatureExtractor()
    mix = load_mono(mix_path)
    by_start = {}
    legacy = []
    sr = config.ANALYSIS_SR
    for stem, path, starts in stems:
        audio = load_mono(path)
        for start in starts:
            first = round(start * sr / 1000)
            stop = first + RANK_SECONDS * sr
            if start not in by_start:
                try:
                    _, by_start[start], _ = extractor.track_legacy_beats(mix[first:stop])
                except ValueError:
                    by_start[start] = None
            frames = by_start[start]
            if frames is None:
                continue
            window = audio[first:stop]
            chroma = pool(extractor.chroma_beats(window, frames))
            mfcc = pool(extractor.mfcc_beats(window, frames))
            legacy.append((track, stem, start, chroma.tobytes(), mfcc.tobytes()))
    return legacy


def _preview_windows(root):
    path = window_index_path(root, RANK_SECONDS)
    if not path.is_file():
        raise ValueError("Build the 15-second window index before preparing the listening test.")
    with closing(_read_connection(path)) as db:
        saved = db.execute(
            "SELECT track_id, stem, start_ms, timbre, rhythm, melody FROM windows "
            "WHERE dataset = 'previews' AND stem IN (?, ?, ?, ?) ORDER BY track_id, stem, start_ms",
            STEMS,
        ).fetchall()
    base = SimilarityIndex(pd.DataFrame(), {}, root)
    groups = defaultdict(lambda: defaultdict(list))
    for track, stem, start, *_ in saved:
        groups[track][stem].append(start)
    jobs = []
    identities = {}
    for track, stems in groups.items():
        mix = base.source_paths.get(("previews", track))
        if mix is None or not mix.is_file():
            continue
        playable = []
        for stem, starts in stems.items():
            path = stem_path(root, track, stem)
            if not path.is_file():
                continue
            info = sf.info(path)
            starts = [start for start in starts
                      if round((start / 1000 + PLAY_OFFSET + PLAY_SECONDS) * info.samplerate)
                      <= info.frames]
            if starts:
                playable.append((stem, path, starts))
        if not playable:
            continue
        title, artist = song_identity(mix.name, *song_tags_from_media(mix))
        identities[track] = tuple(
            "".join(char for char in unicodedata.normalize("NFKC", value or "").casefold()
                    if char.isalnum())
            for value in (title, artist)
        )
        jobs.append((track, mix, playable))
    return saved, jobs, identities


def _legacy_index(db, jobs, workers, progress):
    """Cache finished songs so an interrupted preparation can resume."""
    db.executescript("""
        CREATE TABLE IF NOT EXISTS legacy_windows (
            track TEXT, stem TEXT, start INTEGER, chroma BLOB, mfcc BLOB,
            PRIMARY KEY (track, stem, start)
        );
        CREATE TABLE IF NOT EXISTS legacy_complete (track TEXT PRIMARY KEY, signature TEXT);
    """)
    saved = dict(db.execute("SELECT track, signature FROM legacy_complete"))
    pending = []
    for job in jobs:
        track, mix, stems = job
        signature = repr((mix.stat().st_mtime_ns, [
            (stem, path.stat().st_mtime_ns, starts) for stem, path, starts in stems
        ]))
        if saved.get(track) != signature:
            pending.append((job, signature))

    def store_results(results):
        for count, ((job, signature), rows) in enumerate(zip(pending, results), 1):
            with db:
                db.execute("DELETE FROM legacy_windows WHERE track = ?", (job[0],))
                db.executemany("INSERT INTO legacy_windows VALUES (?, ?, ?, ?, ?)", rows)
                db.execute("INSERT OR REPLACE INTO legacy_complete VALUES (?, ?)", (job[0], signature))
            if count % 20 == 0 or count == len(pending):
                progress(len(jobs) - len(pending) + count, len(jobs))

    if workers == 1:
        store_results(map(_legacy_features, (job for job, _ in pending)))
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            store_results(pool.map(_legacy_features, (job for job, _ in pending), chunksize=4))
    return {(track, stem, start): (chroma, mfcc) for track, stem, start, chroma, mfcc
            in db.execute("SELECT track, stem, start, chroma, mfcc FROM legacy_windows")}


def _build_trials(root, saved, legacy, identities, rng):
    trials = []
    used_anchors = set()
    names = ("chroma", "mfcc", config.TIMBRE, config.RHYTHM, config.MELODY)
    settings = {name: [] for name in STEMS}
    for track, stem, start, timbre, rhythm, melody in saved:
        if (track, stem, start) in legacy and track in identities:
            settings[stem].append((track, start, *legacy[(track, stem, start)], timbre, rhythm, melody))

    for stem, windows in settings.items():
        rows = pd.DataFrame([
            dict(dataset="previews", track_id=track, stem=stem, status="ok", row=i,
                 window_start_seconds=start / 1000, window_duration_seconds=RANK_SECONDS)
            for i, (track, start, *_) in enumerate(windows)
        ])
        if rows.empty:
            raise ValueError(f"No eligible PREVIEWS {stem} windows are available.")
        dimensions = {"chroma": config.CHROMA_DIM, "mfcc": config.MFCC_DIM,
                      **config.FACET_DIMENSIONS}
        vectors = {
            name: np.stack([np.frombuffer(record[2 + i], dtype="<f4")
                            if record[2 + i] is not None else np.zeros(dimensions[name], dtype=np.float32)
                            for record in windows])
            for i, name in enumerate(names)
        }
        index = SimilarityIndex(rows, vectors, root)
        by_track = rows.groupby("track_id", sort=True).indices
        ordering = rng.permutation(list(by_track))
        selected = 0
        for anchor in ordering:
            anchor = str(anchor)
            identity = identities[anchor]
            if identity in used_anchors:
                continue
            source_row = int(rng.choice(by_track[anchor]))
            eligible = rows["track_id"].map(identities).map(lambda item: item != identity).to_numpy()
            if not eligible.any():
                continue
            candidates = copy(index)
            candidates.rows = rows[eligible]
            random_track = str(rng.choice(candidates.rows["track_id"].unique()))
            random_row = int(rng.choice(by_track[random_track]))
            random_clip = (random_track, windows[random_row][1])
            source = (anchor, windows[source_row][1])

            # Historical Chroma + MFCC concatenates two standardized blocks.
            # Each block is scaled by the square root of its dimension.
            blocks = []
            query = []
            for name in ("chroma", "mfcc"):
                values = vectors[name][eligible]
                mean, scale = values.mean(axis=0), values.std(axis=0) + 1e-8
                blocks.append((values - mean) / scale / np.sqrt(values.shape[1]))
                query.append((vectors[name][source_row] - mean) / scale / np.sqrt(values.shape[1]))
            matrix, target = np.hstack(blocks), np.concatenate(query)
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = (matrix @ target) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(target))
            if not np.isfinite(scores).any():
                continue
            top = windows[np.flatnonzero(eligible)[np.nanargmax(scores)]]
            ranked = [(top[0], top[1])]
            facets = {name: vectors[name][source_row] for name in (config.TIMBRE, config.RHYTHM)}
            try:
                for melody in ((False,) if stem == "drums" else (False, True)):
                    query = {**facets, config.MELODY: vectors[config.MELODY][source_row]} if melody else facets
                    result = candidates.search(stem, query, limit=1)
                    if result:
                        ranked.append((result[0].track_id, round(result[0].match_start_seconds * 1000)))
            except ValueError:
                continue
            conditions = ALGORITHMS[:len(ranked)]
            if len(ranked) != (2 if stem == "drums" else 3):
                continue
            duplicates = {}
            for offset, (algorithm, result) in enumerate(zip(conditions, ranked)):
                if result in duplicates:
                    duplicates[result]["algorithms"].append(algorithm)
                    continue
                result_first = bool(rng.integers(2))
                a, b = (result, random_clip) if result_first else (random_clip, result)
                trial = dict(session=(selected + offset) % SESSION_COUNT + 1, stem=stem,
                             anchor=source, a=a, b=b, algorithms=[algorithm],
                             algorithm_side="A" if result_first else "B")
                trials.append(trial)
                duplicates[result] = trial
            used_anchors.add(identity)
            selected += 1
            if selected == ANCHORS_PER_STEM:
                break
        if selected != ANCHORS_PER_STEM:
            raise ValueError(f"Could only prepare {selected} eligible {stem} anchors.")
    return trials


def prepare_study(root=DATA_ROOT, *, workers=4, progress=lambda done, total: None):
    path = study_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY, session INTEGER, stem TEXT,
                anchor_track TEXT, anchor_start INTEGER, a_track TEXT, a_start INTEGER,
                b_track TEXT, b_start INTEGER, algorithms TEXT, algorithm_side TEXT,
                choice TEXT, confidence TEXT, recorded_at TEXT
            )
        """)
        if db.execute("SELECT 1 FROM trials LIMIT 1").fetchone():
            return
        saved, jobs, identities = _preview_windows(root)
        legacy = _legacy_index(db, jobs, workers, progress)
        rng = np.random.default_rng(SEED)
        trials = _build_trials(root, saved, legacy, identities, rng)
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM trials LIMIT 1").fetchone():
                return
            for session in range(1, SESSION_COUNT + 1):
                group = [trial for trial in trials if trial["session"] == session]
                for trial in rng.permutation(group):
                    db.execute("""
                        INSERT INTO trials (session, stem, anchor_track, anchor_start,
                                            a_track, a_start, b_track, b_start,
                                            algorithms, algorithm_side, choice)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (session, trial["stem"], *trial["anchor"], *trial["a"], *trial["b"],
                          "|".join(trial["algorithms"]), trial["algorithm_side"],
                          "tie" if trial["a"] == trial["b"] else None))


def read_trials(root):
    path = study_path(root)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'trials'").fetchone():
            return []
        return db.execute("SELECT * FROM trials ORDER BY id").fetchall()


def record_choice(root, trial_id, choice, confidence):
    if choice not in ("A", "B") or confidence not in CONFIDENCE:
        raise ValueError("Choose A or B and rate your confidence.")
    with closing(sqlite3.connect(study_path(root))) as db, db:
        db.execute("UPDATE trials SET choice = ?, confidence = ?, recorded_at = ? "
                   "WHERE id = ? AND choice IS NULL",
                   (choice, confidence, datetime.now(timezone.utc).isoformat(), trial_id))


def export_csv(trials):
    buffer = StringIO()
    columns = ("trial_id", "session", "stem", "algorithm", "outcome", "choice", "confidence",
               "algorithm_side", "anchor_track", "anchor_start_ms", "a_track", "a_start_ms",
               "b_track", "b_start_ms", "recorded_at_utc")
    writer = csv.writer(buffer)
    writer.writerow(columns)
    for trial in trials:
        choice = trial["choice"]
        if choice is None:
            continue
        outcome = "tie" if choice == "tie" else "win" if choice == trial["algorithm_side"] else "loss"
        algorithms = trial["algorithms"].split("|")
        if trial["stem"] == "drums" and ALGORITHMS[1] in algorithms:
            algorithms.append(ALGORITHMS[2])
        for algorithm in algorithms:
            writer.writerow((trial["id"], trial["session"], trial["stem"], algorithm, outcome,
                             choice, trial["confidence"], trial["algorithm_side"],
                             trial["anchor_track"], trial["anchor_start"],
                             trial["a_track"], trial["a_start"], trial["b_track"], trial["b_start"],
                             trial["recorded_at"]))
    return buffer.getvalue()


def playback(root, track, stem, start_ms):
    path = stem_path(root, track, stem)
    with sf.SoundFile(path) as file:
        sr = file.samplerate
        file.seek(round((start_ms / 1000 + PLAY_OFFSET) * sr))
        samples = file.read(PLAY_SECONDS * sr, dtype="float32")
    if len(samples) != PLAY_SECONDS * sr:
        raise ValueError("The saved stem does not contain the full playback excerpt.")
    rms, peak = np.sqrt(np.mean(samples ** 2)), np.max(np.abs(samples))
    if rms > 0:
        samples *= min(0.10 / rms, 0.98 / peak)
    return wav_bytes(samples, sr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare_study(workers=args.workers,
                  progress=lambda done, total: print(f"Prepared legacy features for {done}/{total} songs", flush=True))
    print(f"Listening study ready: {study_path(DATA_ROOT)}", flush=True)
