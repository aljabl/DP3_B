"""Local MuQ embeddings for 15-second catalog windows."""

from contextlib import closing
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sqlite3
from threading import Lock

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from dp3 import config
from .search import SearchError, SimilarityIndex
from dp3.library.window_index import _paths, _songs, window_starts

DATASETS = {"fma", "harmonix", "previews", "user_added", "other"}
MODEL = "OpenMuQ/MuQ-large-msd-iter"
REVISION = "0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
RATE = 24000
EMBED_BATCH_SIZE = 4
SCORE_BATCH_SIZE = 2048
_INFERENCE = Lock()


@lru_cache(maxsize=1)
def _model():
    import torch
    try:
        from muq import MuQ
    except ImportError as exc:
        raise SearchError("Install MuQ with python -m pip install -r requirements-muq.txt "
                          f"and restart the app. ({exc})") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
    model = MuQ.from_pretrained(MODEL, revision=REVISION)
    return model.to(device).eval(), device


def embed(audio: np.ndarray) -> np.ndarray:
    """Mean-pool each row of equal-length mono audio and normalize for cosine search."""
    import torch

    with _INFERENCE, torch.inference_mode():
        model, device = _model()
        output = model(torch.from_numpy(audio).to(device), output_hidden_states=False)
        vectors = output.last_hidden_state.mean(dim=1).cpu().numpy()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise SearchError("MuQ returned an invalid embedding.")
    return vectors / norms


def query_vector(data: bytes, seconds: int) -> np.ndarray:
    """Decode the query stem at the model's rate and embed it if audible."""
    audio, _ = librosa.load(BytesIO(data), sr=RATE, mono=True, duration=seconds)
    if not len(audio) or np.max(np.abs(audio)) < 1e-5:
        raise SearchError("Choose a louder stem for MuQ search.")
    return embed(audio[None, :])[0]


def index_path(root: Path, seconds: int) -> Path:
    return root / "index" / f"muq_{seconds}.sqlite3"


def _windows(path: Path, seconds: int, *, mix: Path):
    audio, _ = librosa.load(path, sr=RATE, mono=True)
    duration = len(audio) / RATE
    short_mix = False
    if seconds == config.SEARCH_CLIP_SECONDS:
        try:
            mix_duration = sf.info(mix).duration
            short_mix = 0 < mix_duration < seconds
            duration = min(duration, mix_duration)
        except (OSError, sf.SoundFileError):
            return []
    starts = window_starts(duration, seconds)
    if short_mix and len(audio):
        starts = [0.0]
    if seconds == 30 and not starts and len(audio):
        starts = [0.0]
    clips = []
    offsets = []
    for start in starts:
        first = round(start * RATE)
        clip = audio[first:first + seconds * RATE]
        if seconds == config.SEARCH_CLIP_SECONDS:
            clip = np.pad(clip, (0, seconds * RATE - len(clip)))
        if seconds == config.SEARCH_CLIP_SECONDS or np.max(np.abs(clip)) >= 1e-5:
            offsets.append(round(start * 1000))
            clips.append(clip)
    if not clips:
        return []
    length = min(map(len, clips))
    batch = np.stack([clip[:length] for clip in clips])
    audible = np.max(np.abs(batch), axis=1) >= 1e-5
    if not audible.any():
        # A zero-vector sentinel has no embedding dimension and still records the window.
        return [(offset, b"") for offset in offsets]
    active = batch[audible]
    embedded = np.concatenate([
        embed(active[i:i + EMBED_BATCH_SIZE]) for i in range(0, len(active), EMBED_BATCH_SIZE)
    ])
    vectors = np.zeros((len(clips), embedded.shape[1]), dtype=np.float32)
    vectors[audible] = embedded
    return [(offset, vector.astype("<f4").tobytes()) for offset, vector in zip(offsets, vectors)]


def _sources(index, seconds, selected_stem=None):
    # Make newly saved snippets searchable early during the first build.
    for dataset, track, stems in reversed(_songs(index, seconds, DATASETS)):
        if selected_stem is not None:
            if selected_stem not in stems:
                continue
            stems = (selected_stem,)
        mix, paths = _paths(index, dataset, track, stems)
        if mix is None or not mix.is_file():
            continue
        if seconds == config.SEARCH_CLIP_SECONDS:
            try:
                short_mix = sf.info(mix).duration < seconds
            except (OSError, sf.SoundFileError):
                continue
        else:
            short_mix = False
        for stem, path in paths.items():
            if path.is_file():
                stat = path.stat()
                signature = f"{REVISION}:mean-v1:{stat.st_size}:{stat.st_mtime_ns}"
                if short_mix:
                    signature += ":padded"
                yield (dataset, track, stem), path, mix, signature


def build(index: SimilarityIndex, *, seconds: int):
    """Build or refresh the MuQ window embeddings for changed source stems."""
    path = index_path(index.data_root, seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""CREATE TABLE IF NOT EXISTS stems (
            dataset TEXT, track TEXT, stem TEXT, signature TEXT,
            PRIMARY KEY(dataset, track, stem))""")
        db.execute("""CREATE TABLE IF NOT EXISTS windows (
            dataset TEXT, track TEXT, stem TEXT, start_ms INTEGER, vector BLOB,
            PRIMARY KEY(dataset, track, stem, start_ms))""")
        saved = {(d, t, s): sig for d, t, s, sig in db.execute("SELECT * FROM stems")}
        pending = [(key, source, mix, sig) for key, source, mix, sig in _sources(index, seconds)
                   if saved.get(key) != sig]
        for key, source, mix, signature in pending:
            # An offline build and the app may be working through the same queue.
            current = db.execute("SELECT signature FROM stems WHERE dataset=? AND track=? AND stem=?",
                                 key).fetchone()
            if current == (signature,):
                continue
            windows = _windows(source, seconds, mix=mix)
            # Save a stem's windows and matching signature in one transaction.
            with db:
                db.execute("DELETE FROM windows WHERE dataset=? AND track=? AND stem=?", key)
                db.executemany("INSERT INTO windows VALUES (?,?,?,?,?)",
                               ((*key, start, vector) for start, vector in windows))
                db.execute("INSERT OR REPLACE INTO stems VALUES (?,?,?,?)", (*key, signature))



def count_stems(path: Path) -> int:
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            return db.execute("SELECT COUNT(*) FROM stems").fetchone()[0]
    except sqlite3.OperationalError:
        return 0


def search(index: SimilarityIndex, data: bytes, stem: str, seconds: int, upload, *, limit: int = 500):
    """Rank indexed windows for the selected stem by MuQ embedding similarity."""
    path = index_path(index.data_root, seconds)
    rows = []
    scores = []
    vectors = []
    query = None

    def score_batch():
        # Dot products of the normalized embeddings give cosine scores.
        active = np.array([vector.size == query.size and np.any(vector) for vector in vectors])
        batch_scores = np.full(len(vectors), -1.0, dtype=np.float32)
        if np.any(active):
            batch_scores[active] = np.stack([vector for vector, valid in zip(vectors, active)
                                             if valid]) @ query
        scores.extend(batch_scores)
        vectors.clear()

    # Read only current same-stem windows and embed the query on its first match.
    if path.is_file():
        valid = {key: sig for key, _, _, sig in _sources(index, seconds, selected_stem=stem)}
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            for dataset, track, name, start, blob, signature in db.execute("""
                    SELECT dataset, track, stem, start_ms, vector, signature
                    FROM windows JOIN stems USING(dataset, track, stem)
                    WHERE stem=?
                    ORDER BY dataset, track, start_ms""", (stem,)):
                if valid.get((dataset, track, name)) == signature:
                    if query is None:
                        query = query_vector(data, seconds)
                    rows.append((dataset, track, name, start / 1000, seconds))
                    vectors.append(np.frombuffer(blob, dtype="<f4"))
                    if len(vectors) == SCORE_BATCH_SIZE:
                        score_batch()
    if not rows:
        raise SearchError("No matching MuQ windows are ready for this stem.")

    # Score the final batch and resolve results to one playable excerpt per song.
    candidates = pd.DataFrame(rows, columns=["dataset", "track_id", "stem",
                                             "window_start_seconds", "window_duration_seconds"])
    if vectors:
        score_batch()
    return index.ranked_results(candidates, np.asarray(scores), upload, limit, distinct_songs=True)


if __name__ == "__main__":
    from copy import copy

    base = SimilarityIndex.load()
    # Process small batches so newly saved excerpts can become searchable early.
    rows = base.rows[base.rows["dataset"].isin(DATASETS)].sort_values(
        ["dataset", "track_id"], ascending=False
    )
    batch = copy(base)
    for start in range(0, len(rows), 48):
        batch.rows = rows.iloc[start:start + 48]
        build(batch, seconds=config.SEARCH_CLIP_SECONDS)
        print(f"Checked {start + len(batch.rows)}/{len(rows)} catalog rows", flush=True)
