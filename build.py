"""Offline index build: download -> separate -> extract -> table, for one dataset.

    python build.py --dataset harmonix --stage all
    python build.py --dataset harmonix --stage extract --limit 3

Every stage skips tracks that are already cached, so an interrupted run can
simply be started again.
"""

import argparse
import json
import os
from io import BytesIO
from tempfile import TemporaryDirectory
import time
import traceback
import numpy as np
import pandas as pd
import soundfile as sf

from pathlib import Path

from datasets import harmonix_download, get_tracks
from dp3 import config
from dp3.cache import StemCache, FeatureCache, RunLog
from dp3.separation import StemSeparator
from dp3.features import FeatureExtractor, load_mono
from dp3.facets import FacetPolicy
from dp3.evaluate import ListeningTest
from dp3.save_audio import upload_feature_record
from dp3.stem_service import load_or_separate, stem_names
from dp3.upload import CLIP_TOLERANCE_SECONDS, inspect_audio, whole_clip_audio

SEPARATION_COLUMNS = ["file_id", "status", "time_s", "residual", "error"]
EXTRACTION_COLUMNS = ["file_id", "status", "time_s", "tempo", "n_beats",
                      "n_stems_ok", "n_stems_silent", "beat_time_s",
                      "stems_time_s", "chroma_time_s", "mfcc_time_s", "error"]
DATASET_COLUMNS = ["dataset", "track_id", "stem", "status", "rms_db", "row",
                   "meter_beats", "meter_confidence"]

PROJECT_ROOT = Path(__file__).resolve().parent


def describe_error(e: Exception) -> str:
    """One-line description: exception type, message, and where it was raised.

    Locations read "folder/file.py:LINE in function". If the error was raised inside
    a library (e.g. demucs/apply.py), the innermost frame from this project that led
    there is added as "called from ...".
    """
    frames = traceback.extract_tb(e.__traceback__)

    def fmt(f):
        return f"{'/'.join(Path(f.filename).parts[-2:])}:{f.lineno} in {f.name}"

    where = fmt(frames[-1])                                  # innermost frame
    ours = [f for f in frames if Path(f.filename).resolve().is_relative_to(PROJECT_ROOT)]

    if ours and ours[-1] is not frames[-1]:
        where += f", called from {fmt(ours[-1])}"

    message = str(e).replace("\n", " ")[:200]
    return f"{type(e).__name__}: {message} [{where}]"

def run_stage(tracks, is_cached, log: RunLog, process) -> int:
    """Skip cached tracks; for the rest call process(track) -> dict of log fields.
    process is responsible for saving its result to the cache (saves are atomic).
    A track that raises is logged as failed and left uncached, so it is retried next run."""

    failures = 0
    for i, track in enumerate(tracks, 1):
        start = time.perf_counter()
        try:
            if is_cached(track):
                print(f"[{i}/{len(tracks)}] skip {track.file_id} (cached)")
                continue
            print(f"[{i}/{len(tracks)}] {track.file_id}")
            fields = process(track)

        except Exception as e:
            # Log and skip failed track
            error = describe_error(e)
            print(f"  FAILED {track.file_id}: {error}")
            log.add(file_id=track.file_id, status="failed", error=error)
            failures += 1
            continue

        log.add(file_id=track.file_id, status="ok",
                time_s=round(time.perf_counter() - start, 2), **fields)
    return failures

def stage_separate(tracks, dataset: str):
    if dataset == "user_added":
        return stage_separate_library(tracks)
    # Get existing stems
    cache = StemCache(config.stems_dir(dataset))

    if all(cache.has(t.file_id) for t in tracks):
        print("separate: everything cached")
        return 0

    separator = StemSeparator()

    def process(track):
        stems, residual = separator.separate(track.path)
        cache.save(track.file_id, stems, separator.sample_rate)
        return {"residual": round(residual, 4)}

    return run_stage(tracks, lambda t: cache.has(t.file_id),
                     RunLog(cache.root / "separation_log.csv", SEPARATION_COLUMNS), process)

def stage_extract(tracks, dataset:str):
    if dataset == "user_added":
        return stage_extract_library(tracks)
    stems_cache = StemCache(config.stems_dir(dataset))
    cache = FeatureCache(config.features_dir(dataset))
    extractor = FeatureExtractor()

    # Older caches contain chroma/MFCC only. Reuse those arrays and compute
    # just the newly required facets from saved stems before the table stage.
    for track in tracks:
        if not cache.has(track.file_id):
            continue
        try:
            backfill_facets(cache, stems_cache, extractor, track.file_id)
        except Exception as e:
            print(f"extract: FAILED backfill {track.file_id}: {describe_error(e)}")

    def process(track):
        if not stems_cache.has(track.file_id):
            raise FileNotFoundError("stems not found (run the separate stage first)")

        mix = load_mono(track.path)
        stems = {name: load_mono(p) for name, p in stems_cache.paths(track.file_id).items()}
        result = extractor.analyze(mix, stems)
        cache.save(track.file_id, result)
        statuses = [s["status"] for s in result["stems"].values()]

        return {"tempo": round(result["tempo"], 1), "n_beats": result["n_beats"],
                "n_stems_ok": statuses.count("ok"), "n_stems_silent": statuses.count("silent"),
                "beat_time_s": round(result["beat_time_s"], 2),
                "stems_time_s": round(result["stems_time_s"], 2),
                "chroma_time_s": round(result["chroma_time_s"], 2),
                "mfcc_time_s": round(result["mfcc_time_s"], 2)}

    return run_stage(tracks, lambda t: cache.has(t.file_id),
                     RunLog(cache.root / "features_log.csv", EXTRACTION_COLUMNS), process)


def library_features(track) -> tuple[Path, dict]:
    folder = config.features_dir("user_added") / track.file_id
    try:
        meta = json.loads((folder / "meta.json").read_text())
    except FileNotFoundError:
        meta = {}
    return folder, meta


def library_model(meta: dict, paths: dict[str, Path]) -> str:
    if meta.get("model_name") in config.SEPARATION_MODELS:
        return meta["model_name"]
    names = {row["stem"] for row in meta.get("rows", ())} or set(paths)
    return next((model for model, sources in config.SEPARATION_MODELS.items() if names == set(sources)),
                config.SEPARATION_MODEL)


def readable_stem(path: Path, duration: float) -> bool:
    try:
        info = sf.info(path)
        return info.frames > 0 and abs(info.duration - duration) <= CLIP_TOLERANCE_SECONDS
    except (OSError, sf.LibsndfileError):
        return False


def library_stems(track, cache: StemCache, meta: dict) -> tuple[str, set[str]]:
    paths = cache.paths(track.file_id)
    model = library_model(meta, paths)
    needed = set(stem_names(model))
    if not needed.intersection(paths):
        return model, needed
    duration = sf.info(track.path).duration
    return model, {name for name in needed if name not in paths or not readable_stem(paths[name], duration)}


def stage_separate_library(tracks) -> int:
    cache = StemCache(config.stems_dir("user_added"))
    models = {}

    def get_model(name):
        if name not in models:
            models[name] = StemSeparator(name)
        return models[name]

    def plan(track):
        _, meta = library_features(track)
        return library_stems(track, cache, meta)

    def process(track):
        model, missing = plan(track)
        upload = inspect_audio(track.path.name, track.path.read_bytes())
        upload.clip_seconds = track.clip_seconds
        upload.clip_start_seconds = 0.0
        upload.clip_bytes = whole_clip_audio(upload, None)
        ram_cache = {}
        stems, _ = load_or_separate(upload, ram_cache, get_model, data_root=config.DATA, model_name=model)
        with TemporaryDirectory(prefix=f".{track.file_id}-", dir=cache.root) as temp:
            folder = Path(temp)
            for name in sorted(missing):
                audio, rate = sf.read(BytesIO(stems[name]), dtype="float32", always_2d=True)
                sf.write(folder / f"{name}.flac", audio, rate, subtype="PCM_16")
            destination = cache.path(track.file_id)
            destination.mkdir(exist_ok=True)
            for path in folder.iterdir():
                path.replace(destination / path.name)
        return {}

    return run_stage(tracks, lambda track: not plan(track)[1],
                     RunLog(cache.root / "separation_log.csv", SEPARATION_COLUMNS), process)


def stage_extract_library(tracks) -> int:
    stems_cache = StemCache(config.stems_dir("user_added"))
    features_root = config.features_dir("user_added")
    features_root.mkdir(parents=True, exist_ok=True)
    extractor = FeatureExtractor()

    def is_cached(track):
        folder, meta = library_features(track)
        model, missing = library_stems(track, stems_cache, meta)
        vectors_path = folder / "vectors.npz"
        if missing or not vectors_path.is_file() or not meta.get("rows"):
            return False
        stem_paths = stems_cache.paths(track.file_id)
        stems_updated = max(stem_paths[name].stat().st_mtime_ns for name in stem_names(model))
        inputs_updated = max(stems_updated, track.path.stat().st_mtime_ns)
        if min(vectors_path.stat().st_mtime_ns, (folder / "meta.json").stat().st_mtime_ns) < inputs_updated:
            return False
        try:
            with np.load(vectors_path, allow_pickle=False) as saved:
                return all(facet in saved.files for facet in config.IMPLEMENTED_FACETS)
        except (OSError, ValueError):
            return False

    def process(track):
        folder, meta = library_features(track)
        model, missing = library_stems(track, stems_cache, meta)
        if missing:
            raise FileNotFoundError(f"missing or unreadable stems ({', '.join(sorted(missing))})")
        paths = stems_cache.paths(track.file_id)
        features = extractor.analyze(load_mono(track.path),
                                     {name: load_mono(paths[name]) for name in stem_names(model)})
        fields, vectors = upload_feature_record(features)
        meta.update(fields, model_name=model)
        folder.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".extract-", dir=folder) as temp:
            staged = Path(temp)
            np.savez_compressed(staged / "vectors.npz", **vectors)
            (staged / "meta.json").write_text(json.dumps(meta))
            (staged / "vectors.npz").replace(folder / "vectors.npz")
            (staged / "meta.json").replace(folder / "meta.json")
        os.utime(features_root)
        statuses = [row["status"] for row in fields["rows"]]
        return {"tempo": round(features["tempo"], 1), "n_beats": features["n_beats"],
                "n_stems_ok": statuses.count("ok"), "n_stems_silent": statuses.count("silent"),
                **{k: features[k] for k in ("beat_time_s", "stems_time_s", "chroma_time_s", "mfcc_time_s")}}

    return run_stage(tracks, is_cached, RunLog(features_root / "features_log.csv", EXTRACTION_COLUMNS),
                     process)


def backfill_facets(cache: FeatureCache, stems_cache: StemCache,
                    extractor: FeatureExtractor, track_id: str) -> None:
    """Add missing facet vectors to an existing cache using saved stems."""
    missing = cache.missing_facets(track_id)
    if not missing:
        return
    paths = stems_cache.paths(track_id)
    rhythm_context = None
    loaded_audio = {}
    if any(config.RHYTHM in facets for facets in missing.values()):
        # Old caches have the beat grid, but not the original mix. Sum saved
        # Demucs stems to recover the common accent pattern for meter.
        cached = cache.load(track_id)
        loaded_audio = {stem: load_mono(path) for stem, path in paths.items()}
        if not loaded_audio:
            raise FileNotFoundError(f"saved stems are missing for {track_id}")
        length = min(map(len, loaded_audio.values()))
        mix = np.sum([audio[:length] for audio in loaded_audio.values()], axis=0)
        rhythm_context = extractor.extractors[config.RHYTHM].context(
            mix, cached["beat_times"], cached["tempo"]
        )
    additions = {}
    for stem, facets in missing.items():
        if stem not in paths:
            if facets == (config.MELODY,):
                continue
            raise FileNotFoundError(f"saved {stem} stem is missing for {track_id}")
        audio = loaded_audio.get(stem)
        if audio is None:
            audio = load_mono(paths[stem])
        additions[stem] = {
            facet: (extractor.extractors[facet].extract(audio, rhythm_context)
                    if facet == config.RHYTHM else extractor.extractors[facet].extract(audio))
            for facet in facets
        }
    metadata = ({"meter_beats": rhythm_context.meter_beats,
                 "meter_confidence": rhythm_context.meter_confidence}
                if rhythm_context else None)
    if additions:
        cache.add_facets(track_id, additions, metadata)
        print(f"backfilled {track_id} ({', '.join(sorted(additions))})")


def backfill_upload_melody(features_dir: Path, stems_dir: Path, extractor) -> None:
    """Upgrade saved upload vectors when the stems needed for melody are readable."""
    policy = FacetPolicy()
    for folder in sorted(features_dir.iterdir()):
        path = folder / "vectors.npz"
        if folder.name.startswith(".") or not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as saved:
                if config.MELODY in saved.files:
                    continue
                vectors = {facet: saved[facet] for facet in saved.files}
            rows = json.loads((folder / "meta.json").read_text())["rows"]
            melody = np.zeros((len(vectors[config.TIMBRE]), config.MELODY_DIM), dtype=np.float32)
            for row in rows:
                stem = row["stem"]
                position = int(row["row"])
                if position < 0 or config.MELODY not in policy.facets_for(stem):
                    continue
                audio = load_mono(stems_dir / folder.name / f"{stem}.flac")
                melody[position] = extractor.extract(audio)
        except (OSError, ValueError, KeyError, IndexError, sf.LibsndfileError) as exc:
            print(f"melody: could not backfill upload {folder.name}: {exc}")
            continue
        vectors[config.MELODY] = melody
        with TemporaryDirectory(prefix=".melody-", dir=folder) as directory:
            temporary = Path(directory) / path.name
            np.savez_compressed(temporary, **vectors)
            temporary.replace(path)


def stage_table():
    """Collect the pooled vectors of every dataset under data/features into one table:
    data/index/embeddings_index.csv (stem rows, vector positions, and meter estimates) and
    data/index/embeddings.npz (implemented facets; `row` indexes into them, -1 for silent stems).
    Vectors are stored raw: standardizing / combining them is done when the search index is built."""

    rows, chroma, mfcc = [], [], []
    policy = FacetPolicy()
    facets = policy.indexed_facets()
    facet_vectors = {facet: [] for facet in facets}
    features_root = config.DATA / "features"

    if not features_root.exists():
        raise SystemExit("table: no features found (run the extract stage first)")

    for dataset_dir in sorted(p for p in features_root.iterdir() if p.is_dir()):
        cache = FeatureCache(dataset_dir)
        stems_cache = StemCache(config.stems_dir(dataset_dir.name))
        extractor = FeatureExtractor()
        if dataset_dir.name == "user_added":
            backfill_upload_melody(dataset_dir, stems_cache.root, extractor.extractors[config.MELODY])
            continue

        for track_id in cache.keys():
            backfill_facets(cache, stems_cache, extractor, track_id)
            try:
                result = cache.load(track_id)
            except FileNotFoundError:
                print(f"load: file {track_id} not found")
                continue

            for stem, s in result["stems"].items():
                row = {"dataset": dataset_dir.name, "track_id": track_id, "stem": stem,
                       "status": s["status"], "rms_db": s["rms_db"], "row": -1,
                       "meter_beats": result.get("meter_beats"),
                       "meter_confidence": result.get("meter_confidence", 0.0)}
                if s["status"] == "ok":
                    applicable = policy.facets_for(stem)
                    missing = [facet for facet in applicable
                               if facet != config.MELODY and facet not in s]
                    if missing:
                        raise RuntimeError(
                            f"{dataset_dir.name}/{track_id}/{stem} lacks {', '.join(missing)}; "
                            f"run python build.py --dataset {dataset_dir.name} --stage extract"
                        )
                    row["row"] = len(chroma)
                    chroma.append(s["chroma"])
                    mfcc.append(s["mfcc"])
                    for facet in facets:
                        facet_vectors[facet].append(s.get(facet) if facet in applicable else None)

                rows.append(row)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {
        "chroma": np.stack(chroma) if chroma else np.empty((0, config.CHROMA_DIM), np.float32),
        "mfcc": np.stack(mfcc) if mfcc else np.empty((0, config.MFCC_DIM), np.float32),
    }
    for facet, vectors in facet_vectors.items():
        first = next((vector for vector in vectors if vector is not None), None)
        dimension = len(first) if first is not None else config.FACET_DIMENSIONS[facet]
        arrays[facet] = (np.stack([vector if vector is not None else np.zeros(dimension, np.float32)
                                   for vector in vectors]) if vectors else np.empty((0, dimension), np.float32))
    csv_tmp = config.INDEX_DIR / "embeddings_index.csv.tmp"
    npz_tmp = config.INDEX_DIR / "embeddings.npz.tmp"
    try:
        pd.DataFrame(rows, columns=DATASET_COLUMNS).to_csv(csv_tmp, index=False)
        with npz_tmp.open("wb") as output:
            np.savez_compressed(output, **arrays)
        os.replace(npz_tmp, config.INDEX_DIR / "embeddings.npz")
        os.replace(csv_tmp, config.INDEX_DIR / "embeddings_index.csv")
    finally:
        csv_tmp.unlink(missing_ok=True)
        npz_tmp.unlink(missing_ok=True)

    print(f"table: {len(rows)} stem rows ({len(chroma)} ok) -> {config.INDEX_DIR}")

def latest_ok(log_path: Path, columns: list) -> pd.DataFrame:
    """Successful rows of a run log, one per track (the latest if it was logged more than once)."""

    log = pd.read_csv(log_path)
    log = log[log["status"] == "ok"].drop_duplicates("file_id", keep="last")
    return log.set_index("file_id")[columns]


def stage_timing(dataset: str):
    """Seconds per song for separation, beat tracking, chroma and MFCC, plus each descriptor's cost.
    Beat tracking is shared by all descriptors, so it is not part of their cost."""

    separation = latest_ok(config.stems_dir(dataset) / "separation_log.csv", ["time_s"])
    features = latest_ok(config.features_dir(dataset) / "features_log.csv",
                         ["beat_time_s", "chroma_time_s", "mfcc_time_s"])
    songs = separation.rename(columns={"time_s": "separation_s"}).join(features, how="inner")
    songs["total_s"] = songs.sum(axis=1)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    songs.to_csv(config.INDEX_DIR / f"timing_per_song_{dataset}.csv")

    print(songs.describe(percentiles=[0.5, 0.9]).round(2).T)
    chroma, mfcc = songs["chroma_time_s"].mean(), songs["mfcc_time_s"].mean()
    print(f"\nMean extraction cost per song: chroma {chroma:.2f}s, mfcc {mfcc:.2f}s, "
          f"combined {chroma + mfcc:.2f}s")


def stage_listen(dataset: str, score: bool):
    """Prepare the blind listening test (writes data/listening/<dataset>/), or score the ratings."""

    index = pd.read_csv(config.INDEX_DIR / "embeddings_index.csv", dtype={"track_id": str})
    index = index[(index["dataset"] == dataset) & (index["status"] == "ok")]

    with np.load(config.INDEX_DIR / "embeddings.npz") as data:
        vectors = {"chroma": data["chroma"], "mfcc": data["mfcc"]}

    test = ListeningTest(index, vectors, StemCache(config.stems_dir(dataset)),
                         config.DATA / "listening" / dataset)

    if score:
        print(test.score().round(2))
    else:
        test.prepare()
        print(f"listen: fill in the rating column of {test.out_dir / 'ratings.csv'}")


def refresh_library_windows() -> None:
    from dp3.search import SimilarityIndex
    from dp3.window_index import WINDOW_STEPS, build_window_index, window_index_path

    index = SimilarityIndex.load(config.DATA)
    for seconds in WINDOW_STEPS:
        if window_index_path(config.DATA, seconds).is_file():
            complete, total = build_window_index(index, seconds=seconds, datasets={"user_added"})
            print(f"{seconds}-second library windows indexed for {complete}/{total} snippets")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["harmonix", "fma", "previews", "user_added"], default="harmonix")
    p.add_argument("--stage",
                   choices=["download", "separate", "extract", "table", "timing", "listen", "all"],
                   default="all",
                   help="'all' = download (harmonix only) + separate + extract + table")
    p.add_argument("--limit", type=int, default=None, help="only first N tracks (for testing)")
    p.add_argument("--threshold", type=float, default=0.95, help="harmonix alignment score cutoff")
    p.add_argument("--sleep", type=float, default=5.0, help="seconds between harmonix downloads")
    p.add_argument("--cookies-browser", default="firefox", help="e.g. chrome, firefox, safari, edge") # required for youtube downloads
    p.add_argument("--cookies-file", default=None, help="Netscape-format cookies.txt")
    args = p.parse_args()
    if args.dataset == "user_added" and args.stage in {"download", "listen"}:
        p.error(f"--stage={args.stage} does not apply to saved uploads")

    stages = ["download", "separate", "extract", "table"] if args.stage == "all" else [args.stage]

    if "download" in stages and args.dataset == "harmonix":
        harmonix_download(args.threshold, args.sleep, args.limit,
                          args.cookies_browser, args.cookies_file)

    failures = 0
    if "separate" in stages or "extract" in stages:
        tracks = get_tracks(args.dataset, args.limit)
        print(f"{len(tracks)} tracks")

        if "separate" in stages:
            failures += stage_separate(tracks, args.dataset)

        if "extract" in stages:
            failures += stage_extract(tracks, args.dataset)

    if "table" in stages:
        stage_table()
        if args.dataset == "user_added":
            refresh_library_windows()

    if "timing" in stages:
        stage_timing(args.dataset)

    if "listen" in stages or "score" in stages:
        stage_listen(args.dataset, score="score" in stages)

    if args.dataset == "user_added" and failures:
        raise SystemExit(f"Library build completed with {failures} failed stage operations.")
    print("Done.")


if __name__ == "__main__":
    main()
