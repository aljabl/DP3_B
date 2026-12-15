"""Persist a selected clip, its stems, and searchable descriptors."""

import json
import shutil
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import soundfile as sf

from . import config
from .facets import FacetPolicy
from .features import FeatureExtractor, to_analysis
from .library import (INVALID_TITLE_CHARS, SnippetAlreadySaved, audio_destination, audio_moves,
                      claim_song, ensure_length_dirs, filename_for_title, find_duplicate_audio,
                      find_song, library_writer,
                      record_snippet)
from .migrate_library import migrate_library
from .stem_service import DATA_ROOT, load_or_separate, stem_cache_key, stem_names
from .upload import (
    CLIP_SECONDS,
    CLIP_TOLERANCE_SECONDS,
    ALAC_SUFFIXES,
    AudioUploadError,
    UploadedAudio,
    crop_audio,
    inspect_audio,
    normalize_title_artist,
    whole_clip_audio,
)


USER_ADDED_DIR = Path(__file__).resolve().parents[1] / config.audio_dir("user_added")


def _saved_audio(
    upload: UploadedAudio,
    title: str,
    directory: Path,
) -> tuple[Path, bytes]:
    """Validate the title and return the exact clip that will be saved."""
    name = title.strip()
    if (
        not name
        or name in {".", ".."}
        or name.endswith(".")
        or any(char in INVALID_TITLE_CHARS or ord(char) < 32 for char in name)
    ):
        raise AudioUploadError("Enter a title without path separators or special filename characters.")

    if upload.clip_bytes is None:
        raise AudioUploadError("Save a 30-second crop before saving this song to disk.")
    if upload.clip_seconds != CLIP_SECONDS:
        raise AudioUploadError("Choose and save a 30-second crop before adding this song to the library.")
    if (
        upload.duration_seconds > CLIP_SECONDS + CLIP_TOLERANCE_SECONDS
        and upload.clip_start_seconds is None
    ):
        raise AudioUploadError("Save a 30-second crop before saving this song to disk.")

    if upload.duration_seconds > CLIP_SECONDS:
        data = (
            upload.clip_bytes
            if upload.duration_seconds > CLIP_SECONDS + CLIP_TOLERANCE_SECONDS
            else crop_audio(upload, upload.clip_start_seconds or 0.0)
        )
        suffix = ".wav"
    elif Path(upload.name).suffix.lower() in ALAC_SUFFIXES:
        data = upload.clip_bytes
        suffix = ".wav"
    else:
        data = upload.source_bytes
        suffix = Path(upload.name).suffix.lower()

    return directory / f"{name}{suffix}", data


def save_uploaded_audio(
    upload: UploadedAudio,
    title: str,
    *,
    directory: Path = USER_ADDED_DIR,
) -> Path:
    """Write the selected clip without overwriting an existing song."""
    title, upload.artist = normalize_title_artist(title, upload.artist)
    upload.title = title
    path, data = _saved_audio(upload, title, directory)
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as destination:
        destination.write(data)
    return path


def _analysis_audio(data: bytes) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    return samples.T, sample_rate


def upload_feature_record(features: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Pack app and offline features into the library's searchable format."""
    policy = FacetPolicy()
    facets = policy.indexed_facets()
    rows = []
    vectors = {facet: [] for facet in facets}
    for name, result in features["stems"].items():
        row = {"stem": name, "status": result["status"],
               "rms_db": float(result["rms_db"]), "row": -1}
        if result["status"] == "ok":
            row["row"] = len(vectors[facets[0]])
            applicable = policy.facets_for(name)
            for facet in facets:
                vector = result.get(facet) if facet in applicable else None
                if vector is None:
                    if facet in applicable and facet != config.MELODY:
                        raise ValueError(f"The {name} stem is missing its {facet} features.")
                    vector = np.zeros(config.FACET_DIMENSIONS[facet], dtype=np.float32)
                vectors[facet].append(np.asarray(vector, dtype=np.float32))
        rows.append(row)
    if not any(row["status"] == "ok" for row in rows):
        raise ValueError("All stems are too quiet to add to the search index.")
    metadata = {"rows": rows, "meter_beats": features.get("meter_beats"),
                "meter_confidence": features.get("meter_confidence", 0.0)}
    return metadata, {facet: np.stack(values) for facet, values in vectors.items()}


def _duplicate(connection, data_root: Path, title: str, artist: str | None, length: int,
               audio: bytes, clip: bytes, move):
    song = find_song(connection, data_root, title, artist)
    if song is not None:
        for snippet in song.snippets:
            if snippet.length == length and snippet.audio_file.is_file():
                updated = claim_song(connection, song, title, artist, data_root=data_root, move=move)
                existing = next(item for item in updated.snippets
                                if item.length == length and item.audio_file.is_file())
                return updated, SnippetAlreadySaved(existing, updated.artist != song.artist)
    exact = find_duplicate_audio(connection, data_root, title, length, audio, clip)
    if exact is not None:
        existing_song, snippet = exact
        correction = (existing_song.artist, artist) if existing_song.artist and artist else None
        return existing_song, SnippetAlreadySaved(snippet, False, correction)
    return song, None


def save_and_index_upload(
    upload: UploadedAudio,
    title: str,
    ram_cache: dict[str, dict[str, bytes]],
    separator_factory,
    *,
    data_root: Path = DATA_ROOT,
    extractor_factory=FeatureExtractor,
    model_name: str = config.SEPARATION_MODEL,
) -> Path:
    """Separate and analyze a clip, then publish its audio and search entry.

    The feature record is committed last. If any step fails, remove the new
    song and stems so the user can retry the save without a partial result.
    """
    title, artist = normalize_title_artist(title, upload.artist)
    title = title or "Uploaded song"
    if upload.clip_bytes is None:
        raise AudioUploadError(f"Save a {upload.clip_seconds}-second crop before saving its stems to disk.")
    filename_title = filename_for_title(title)
    if upload.clip_seconds == 15:
        source_path = Path(f"{filename_title}.wav")
        song_bytes = upload.clip_bytes
    else:
        source_path, song_bytes = _saved_audio(upload, filename_title, Path())

    migrate_library(data_root)
    with audio_moves(data_root) as move, library_writer(data_root) as connection:
        _, duplicate = _duplicate(connection, data_root, title, artist, upload.clip_seconds,
                                  song_bytes, upload.clip_bytes, move)
    if duplicate is not None:
        raise duplicate

    saved_upload = inspect_audio(source_path.name, song_bytes)
    saved_upload.clip_seconds = upload.clip_seconds
    saved_upload.clip_bytes = whole_clip_audio(saved_upload, None)
    saved_upload.clip_start_seconds = 0.0
    names = stem_names(model_name)
    stems, _origin = load_or_separate(
        saved_upload, ram_cache, separator_factory, data_root=data_root,
        model_name=model_name,
    )
    if set(stems) != set(names):
        raise ValueError(f"The song must have all {len(names)} stems before it can be saved.")

    mix, mix_rate = _analysis_audio(song_bytes)
    stem_audio = {}
    for name in names:
        audio, rate = _analysis_audio(stems[name])
        stem_audio[name] = to_analysis(audio, rate)
    features = extractor_factory().analyze(to_analysis(mix, mix_rate), stem_audio)
    feature_metadata, vectors = upload_feature_record(features)

    snippet_id = uuid4().hex
    stem_dir = data_root / "stems" / "user_added" / snippet_id
    features_dir = data_root / "features" / "user_added"
    entry_dir = features_dir / snippet_id
    song_path = None
    created_audio = False
    try:
        with audio_moves(data_root) as move, library_writer(data_root) as connection:
            song, duplicate = _duplicate(connection, data_root, title, artist, upload.clip_seconds,
                                         song_bytes, upload.clip_bytes, move)
            if duplicate is None:
                song = claim_song(connection, song, title, artist, data_root=data_root, move=move)
                song_path = audio_destination(data_root, song, upload.clip_seconds, source_path.suffix)
                ensure_length_dirs(song_path.parent.parent)
                with song_path.open("xb") as destination:
                    created_audio = True
                    destination.write(song_bytes)
                stem_dir.mkdir(parents=True)
                for name in names:
                    audio, rate = _analysis_audio(stems[name])
                    sf.write(stem_dir / f"{name}.flac", audio.T, rate, subtype="PCM_16")
                features_dir.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=f".{snippet_id}-", dir=features_dir) as temp:
                    folder = Path(temp)
                    (folder / "meta.json").write_text(json.dumps({
                        "source_filename": upload.name,
                        "clip_start_seconds": upload.clip_start_seconds,
                        "model_name": model_name,
                        "shared_stems_model": (
                            "htdemucs" if model_name == "htdemucs_6s"
                            and stem_cache_key(saved_upload, "htdemucs") in ram_cache
                            else model_name
                        ),
                        **feature_metadata,
                    }))
                    np.savez_compressed(folder / "vectors.npz", **vectors)
                    folder.rename(entry_dir)
                record_snippet(connection, data_root, song, snippet_id, upload.clip_seconds, song_path)
    except Exception:
        if created_audio:
            song_path.unlink(missing_ok=True)
            shutil.rmtree(stem_dir, ignore_errors=True)
            shutil.rmtree(entry_dir, ignore_errors=True)
        raise
    if duplicate is not None:
        raise duplicate
    ram_cache[stem_cache_key(upload, model_name)] = stems
    return song_path
