"""Search indexed stems with the descriptors from :mod:`dp3.audio.features`."""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata

import librosa
import numpy as np
import pandas as pd
from scipy.signal import correlate
import soundfile as sf

from dp3 import config
from dp3.audio.features import FeatureExtractor, to_analysis
from dp3.audio.melody import melody_scores
from dp3.audio.rhythm import RHYTHM_BLOCKS, RhythmExtractor
from dp3.audio.upload import (
    CLIP_SECONDS,
    CLIP_TOLERANCE_SECONDS,
    UploadedAudio,
    bytes_match_file,
    saved_audio_path,
    song_identity,
    song_tags_from_media,
    source_matches_file,
    wav_bytes,
)
from dp3.library.catalog import catalog_snippets, retired_snippet_ids
from dp3.library.catalog_sources import full_song_paths
from dp3.library.stem_service import DATA_ROOT


ALIGNMENT_SHORTLIST = 12
ALIGNMENT_RADIUS_SECONDS = 5
MIX_ALIGNMENT_MIN_CORRELATION = 0.9
RHYTHM_ALIGNMENT_MIN_CORRELATION = 0.55


class SearchError(ValueError):
    """The query or saved search index cannot produce useful matches."""


@dataclass(frozen=True)
class SearchResult:
    dataset: str
    track_id: str
    stem: str
    similarity: float
    mix_path: Path
    stem_path: Path
    artist: str | None = None
    song_title: str | None = None
    match_start_seconds: float | None = None
    match_duration_seconds: float | None = None
    window_row: int | None = field(default=None, repr=False, compare=False)
    aligned_features: dict[str, np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def title(self) -> str:
        return self.song_title or (self.mix_path.stem if self.dataset != "fma"
                                   else self.track_id.partition("_")[2])

    @property
    def display_artist(self) -> str:
        return self.artist or "Unknown Artist"

    @property
    def excerpt_seconds(self) -> float:
        return catalog_excerpt_seconds(self.dataset, self.track_id, self.mix_path, self.stem_path,
                                       self.match_duration_seconds)


def catalog_excerpt_seconds(dataset: str, track_id: str, mix_path: Path, stem_path: Path,
                            duration: float | None) -> float:
    """Apply the same playback allowance to result cards and catalog excerpts."""
    allowance = config.RESULT_EXCERPT_SECONDS_BY_TRACK.get(
        (dataset, track_id),
        config.RESULT_EXCERPT_SECONDS_BY_DATASET.get(dataset),
    )
    limit = config.RESULT_EXCERPT_MAX_SECONDS
    if duration == config.SEARCH_CLIP_SECONDS:
        return duration if limit >= duration and (allowance is None or allowance >= duration) else 0.0
    if allowance is None:
        # Short stored clips can play by default. Allow encoder padding in
        # the stored files while keeping the returned audio within the cap.
        try:
            short = all(0 < sf.info(path).duration <= limit + CLIP_TOLERANCE_SECONDS
                        for path in (mix_path, stem_path))
        except (OSError, sf.SoundFileError):
            short = False
        allowance = limit if short else 0
    if not allowance > 0:
        return 0.0
    return min(allowance, limit, duration or limit)


def _analysis_audio(data: bytes) -> np.ndarray:
    samples, sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    return to_analysis(samples.T, sample_rate)


@lru_cache(maxsize=32768)
def _audio_duration(path: Path, mtime_ns: int, size: int) -> float:
    return sf.info(path).duration


def catalog_window_start(mix: Path, stem: Path, start: float) -> float | None:
    """Check that a stored 15-second match fits both source files."""
    if not np.isfinite(start) or start < 0:
        return None
    durations = []
    try:
        for path in (mix, stem):
            stat = path.stat()
            durations.append(_audio_duration(path, stat.st_mtime_ns, stat.st_size))
    except (OSError, sf.SoundFileError):
        return None
    last_start = min(durations) - config.SEARCH_CLIP_SECONDS
    if last_start < 0 and start == 0 and 0 < durations[0] < config.SEARCH_CLIP_SECONDS:
        return 0.0 if durations[1] > 0 else None
    # Older indexes rounded the final start to the nearest millisecond.
    if last_start < 0 or start > last_start + .001:
        return None
    return min(start, last_start)


def excerpt_file_bytes(path: Path, start_seconds: float, duration_seconds: float = 15.0) -> bytes:
    """Decode the matching part of a saved mix or stem for result playback."""
    if (not np.isfinite(start_seconds) or start_seconds < 0
            or not np.isfinite(duration_seconds) or duration_seconds <= 0):
        raise SearchError("The result has an invalid audio excerpt.")
    if duration_seconds == config.SEARCH_CLIP_SECONDS:
        with sf.SoundFile(path) as source:
            frames = config.SEARCH_CLIP_SECONDS * source.samplerate
            start = round(start_seconds * source.samplerate)
            short_clip = start == 0 and 0 < len(source) < frames
            if start + frames > len(source) and not short_clip:
                raise SearchError("The audio does not contain a full 15-second window at this start.")
            source.seek(start)
            samples = source.read(frames, dtype="float32", always_2d=True)
            if short_clip and len(samples) == len(source):
                samples = np.pad(samples, ((0, frames - len(samples)), (0, 0)))
            if len(samples) != frames:
                raise SearchError("The full 15-second window could not be decoded.")
            return wav_bytes(samples, source.samplerate)
    samples, sample_rate = librosa.load(str(path), sr=None, mono=False, offset=start_seconds,
                                        duration=duration_seconds)
    samples = samples[..., :int(duration_seconds * sample_rate)]
    if samples.size == 0:
        raise SearchError("The matching audio window could not be played.")
    return wav_bytes(samples.T, sample_rate)


def query_descriptors(mix_bytes: bytes, stem_bytes: bytes, stem: str) -> dict[str, np.ndarray]:
    """Use the same facet extractors as the offline index build."""
    analysis = FeatureExtractor().analyze(
        _analysis_audio(mix_bytes),
        {stem: _analysis_audio(stem_bytes)},
    )

    result = analysis["stems"][stem]
    if result["status"] != "ok":
        raise SearchError(f"The {stem} stem is too quiet to search. Choose another stem.")

    facets = config.facets_for(stem)
    return {facet: result[facet] for facet in facets}


def query_window_descriptors(mix_bytes: bytes, stem_bytes: bytes, stem: str,
                             start_seconds: float, duration_seconds: float = 15.0
                             ) -> dict[str, np.ndarray]:
    """Extract comparable descriptors for a query window and its selected stem."""
    # Resample before slicing so both signals use the index's sample boundaries.
    mix_analysis = _analysis_audio(mix_bytes)
    stem_analysis = _analysis_audio(stem_bytes)
    first = round(start_seconds * config.ANALYSIS_SR)
    last = first + round(duration_seconds * config.ANALYSIS_SR)
    if first < 0 or last > min(len(mix_analysis), len(stem_analysis)) + round(0.1 * config.ANALYSIS_SR):
        raise SearchError("The selected window must fit inside the saved clip.")
    try:
        vectors = FeatureExtractor().analyze_search_window(
            mix_analysis[first:last], {stem: stem_analysis[first:last]},
        )
    except ValueError as exc:
        raise SearchError(f"This selection could not be analyzed: {exc}") from exc

    # The shared extractor represents quiet stems with zero vectors.
    if stem not in vectors or not np.any(vectors[stem][config.TIMBRE]):
        raise SearchError(f"The {stem} stem is too quiet in this selection. Choose another window.")
    return vectors[stem]


def _best_slide(query: np.ndarray, candidate: np.ndarray, minimum: int,
                min_correlation: float) -> tuple[int, int, int] | None:
    """Return query start, candidate start and length at the best normalized correlation."""
    if minimum == 0 or len(candidate) < minimum:
        return None

    query = query.astype(np.float64)
    candidate = candidate.astype(np.float64)
    offsets = np.arange(minimum - len(query), len(candidate) - minimum + 1)
    q_start = np.maximum(-offsets, 0)
    c_start = np.maximum(offsets, 0)
    sizes = np.minimum(len(query) - q_start, len(candidate) - c_start)

    def moments(samples: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = np.r_[0, np.cumsum(samples)]
        squares = np.r_[0, np.cumsum(samples ** 2)]
        total = sums[starts + sizes] - sums[starts]
        return total, squares[starts + sizes] - squares[starts] - total ** 2 / sizes

    q_sum, q_energy = moments(query, q_start)
    c_sum, c_energy = moments(candidate, c_start)
    dots = correlate(candidate, query, method="fft")[offsets + len(query) - 1]
    valid = (q_energy > 1e-10 * sizes) & (c_energy > 1e-10 * sizes)
    correlations = np.zeros(len(offsets))
    correlations[valid] = ((dots[valid] - q_sum[valid] * c_sum[valid] / sizes[valid])
                           / np.sqrt(q_energy[valid] * c_energy[valid]))
    best = np.argmax(correlations)
    if correlations[best] < min_correlation:
        return None
    return int(q_start[best]), int(c_start[best]), int(sizes[best])


def _read_analysis_region(path: Path, start: float, duration: float) -> np.ndarray:
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        source.seek(min(round(start * rate), len(source)))
        samples = source.read(round(duration * rate), dtype="float32", always_2d=True)
    return to_analysis(samples.T, rate) if len(samples) else np.empty(0, dtype=np.float32)


def _facet_scaling(values: np.ndarray, facet: str) -> tuple[np.ndarray, np.ndarray]:
    blocks = (RHYTHM_BLOCKS if facet == config.RHYTHM and
              values.shape[1] == config.RHYTHM_DIM else ((slice(None), 1.0),))
    center = np.empty(values.shape[1], dtype=np.float32)
    weight = np.empty_like(center)
    for region, contribution in blocks:
        block = values[:, region]
        center[region] = block.mean(axis=0)
        weight[region] = np.sqrt(contribution / block.shape[1]) / (block.std(axis=0) + 1e-8)
    return center, weight


def _facet_cosines(values: np.ndarray, requested: np.ndarray,
                   scaling: tuple[np.ndarray, np.ndarray], facet: str) -> np.ndarray:
    if not np.isfinite(requested).all() or not np.any(requested):
        raise SearchError(f"The {facet} query has no usable search features.")
    center, weight = scaling
    matrix = (values - center) * weight
    query_vector = (requested - center) * weight
    query_norm = np.linalg.norm(query_vector)
    if not np.isfinite(query_norm) or query_norm < 1e-12:
        raise SearchError(f"The {facet} query has no usable search features.")
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (matrix @ query_vector) / (np.linalg.norm(matrix, axis=1) * query_norm)
    scores = np.where(np.any(values, axis=1), scores, -np.inf)
    return scores


def _refine_window_results(results: list[SearchResult], mix_bytes: bytes, stem_bytes: bytes,
                           query: dict[str, np.ndarray],
                           scaling: dict[str, tuple[np.ndarray, np.ndarray]],
                           compare_melody: bool) -> None:
    """Try exact audio alignment, then slide the rhythm across nearby windows."""
    query_stem = _analysis_audio(stem_bytes)
    query_mix = _analysis_audio(mix_bytes)[:len(query_stem)]
    query_size = len(query_mix)
    query_onsets = None
    extractor = FeatureExtractor()
    rate = config.ANALYSIS_SR
    seconds = config.SEARCH_CLIP_SECONDS
    if query_size != seconds * rate:
        return
    for i, result in enumerate(results[:ALIGNMENT_SHORTLIST]):
        if result.match_duration_seconds != seconds or result.match_start_seconds is None:
            continue
        origin = max(0.0, result.match_start_seconds - ALIGNMENT_RADIUS_SECONDS)
        duration = result.match_start_seconds + seconds + ALIGNMENT_RADIUS_SECONDS - origin
        try:
            mix = _read_analysis_region(result.mix_path, origin, duration)
            stem = _read_analysis_region(result.stem_path, origin, duration)
            available = min(len(mix), len(stem))
            name = result.stem
            overlap = _best_slide(query_mix, mix[:available], query_size,
                                  MIX_ALIGNMENT_MIN_CORRELATION)
            if overlap is not None:
                start = overlap[1]
            else:
                # Use a full query-length window for a rhythm-only match. The
                # first pass already scored the indexed start.
                if available - query_size < config.HOP:
                    continue
                if query_onsets is None:
                    query_onsets = RhythmExtractor.band_onsets(query_stem[:query_size]).mean(axis=0)
                    query_onsets = query_onsets[:query_size // config.HOP]
                frames = len(query_onsets) + (available - query_size) // config.HOP
                onsets = RhythmExtractor.band_onsets(stem[:available]).mean(axis=0)[:frames]
                slide = _best_slide(query_onsets, onsets, len(query_onsets),
                                    RHYTHM_ALIGNMENT_MIN_CORRELATION)
                if slide is None:
                    continue
                start = slide[1] * config.HOP
                if abs(origin + start / rate - result.match_start_seconds) <= config.HOP / rate:
                    continue
            candidate = extractor.analyze_search_window(
                mix[start:start + query_size], {name: stem[start:start + query_size]},
            )[name]
            scores = np.array([
                _facet_cosines(candidate[facet][None, :], query[facet], weights, facet)[0]
                for facet, weights in scaling.items()
            ])
            scores = scores[np.isfinite(scores)]
            if not len(scores):
                continue
            score = float(scores.mean())
            if compare_melody:
                pitch = melody_scores(query[config.MELODY],
                                      candidate[config.MELODY][None, :])[0]
                if np.isfinite(pitch):
                    score += (1 - score) * float(pitch) / 3
        except (OSError, sf.SoundFileError, ValueError, KeyError):
            continue
        if np.isfinite(score) and score > result.similarity:
            aligned_start = catalog_window_start(result.mix_path, result.stem_path,
                                                 origin + start / rate)
            if aligned_start is not None:
                results[i] = replace(result, similarity=min(1.0, score),
                                     match_start_seconds=aligned_start,
                                     aligned_features={facet: candidate[facet] for facet in scaling})
    results.sort(key=lambda result: result.similarity, reverse=True)


def _saved_vectors(saved) -> dict[str, np.ndarray]:
    """Supply an empty melody block for indexes written before pitch extraction."""
    vectors = {
        facet: saved[facet] for facet in config.IMPLEMENTED_FACETS
        if facet != config.MELODY or facet in saved.files
    }
    if config.MELODY not in vectors:
        count = len(vectors[config.TIMBRE])
        vectors[config.MELODY] = np.broadcast_to(np.float32(0), (count, config.MELODY_DIM))
    return vectors


_VIDEO_SUFFIX = re.compile(
    r"\s*[\[(](?:official(?: music)? (?:video|audio)|lyrics?|lyric video|visualizer)[\])]\s*$",
    re.IGNORECASE,
)


def _song_key_text(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


class SimilarityIndex:
    """Rank indexed stems and resolve their matches to playable audio."""

    def __init__(self, rows: pd.DataFrame, vectors: dict[str, np.ndarray], data_root: Path,
                 *,
                 user_source_paths: dict[str, Path] | None = None,
                 user_artists: dict[str, str | None] | None = None,
                 user_titles: dict[str, str] | None = None,
                 user_song_ids: dict[str, str] | None = None):
        self.rows = rows
        self.vectors = vectors
        self.data_root = data_root
        self.user_artists = user_artists or {}
        self.user_titles = user_titles or {}
        self.user_song_ids = user_song_ids or {}
        self.source_paths = {}
        for dataset in ("previews", "harmonix"):
            for path in (data_root / "audio" / dataset).glob("*.wav"):
                self.source_paths[(dataset, path.stem.replace(" ", ""))] = path
        self.source_paths.update({("other", key): path for key, path in full_song_paths(data_root).items()})
        for track_id, path in (user_source_paths or {}).items():
            self.source_paths[("user_added", track_id)] = path

    @classmethod
    def load(cls, data_root: Path = DATA_ROOT) -> "SimilarityIndex":
        index_dir = data_root / "index"

        try:
            rows = pd.read_csv(index_dir / "embeddings_index.csv", dtype={"track_id": str})
            rows = rows[rows["stem"].isin(config.STEM_NAMES)]
            with np.load(index_dir / "embeddings.npz", allow_pickle=False) as saved:
                vectors = _saved_vectors(saved)

        except (FileNotFoundError, KeyError) as exc:
            raise SearchError("The stem search index is missing. Run the table build stage first.") from exc

        user_paths = {}
        user_artists = {}
        user_titles = {}
        user_song_ids = {}
        catalog = catalog_snippets(data_root)
        retired = retired_snippet_ids(data_root)
        additions = []
        extra_vectors = {facet: [] for facet in vectors}
        offset = len(vectors[config.TIMBRE])
        user_features_dir = data_root / "features" / "user_added"
        indexed_ids = set(rows.loc[rows["dataset"] == "user_added", "track_id"].astype(str))
        for folder in sorted(user_features_dir.iterdir()) if user_features_dir.is_dir() else ():
            if (not folder.is_dir() or folder.name.startswith(".")
                    or folder.name in indexed_ids or folder.name in retired):
                continue
            try:
                meta = json.loads((folder / "meta.json").read_text())
                song, snippet = catalog.get(folder.name, (None, None))
                if snippet is None:
                    song_path = saved_audio_path(data_root, folder.name, meta["song_filename"])
                    clip_seconds = meta.get("clip_seconds", CLIP_SECONDS)
                    feature_path = folder / "vectors.npz"
                else:
                    song_path = snippet.audio_file
                    clip_seconds = snippet.length
                    feature_path = snippet.features
                if not song_path.is_file():
                    continue
                with np.load(feature_path, allow_pickle=False) as saved:
                    extra = _saved_vectors(saved)
                count = len(next(iter(extra.values())))
                if any(array.ndim != 2 or len(array) != count or
                       array.shape[1] != vectors[facet].shape[1]
                       for facet, array in extra.items()):
                    continue
                supported = [item for item in meta["rows"] if item["stem"] in config.STEM_NAMES]
                if not supported:
                    continue
                entry_rows = []
                for item in supported:
                    local_row = int(item["row"])
                    if local_row < -1 or local_row >= count:
                        raise ValueError("Invalid row in saved upload features")
                    entry_rows.append({
                        "dataset": "user_added", "track_id": folder.name,
                        "stem": item["stem"], "status": item["status"],
                        "rms_db": item["rms_db"],
                        "row": offset + local_row if local_row >= 0 else -1,
                        "clip_seconds": clip_seconds,
                        "meter_beats": meta.get("meter_beats"),
                        "meter_confidence": meta.get("meter_confidence", 0.0),
                    })
                if not all((data_root / "stems" / "user_added" / folder.name /
                            f"{item['stem']}.flac").is_file() for item in supported):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            additions.extend(entry_rows)
            for facet in config.IMPLEMENTED_FACETS:
                extra_vectors[facet].append(extra[facet])
            offset += count
            user_paths[folder.name] = song_path
            if song is not None:
                user_titles[folder.name] = song.title
                user_artists[folder.name] = song.artist
                user_song_ids[folder.name] = song.id
            else:
                tagged_title, tagged_artist = ((None, None) if "title" in meta and "artist" in meta
                                               else song_tags_from_media(song_path))
                user_titles[folder.name], user_artists[folder.name] = song_identity(
                    song_path.name, meta.get("title") or tagged_title,
                    meta.get("artist", tagged_artist),
                )
        if additions:
            rows = pd.concat((rows, pd.DataFrame(additions)), ignore_index=True)
        for facet, arrays in extra_vectors.items():
            if arrays:
                vectors[facet] = np.concatenate((vectors[facet], *arrays))
        return cls(rows, vectors, data_root, user_source_paths=user_paths, user_artists=user_artists,
                   user_titles=user_titles, user_song_ids=user_song_ids)

    def _mix_path(self, dataset: str, track_id: str) -> Path | None:
        if dataset == "fma":
            number = track_id.partition("_")[0]
            if len(number) != 6 or not number.isdigit():
                return None
            return self.data_root / "audio" / "fma" / "fma_small" / number[:3] / f"{number}.mp3"
        return self.source_paths.get((dataset, track_id))

    def song_metadata(self, dataset: str, track_id: str) -> tuple[str, str | None]:
        """Resolve a catalog title and artist the same way result cards do."""
        mix_path = self._mix_path(dataset, track_id)
        if dataset == "user_added":
            return (self.user_titles.get(track_id) or (mix_path.stem if mix_path else track_id),
                    self.user_artists.get(track_id))
        tagged_title, tagged_artist = song_tags_from_media(mix_path) if mix_path else (None, None)
        if dataset == "fma":
            source_name = f"{track_id.partition('_')[2] or track_id}.mp3"
        elif dataset == "other" and mix_path:
            name = re.sub(r"\s*\[[\w-]{11}\]$", "", mix_path.stem)
            name = _VIDEO_SUFFIX.sub("", re.sub(r"^\d{1,3}\s+", "", name))
            source_name = f"{name}{mix_path.suffix}"
        else:
            source_name = mix_path.name if mix_path else track_id
        return song_identity(source_name, tagged_title, tagged_artist)

    def _song_group(self, dataset: str, track_id: str, title: str, artist: str | None) -> tuple:
        """Combine a preview and a full recording when their song credits agree."""
        if dataset in {"other", "previews"} and artist:
            title_key = _song_key_text(_VIDEO_SUFFIX.sub("", title))
            artist_key = _song_key_text(artist)
            if title_key and artist_key:
                return "recording", title_key, artist_key
        return dataset, self.user_song_ids.get(track_id, track_id) if dataset == "user_added" else track_id

    def search(
        self,
        stem: str,
        query: dict[str, np.ndarray],
        *,
        upload: UploadedAudio | None = None,
        limit: int = 3,
        distinct_songs: bool = False,
        query_stem_bytes: bytes | None = None,
    ) -> list[SearchResult]:
        """Score candidate descriptors and return playable matches for the selected stem."""

        # Use only the descriptor types configured for this stem.
        try:
            facets = config.facets_for(stem)
        except ValueError as exc:
            raise SearchError(str(exc)) from exc

        compare_melody = (config.MELODY in facets and config.MELODY in self.vectors
                          and config.MELODY in query)
        facets = tuple(facet for facet in facets if facet != config.MELODY)

        candidates = self.rows[(self.rows["status"] == "ok") & (self.rows["stem"] == stem)]
        # Short uploads contribute through the separate window index.
        if "clip_seconds" in candidates:
            candidates = candidates[candidates["clip_seconds"] != 15]
        if candidates.empty:
            raise SearchError(f"No indexed {stem} stems are available.")

        indexed_facets = (*facets, config.MELODY) if compare_melody else facets
        missing = [facet for facet in facets if facet not in query]
        if missing:
            raise SearchError(f"The query is missing: {', '.join(missing)}.")

        positions = candidates["row"].to_numpy(dtype=int)
        if (positions < 0).any() or any(
            (positions >= len(self.vectors[facet])).any() for facet in indexed_facets
        ):
            raise SearchError("The saved search index has invalid row numbers.")

        # Scale each descriptor type using the candidate library, then score by cosine similarity.
        facet_scores = []
        scaling = {}
        for facet in facets:
            values = self.vectors[facet][positions]
            requested = np.asarray(query[facet], dtype=np.float32)
            if requested.shape != (values.shape[1],):
                raise SearchError(f"The {facet} query does not match the saved index.")
            if facet == config.RHYTHM and not np.any(requested):
                continue
            active = np.any(values, axis=1)
            if not active.any():
                continue
            scaling[facet] = _facet_scaling(values[active], facet)
            score = _facet_cosines(values, requested, scaling[facet], facet)
            facet_scores.append(np.where(np.isfinite(score), score, -np.inf))

        # Average available scores and boost shared pitch patterns when present.
        scores = np.full(len(candidates), -1.0)
        if facet_scores:
            valid_facets = np.isfinite(facet_scores)
            counts = valid_facets.sum(axis=0)
            np.divide(np.where(valid_facets, facet_scores, 0).sum(axis=0),
                      counts, out=scores, where=counts > 0)
        if compare_melody:
            melody = np.asarray(query[config.MELODY], dtype=np.float32)
            values = self.vectors[config.MELODY]
            if melody.shape != (config.MELODY_DIM,) or values.shape[1:] != (config.MELODY_DIM,):
                raise SearchError("The melody query does not match the saved index.")
            if np.any(melody > 0):
                pitch_scores = melody_scores(melody, values[positions])
                voiced = np.isfinite(pitch_scores) & np.isfinite(scores)
                scores[voiced] += (1 - scores[voiced]) * pitch_scores[voiced] / 3

        # Shortlist matches for alignment refinement when query audio is available.
        refine = (query_stem_bytes is not None and upload is not None
                  and upload.clip_bytes is not None and upload.clip_seconds == 15
                  and "window_duration_seconds" in candidates)
        initial_limit = max(limit, ALIGNMENT_SHORTLIST) if refine and limit > 0 else limit
        results = self.ranked_results(candidates, scores, upload, initial_limit, distinct_songs)
        if refine and results:
            if distinct_songs:
                # Refine alternate recordings before selecting the winning version of each song.
                contenders = self.ranked_results(candidates, scores, upload, ALIGNMENT_SHORTLIST,
                                                 False, distinct_sources=True)
                _refine_window_results(contenders, upload.clip_bytes, query_stem_bytes, query,
                                       scaling, compare_melody)
                grouped = {}
                for result in sorted(results + contenders, key=lambda result: result.similarity, reverse=True):
                    key = self._song_group(result.dataset, result.track_id, result.title, result.artist)
                    grouped.setdefault(key, result)
                results = list(grouped.values())
            else:
                _refine_window_results(results, upload.clip_bytes, query_stem_bytes, query,
                                       scaling, compare_melody)
        return results[:limit] if limit >= 0 else results

    def ranked_results(self, candidates: pd.DataFrame, scores: np.ndarray,
                       upload: UploadedAudio | None, limit: int, distinct_songs: bool,
                       *, distinct_sources: bool = False) -> list[SearchResult]:
        """Resolve scored rows to playable matches, excluding the query."""
        results = []
        seen_songs = set()
        identities = {}
        for position in np.argsort(-scores, kind="stable"):
            if len(results) == limit or not np.isfinite(scores[position]):
                break
            row = candidates.iloc[int(position)]
            dataset, track_id = str(row["dataset"]), str(row["track_id"])
            source_key = (dataset, track_id)
            if source_key not in identities:
                title, artist = self.song_metadata(dataset, track_id)
                key = self._song_group(dataset, track_id, title, artist) if distinct_songs else source_key
                identities[source_key] = key, title, artist
            song_key, title, artist = identities[source_key]
            if (distinct_songs or distinct_sources) and song_key in seen_songs:
                continue
            matched_stem = str(row["stem"])
            mix_path = self._mix_path(dataset, track_id)
            stem_path = self.data_root / "stems" / dataset / track_id / f"{matched_stem}.flac"
            if mix_path is None or not mix_path.is_file() or not stem_path.is_file():
                continue
            if (
                upload is not None
                and ((
                    dataset == "user_added" and track_id == upload.saved_snippet_id
                ) or (
                    upload.clip_start_seconds == 0 and source_matches_file(mix_path, upload)
                ) or (
                    dataset == "user_added"
                    and upload.clip_bytes is not None
                    and bytes_match_file(mix_path, upload.clip_bytes)
                ))
            ):
                continue
            window_start = (float(row["window_start_seconds"])
                            if "window_start_seconds" in row and
                            pd.notna(row["window_start_seconds"]) else None)
            window_duration = (float(row.get("window_duration_seconds", 15))
                               if window_start is not None else None)
            if window_duration == config.SEARCH_CLIP_SECONDS:
                window_start = catalog_window_start(mix_path, stem_path, window_start)
                if window_start is None:
                    continue
            window_row = row.get("row") if window_start is not None else None
            results.append(SearchResult(dataset, track_id, matched_stem,
                                        float(scores[position]), mix_path, stem_path,
                                        artist, title, window_start,
                                        window_duration,
                                        window_row=int(window_row) if pd.notna(window_row) else None))
            seen_songs.add(song_key)
        return results
