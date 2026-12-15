"""Search indexed stems with the descriptors from :mod:`dp3.features`."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from .features import FeatureExtractor, to_analysis
from .library import catalog_snippets, retired_snippet_ids
from .stem_service import DATA_ROOT
from .upload import (CLIP_SECONDS, CLIP_TOLERANCE_SECONDS, UploadedAudio,
                     bytes_match_file, saved_audio_path, song_identity, song_tags_from_media,
                     source_matches_file)
from .facets import FacetPolicy
from . import config
from .melody import melody_scores
from .rhythm import RHYTHM_BLOCKS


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

    @property
    def title(self) -> str:
        return self.song_title or (self.mix_path.stem if self.dataset != "fma"
                                   else self.track_id.partition("_")[2])

    @property
    def display_artist(self) -> str:
        return self.artist or "Unknown Artist"

    @property
    def excerpt_seconds(self) -> float:
        allowance = config.RESULT_EXCERPT_SECONDS_BY_TRACK.get(
            (self.dataset, self.track_id),
            config.RESULT_EXCERPT_SECONDS_BY_DATASET.get(self.dataset),
        )
        limit = config.RESULT_EXCERPT_MAX_SECONDS
        if allowance is None:
            # Short stored clips can play by default. Allow encoder padding in
            # the stored files while keeping the returned audio within the cap.
            try:
                short = all(0 < sf.info(path).duration <= limit + CLIP_TOLERANCE_SECONDS
                            for path in (self.mix_path, self.stem_path))
            except (OSError, sf.SoundFileError):
                short = False
            allowance = limit if short else 0
        if not allowance > 0:
            return 0.0
        return min(allowance, limit, self.match_duration_seconds or limit)


def _read_audio(data: bytes) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    return samples.T, sample_rate


def crop_audio_bytes(data: bytes, start_seconds: float, duration_seconds: float = 15.0) -> bytes:
    """Crop a saved WAV stem or mix to a synchronized query excerpt."""
    samples, sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    first = round(start_seconds * sample_rate)
    last = first + round(duration_seconds * sample_rate)
    if first < 0 or last > len(samples) + round(0.1 * sample_rate):
        raise SearchError("The 15-second selection must fit inside the saved clip.")
    output = BytesIO()
    sf.write(output, samples[first:last], sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()


def excerpt_file_bytes(path: Path, start_seconds: float, duration_seconds: float = 15.0) -> bytes:
    """Decode the matching part of a saved mix or stem for result playback."""
    if (not np.isfinite(start_seconds) or start_seconds < 0
            or not np.isfinite(duration_seconds) or duration_seconds <= 0):
        raise SearchError("The result has an invalid audio excerpt.")
    samples, sample_rate = librosa.load(
        str(path), sr=None, mono=False, offset=start_seconds, duration=duration_seconds,
    )
    samples = samples[..., :int(duration_seconds * sample_rate)]
    if samples.size == 0:
        raise SearchError("The matching audio window could not be played.")
    output = BytesIO()
    sf.write(output, samples.T, sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()


def query_descriptors(mix_bytes: bytes, stem_bytes: bytes, stem: str) -> dict[str, np.ndarray]:
    """Use the same facet extractors as the offline index build."""
    mix, mix_rate = _read_audio(mix_bytes)
    isolated, stem_rate = _read_audio(stem_bytes)
    analysis = FeatureExtractor().analyze(
        to_analysis(mix, mix_rate),
        {stem: to_analysis(isolated, stem_rate)},
    )

    result = analysis["stems"][stem]
    if result["status"] != "ok":
        raise SearchError(f"The {stem} stem is too quiet to search. Choose another stem.")

    facets = FacetPolicy().facets_for(stem)
    return {facet: result[facet] for facet in facets}


def query_window_descriptors(mix_bytes: bytes, stem_bytes: bytes, stem: str,
                             start_seconds: float, duration_seconds: float = 15.0
                             ) -> dict[str, np.ndarray]:
    """Use the same resample-then-window procedure as the saved window index."""
    mix, mix_rate = _read_audio(mix_bytes)
    isolated, stem_rate = _read_audio(stem_bytes)
    mix_analysis = to_analysis(mix, mix_rate)
    stem_analysis = to_analysis(isolated, stem_rate)
    first = round(start_seconds * config.ANALYSIS_SR)
    last = first + round(duration_seconds * config.ANALYSIS_SR)
    if first < 0 or last > min(len(mix_analysis), len(stem_analysis)) + round(0.1 * config.ANALYSIS_SR):
        raise SearchError("The selected window must fit inside the saved clip.")
    try:
        vectors = FeatureExtractor().analyze_search_window(
            mix_analysis[first:last], {stem: stem_analysis[first:last]},
        )
    except ValueError as exc:
        raise SearchError(f"This selection has too few detectable beats: {exc}") from exc
    if stem not in vectors:
        raise SearchError(f"The {stem} stem is too quiet in this selection. Choose another window.")
    return vectors[stem]


def _saved_vectors(saved, policy: FacetPolicy) -> dict[str, np.ndarray]:
    """Supply an empty melody block for indexes written before pitch extraction."""
    vectors = {
        facet: saved[facet] for facet in policy.indexed_facets()
        if facet != config.MELODY or facet in saved.files
    }
    if config.MELODY in policy.indexed_facets() and config.MELODY not in vectors:
        count = len(vectors[config.TIMBRE])
        vectors[config.MELODY] = np.broadcast_to(np.float32(0), (count, config.MELODY_DIM))
    return vectors


class SimilarityIndex:
    """The saved raw embeddings and their playable audio files."""

    def __init__(self, rows: pd.DataFrame, vectors: dict[str, np.ndarray], data_root: Path,
                 policy: FacetPolicy | None = None,
                 user_source_paths: dict[str, Path] | None = None,
                 user_artists: dict[str, str | None] | None = None,
                 user_titles: dict[str, str] | None = None,
                 user_song_ids: dict[str, str] | None = None):
        self.rows = rows
        self.vectors = vectors
        self.data_root = data_root
        self.policy = policy or FacetPolicy()
        self.user_artists = user_artists or {}
        self.user_titles = user_titles or {}
        self.user_song_ids = user_song_ids or {}
        self.source_paths = {}
        for dataset in ("previews", "harmonix"):
            for path in (data_root / "audio" / dataset).glob("*.wav"):
                self.source_paths[(dataset, path.stem.replace(" ", ""))] = path
        for track_id, path in (user_source_paths or {}).items():
            self.source_paths[("user_added", track_id)] = path

    @classmethod
    def load(cls, data_root: Path = DATA_ROOT) -> "SimilarityIndex":
        policy = FacetPolicy()
        index_dir = data_root / "index"

        try:
            rows = pd.read_csv(index_dir / "embeddings_index.csv", dtype={"track_id": str})
            rows = rows[rows["stem"].isin(config.STEM_NAMES)]
            with np.load(index_dir / "embeddings.npz", allow_pickle=False) as saved:
                vectors = _saved_vectors(saved, policy)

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
                    extra = _saved_vectors(saved, policy)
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
            for facet in policy.indexed_facets():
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
        return cls(rows, vectors, data_root, policy, user_paths, user_artists, user_titles, user_song_ids)

    def _mix_path(self, dataset: str, track_id: str) -> Path | None:
        if dataset == "fma":
            number = track_id.partition("_")[0]
            if len(number) != 6 or not number.isdigit():
                return None
            return self.data_root / "audio" / "fma" / "fma_small" / number[:3] / f"{number}.mp3"
        return self.source_paths.get((dataset, track_id))

    def search(
        self,
        stem: str,
        query: dict[str, np.ndarray],
        *,
        upload: UploadedAudio | None = None,
        limit: int = 3,
        all_stems: bool = False,
        distinct_songs: bool = False,
    ) -> list[SearchResult]:
        """Return playable matches from the selected stem type or every type."""

        try:
            facets = self.policy.facets_for(stem)

        except ValueError as exc:
            raise SearchError(str(exc)) from exc

        compare_melody = (config.MELODY in facets and config.MELODY in self.vectors
                          and config.MELODY in query)
        facets = tuple(facet for facet in facets if facet != config.MELODY)
        if not facets:
            raise SearchError(f"No search facets are available for {stem} yet.")

        candidates = self.rows[self.rows["status"] == "ok"]
        # Short uploads contribute through the separate window index.
        if "clip_seconds" in candidates:
            candidates = candidates[candidates["clip_seconds"] != 15]
        if not all_stems:
            candidates = candidates[candidates["stem"] == stem]
        if candidates.empty:
            scope = "stems" if all_stems else f"{stem} stems"
            raise SearchError(f"No indexed {scope} are available.")
        if all_stems:
            # Standardize the baseline on shared facets. Melody is evaluated
            # separately for each pair that has detectable pitch patterns.
            facets = tuple(facet for facet in facets if all(
                facet in self.policy.facets_for(candidate_stem)
                for candidate_stem in candidates["stem"].unique()
            ))
            if not facets:
                raise SearchError("No search facets are shared by the indexed stem types.")

        indexed_facets = (*facets, config.MELODY) if compare_melody else facets
        missing = [facet for facet in facets if facet not in query]
        if missing:
            raise SearchError(f"The query is missing: {', '.join(missing)}.")

        positions = candidates["row"].to_numpy(dtype=int)
        if (positions < 0).any() or any(
            (positions >= len(self.vectors[facet])).any() for facet in indexed_facets
        ):
            raise SearchError("The saved search index has invalid row numbers.")

        facet_scores = []
        for facet in facets:
            values = self.vectors[facet][positions]
            requested = np.asarray(query[facet], dtype=np.float32)
            if requested.shape != (values.shape[1],):
                raise SearchError(f"The {facet} query does not match the saved index.")
            if not np.isfinite(requested).all() or not np.any(requested):
                raise SearchError(f"The {facet} query has no usable search features.")
            blocks = (RHYTHM_BLOCKS if facet == config.RHYTHM and
                      values.shape[1] == config.RHYTHM_DIM else ((slice(None), 1.0),))
            candidate_parts, query_parts = [], []
            for region, contribution in blocks:
                block = values[:, region]
                mean = block.mean(axis=0)
                scale = block.std(axis=0) + 1e-8
                weight = np.sqrt(contribution / block.shape[1])
                candidate_parts.append((block - mean) / scale * weight)
                query_parts.append((requested[region] - mean) / scale * weight)
            matrix = np.hstack(candidate_parts)
            query_vector = np.concatenate(query_parts)
            query_norm = np.linalg.norm(query_vector)
            if not np.isfinite(query_norm) or query_norm < 1e-12:
                raise SearchError(f"The {facet} query has no usable search features.")
            norms = np.linalg.norm(matrix, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                score = (matrix @ query_vector) / (norms * query_norm)
            if facet == config.RHYTHM:
                score = np.where(np.any(values, axis=1), score, -np.inf)
            facet_scores.append(np.where(np.isfinite(score), score, -np.inf))

        # Promote shared pitch patterns without penalizing missing or unstable
        # estimates. A perfect pattern match closes one third of the gap to 1.
        scores = np.mean(facet_scores, axis=0)
        if compare_melody:
            melody = np.asarray(query[config.MELODY], dtype=np.float32)
            values = self.vectors[config.MELODY]
            if melody.shape != (config.MELODY_DIM,) or values.shape[1:] != (config.MELODY_DIM,):
                raise SearchError("The melody query does not match the saved index.")
            if np.any(melody > 0):
                pitch_scores = melody_scores(melody, values[positions])
                voiced = np.isfinite(pitch_scores) & np.isfinite(scores)
                if all_stems:
                    eligible = {name for name in candidates["stem"].unique()
                                if config.MELODY in self.policy.facets_for(name)}
                    voiced &= candidates["stem"].isin(eligible).to_numpy()
                scores[voiced] += (1 - scores[voiced]) * pitch_scores[voiced] / 3

        results = []
        seen_songs = set()
        for position in np.argsort(-scores, kind="stable"):
            if len(results) == limit or not np.isfinite(scores[position]):
                break
            row = candidates.iloc[int(position)]
            dataset, track_id = str(row["dataset"]), str(row["track_id"])
            song_key = (dataset, self.user_song_ids.get(track_id, track_id)
                        if dataset == "user_added" else track_id)
            if distinct_songs and song_key in seen_songs:
                continue
            matched_stem = str(row["stem"])
            mix_path = self._mix_path(dataset, track_id)
            stem_path = self.data_root / "stems" / dataset / track_id / f"{matched_stem}.flac"
            if mix_path is None or not mix_path.is_file() or not stem_path.is_file():
                continue
            if (
                upload is not None
                and ((
                    upload.clip_start_seconds == 0
                    and upload.duration_seconds <= upload.clip_seconds + CLIP_TOLERANCE_SECONDS
                    and source_matches_file(mix_path, upload)
                ) or (
                    dataset == "user_added"
                    and upload.clip_bytes is not None
                    and bytes_match_file(mix_path, upload.clip_bytes)
                ))
            ):
                continue
            if dataset == "user_added":
                title = self.user_titles.get(track_id)
                artist = self.user_artists.get(track_id)
            else:
                tagged_title, tagged_artist = song_tags_from_media(mix_path)
                source_name = (f"{track_id.partition('_')[2]}{mix_path.suffix}"
                               if dataset == "fma" else mix_path.name)
                title, artist = song_identity(source_name, tagged_title, tagged_artist)
            window_start = (float(row["window_start_seconds"])
                            if "window_start_seconds" in row and
                            pd.notna(row["window_start_seconds"]) else None)
            window_duration = (float(row.get("window_duration_seconds", 15))
                               if window_start is not None else None)
            results.append(SearchResult(dataset, track_id, matched_stem,
                                        float(scores[position]), mix_path, stem_path,
                                        artist, title, window_start,
                                        window_duration))
            seen_songs.add(song_key)
        return results
