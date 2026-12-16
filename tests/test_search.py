"""Checks for same-stem ranking and playable search results."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from dp3 import config
from dp3.query.search import SearchError, SearchResult, SimilarityIndex, _refine_window_results
from dp3.audio.upload import inspect_audio, whole_clip_audio


SAMPLE_RATE = 8000


def wav_bytes(amplitude: float) -> bytes:
    output = BytesIO()
    sf.write(output, np.full(30 * SAMPLE_RATE, amplitude), SAMPLE_RATE, format="WAV")
    return output.getvalue()


class SearchTests(unittest.TestCase):
    def test_rhythm_slide_finds_shifted_stem_in_a_different_mix(self) -> None:
        rate = config.ANALYSIS_SR
        size = 15 * rate
        offset = 111 * config.HOP
        rng = np.random.default_rng(23)
        envelope = np.zeros(size)
        for time in (0.24, 0.91, 1.6, 2.1, 3.5, 4.2, 6.25, 6.6, 7.8, 8.9, 10.3, 12.0, 14.5):
            first = round(time * rate)
            envelope[first:first + 1024] = np.hanning(1024)
        phase = 2 * np.pi * 430 * np.arange(size) / rate
        original = 0.5 * envelope * np.sin(phase)
        shifted = np.zeros(20 * rate)
        shifted[offset:offset + size] = 0.5 * envelope * np.cos(phase)
        query_mix = BytesIO()
        query_stem = BytesIO()
        sf.write(query_mix, original + rng.uniform(-0.1, 0.1, size), rate, format="WAV")
        sf.write(query_stem, original, rate, format="WAV")

        with TemporaryDirectory() as tmp:
            mix_path, stem_path = Path(tmp) / "mix.wav", Path(tmp) / "other.flac"
            sf.write(mix_path, shifted + rng.uniform(-0.1, 0.1, len(shifted)), rate)
            sf.write(stem_path, shifted, rate)
            results = [SearchResult("previews", "song", "other", 0.2, mix_path, stem_path,
                                    match_start_seconds=0.0, match_duration_seconds=15.0)]
            query = {facet: np.ones(2, np.float32) for facet in ("rhythm", "timbre")}
            scaling = {facet: (np.zeros(2), np.ones(2)) for facet in query}
            with patch("dp3.query.search.FeatureExtractor.analyze_search_window",
                       return_value={"other": query}) as extract:
                _refine_window_results(results, query_mix.getvalue(), query_stem.getvalue(),
                                       query, scaling, compare_melody=False)
            extract.assert_called_once()
            self.assertAlmostEqual(results[0].similarity, 1)
            self.assertAlmostEqual(results[0].match_start_seconds, offset / rate,
                                   delta=config.HOP / rate)
            self.assertEqual(results[0].match_duration_seconds, 15.0)

    def test_short_query_does_not_replace_a_window_with_partial_overlap(self) -> None:
        rate = config.ANALYSIS_SR
        rng = np.random.default_rng(5)
        source = rng.uniform(-0.5, 0.5, round(32.5 * rate))
        query_mix = BytesIO()
        sf.write(query_mix, source[:15 * rate], rate, format="WAV")
        upload = inspect_audio("query.wav", query_mix.getvalue())
        upload.clip_seconds = 15
        upload.clip_start_seconds = 0.0
        upload.clip_bytes = query_mix.getvalue()
        query_stem = BytesIO()
        sf.write(query_stem, np.full(15 * rate, 0.2), rate, format="WAV")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, mix in (("Overlap", source[round(2.5 * rate):]),
                              ("Unrelated", rng.uniform(-0.5, 0.5, 30 * rate))):
                path = root / "audio" / "previews" / f"{name}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, mix, rate)
                stem = root / "stems" / "previews" / name / "other.flac"
                stem.parent.mkdir(parents=True)
                sf.write(stem, np.full(30 * rate, 0.2), rate)
            rows = pd.DataFrame([
                {"dataset": "previews", "track_id": name, "stem": "other", "status": "ok",
                 "row": position, "window_start_seconds": 0, "window_duration_seconds": 15}
                for position, name in enumerate(("Overlap", "Unrelated"))
            ])
            vectors = np.array([[0.1, 1], [0.2, 1]], dtype=np.float32)
            index = SimilarityIndex(rows, {"timbre": vectors, "rhythm": vectors}, root)
            query = {facet: vectors[1] for facet in index.vectors}

            baseline = index.search("other", query, upload=upload, limit=2)
            self.assertEqual([result.track_id for result in baseline], ["Unrelated", "Overlap"])
            with patch("dp3.query.search.FeatureExtractor.analyze_search_window") as analyze:
                results = index.search("other", query, upload=upload, limit=2,
                                       query_stem_bytes=query_stem.getvalue())
                analyze.assert_not_called()
            self.assertEqual(results, baseline)
            self.assertEqual(results[1].match_duration_seconds, 15)

    def test_returns_three_playable_same_stem_matches(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ("Self", "Good", "Missing", "Medium", "Far", "Last")
            rows = []
            for position, name in enumerate(names):
                rows.append({"dataset": "previews", "track_id": name, "stem": "drums", "status": "ok", "row": position})
                mix = root / "audio" / "previews" / f"{name}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(wav_bytes(position / 20))
                if name != "Missing":
                    stem = root / "stems" / "previews" / name / "drums.flac"
                    stem.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(stem, np.zeros(30 * SAMPLE_RATE), SAMPLE_RATE)

            rows.append({"dataset": "previews", "track_id": "Self", "stem": "vocals", "status": "ok", "row": 6})
            vectors = np.array(
                [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.0, 0.8], [1.0, 0.0]],
                dtype=np.float32,
            )
            index = SimilarityIndex(pd.DataFrame(rows), {"timbre": vectors, "rhythm": vectors}, root)
            source = root / "audio" / "previews" / "Self.wav"
            upload = inspect_audio(source.name, source.read_bytes())
            upload.clip_bytes = whole_clip_audio(upload)
            upload.clip_start_seconds = 0.0

            results = index.search(
                "drums", {"timbre": vectors[0], "rhythm": vectors[0]}, upload=upload, limit=3
            )
            self.assertEqual([result.track_id for result in results], ["Good", "Medium", "Far"])
            self.assertTrue(all(result.stem == "drums" for result in results))
            self.assertTrue(all(result.mix_path.is_file() and result.stem_path.is_file() for result in results))
            self.assertEqual([result.similarity for result in results], sorted(
                (result.similarity for result in results), reverse=True
            ))

    def test_missing_saved_index_has_clear_error(self) -> None:
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SearchError, "index is missing"):
                SimilarityIndex.load(Path(tmp))

    def test_search_excludes_other_stem_types_and_the_source(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracks = (("Self", "drums"), ("DrumMatch", "drums"),
                      ("VocalMatch", "vocals"), ("BassMatch", "bass"))
            for position, (name, stem_name) in enumerate(tracks):
                mix = root / "audio" / "previews" / f"{name}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(wav_bytes((position + 1) / 20))
                stem_path = root / "stems" / "previews" / name / f"{stem_name}.flac"
                stem_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem_path, np.zeros(30 * SAMPLE_RATE), SAMPLE_RATE)
            rows = pd.DataFrame([
                {"dataset": "previews", "track_id": name, "stem": stem_name,
                 "status": "ok", "row": position}
                for position, (name, stem_name) in enumerate(tracks)
            ])
            vectors = np.array([[1, 0], [0.8, 0.2], [0.9, 0.1], [0, 1]], np.float32)
            index = SimilarityIndex(rows, {"timbre": vectors, "rhythm": vectors}, root)
            source = root / "audio" / "previews" / "Self.wav"
            upload = inspect_audio(source.name, source.read_bytes())
            upload.clip_bytes = whole_clip_audio(upload)
            upload.clip_start_seconds = 0.0

            query = {"timbre": vectors[0], "rhythm": vectors[0]}
            results = index.search("drums", query, upload=upload)

            self.assertEqual([(result.track_id, result.stem, result.stem_path.name) for result in results],
                             [("DrumMatch", "drums", "drums.flac")])

    def test_timbre_and_rhythm_contribute_equally(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("A", "B"):
                mix = root / "audio" / "previews" / f"{name}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(wav_bytes(0.1))
                stem = root / "stems" / "previews" / name / "drums.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.zeros(30 * SAMPLE_RATE), SAMPLE_RATE)
            rows = pd.DataFrame([
                {"dataset": "previews", "track_id": name, "stem": "drums", "status": "ok", "row": i}
                for i, name in enumerate(("A", "B"))
            ])
            timbre = np.array([[1, 1], [3, 3]], np.float32)
            rhythm = np.array([[3, 3], [1, 1]], np.float32)
            index = SimilarityIndex(rows, {"timbre": timbre, "rhythm": rhythm}, root)
            results = index.search("drums", {"timbre": timbre[0], "rhythm": rhythm[1]})
            self.assertEqual(len(results), 2)
            self.assertTrue(all(abs(result.similarity) < 1e-6 for result in results))


if __name__ == "__main__":
    unittest.main()
