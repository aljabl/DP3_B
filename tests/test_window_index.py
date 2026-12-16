"""Checks resumable window indexing and best-window result timestamps."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import soundfile as sf
from streamlit.testing.v1 import AppTest

from dp3 import config
from dp3.library.catalog_sources import full_song_paths
from dp3.query.search import SearchError, SimilarityIndex, excerpt_file_bytes
from dp3.library.window_index import _extract_song, build_window_index, index_progress, load_window_index, window_starts
from dp3.library.window_jobs import WindowBuild


def _wav(amplitude: float, seconds: float = 30) -> bytes:
    output = BytesIO()
    sf.write(output, np.full(round(seconds * 8000), amplitude, np.float32), 8000, format="WAV")
    return output.getvalue()


class WindowIndexTests(unittest.TestCase):
    def test_background_build_coalesces_requests_while_running(self) -> None:
        first, intermediate, latest = object(), object(), object()
        started, release, finished = Event(), Event(), Event()
        jobs = []

        def build(index, *, seconds):
            jobs.append((index, seconds))
            if index is first:
                started.set()
                release.wait(2)
            else:
                finished.set()

        with patch("dp3.library.window_jobs.build_window_index", side_effect=build):
            worker = WindowBuild(15)
            worker.request(first)
            try:
                self.assertTrue(started.wait(2))
                worker.request(first)
                worker.request(intermediate)
                worker.request(latest)
            finally:
                release.set()
            self.assertTrue(finished.wait(2))
        self.assertEqual(jobs, [(first, 15), (latest, 15)])

    def test_overlapping_windows_cover_both_ends(self) -> None:
        self.assertEqual(window_starts(30), [0.0, 5.0, 10.0, 15.0])
        self.assertEqual(window_starts(29.9), [0.0, 5.0, 10.0, 14.9])
        self.assertEqual(window_starts(29.9998), [0.0, 5.0, 10.0, 14.999])
        self.assertEqual(window_starts(14.98), [])
        self.assertEqual(window_starts(62, 30), [0.0, 15.0, 30.0, 32.0])
        self.assertEqual(window_starts(60, 30), [0.0, 15.0, 30.0])

    def test_ranked_windows_play_exactly_fifteen_seconds_across_datasets(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {
                "previews": ("preview", root / "audio/previews/preview.wav", 30, 30),
                "harmonix": ("long", root / "audio/harmonix/long.wav", 62, 62),
                "user_added": ("saved", root / "audio/user_added/saved.wav", 15, 15),
                "fma": ("000001_track", root / "audio/fma/fma_small/000/000001.mp3", 36, 36),
                "short": ("short", root / "audio/previews/short.wav", 15, 14.98),
                "tail": ("tail", root / "audio/previews/tail.wav", 29.99975, 29.99975),
            }
            rows, scores = [], []
            for dataset, (track, mix, length, stem_length) in paths.items():
                dataset = "previews" if dataset in {"short", "tail"} else dataset
                mix.parent.mkdir(parents=True, exist_ok=True)
                sf.write(mix, np.ones(round(length * 8000)) / 10, 8000)
                stem = root / "stems" / dataset / track / "drums.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.ones(round(stem_length * 8000)) / 10, 8000)
                starts = {"long": (0, 30, 55), "tail": (0, 15)}.get(track, (0,))
                for start in starts:
                    rows.append({"dataset": dataset, "track_id": track, "stem": "drums",
                                 "window_start_seconds": start, "window_duration_seconds": 15})
                    scores.append(start)
            index = SimilarityIndex(pd.DataFrame(), {}, root,
                                    user_source_paths={"saved": paths["user_added"][1]})
            results = index.ranked_results(pd.DataFrame(rows), np.asarray(scores), None, 10, True)
            self.assertEqual({r.track_id for r in results}, {"preview", "long", "saved", "000001_track", "tail"})
            self.assertEqual(results[0].track_id, "long")
            self.assertEqual(results[0].match_start_seconds, 30)
            self.assertAlmostEqual(results[1].match_start_seconds, 14.99975)
            for result in results:
                self.assertEqual(result.excerpt_seconds, 15)
                for path in (result.mix_path, result.stem_path):
                    audio = excerpt_file_bytes(path, result.match_start_seconds, result.excerpt_seconds)
                    self.assertEqual(sf.info(BytesIO(audio)).duration, 15)

    def test_indexing_uses_the_final_complete_window_for_each_stem(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mix = root / "mix.wav"
            mix.touch()
            drums, bass, vocals = (root / f"{stem}.flac" for stem in ("drums", "bass", "vocals"))
            for path in (drums, bass, vocals):
                path.touch()
            rate = config.ANALYSIS_SR
            audio = {mix: np.zeros(32 * rate), drums: np.zeros(32 * rate),
                     bass: np.zeros(20 * rate + 15), vocals: np.zeros(15 * rate - 15)}
            features = {"rhythm": np.ones(2), "timbre": np.ones(2)}

            def analyze(mix_window, stem_windows):
                self.assertEqual(len(mix_window), 15 * rate)
                self.assertTrue(all(len(window) == 15 * rate for window in stem_windows.values()))
                return dict.fromkeys(stem_windows, features)

            with (patch("dp3.library.window_index.load_mono", side_effect=audio.__getitem__),
                  patch("dp3.audio.features.FeatureExtractor.analyze_search_window", side_effect=analyze)):
                from dp3.audio.features import FeatureExtractor

                windows = _extract_song(mix, {"bass": bass, "drums": drums, "vocals": vocals},
                                        FeatureExtractor(), 15)
            starts = {stem: [row[1] for row in windows if row[0] == stem]
                      for stem in ("bass", "drums", "vocals")}
            self.assertEqual(starts, {"bass": [0, 5000], "drums": [0, 5000, 10000, 15000, 17000],
                                      "vocals": []})

    def test_full_song_catalog_merges_previews_and_pads_short_recordings(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = root / "audio/other/full_songs/Artist - Song (Official Audio) [abcdefghijk].wav"
            short = full.with_name("Brief.wav")
            preview = root / "audio/previews/Song (Artist).wav"
            for path, duration in ((full, 30), (short, 4), (preview, 15)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_wav(.1, duration))
            keys = {path: key for key, path in full_song_paths(root).items()}
            tracks = [("other", keys[full], 30), ("other", keys[short], 4),
                      ("previews", "Song(Artist)", 15)]
            for dataset, track, duration in tracks:
                stem = root / "stems" / dataset / track / "drums.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.full(8000 * duration, .1), 8000)
            index = SimilarityIndex(pd.DataFrame(columns=["dataset", "track_id", "stem", "status"]),
                                    {}, root)
            with patch("dp3.audio.features.FeatureExtractor.track_beats", side_effect=ValueError("No beat grid")):
                self.assertEqual(build_window_index(index), (3, 3))
            indexed = load_window_index(index, "drums")
            self.assertEqual(len(indexed.rows), 6)
            scores = np.array([1 if row.track_id == keys[full] and row.window_start_seconds == 10
                               else .5 for row in indexed.rows.itertuples()])
            results = indexed.ranked_results(indexed.rows, scores, None, 3, True)
            self.assertEqual([(result.track_id, result.match_start_seconds) for result in results],
                             [(keys[full], 10), (keys[short], 0)])
            audio = excerpt_file_bytes(results[1].stem_path, 0, 15)
            samples, rate = sf.read(BytesIO(audio))
            self.assertEqual(len(samples), 15 * rate)
            self.assertTrue(np.all(samples[4 * rate:] == 0))

    def test_index_resumes_and_returns_best_window_per_song(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for number, name in enumerate(("A", "B")):
                mix = root / "audio" / "previews" / f"{name}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(_wav(0.1))
                stem = root / "stems" / "previews" / name / "other.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.zeros(30 * 8000), 8000)
                rows.append({"dataset": "previews", "track_id": name, "stem": "other",
                             "status": "ok", "row": number})
            base = SimilarityIndex(pd.DataFrame(rows), {
                "timbre": np.zeros((2, 2), np.float32),
                "rhythm": np.zeros((2, 2), np.float32),
            }, root)

            def fake_extract(mix_path, stem_paths, extractor, seconds):
                values = (([0, 1], [10, 0]) if mix_path.stem == "A"
                          else ([8, 0], [0, 1]))
                melody = np.zeros(config.MELODY_DIM, dtype="<f4")
                melody[0] = 10 if mix_path.stem == "A" else 20
                return [("other", start * 5000,
                         np.asarray(vector, dtype="<f4").tobytes(),
                         np.asarray(vector, dtype="<f4").tobytes(), melody.tobytes())
                        for start, vector in enumerate(values)]

            with patch("dp3.library.window_index._extract_song", side_effect=fake_extract) as extract:
                self.assertEqual(build_window_index(base), (2, 2))
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(build_window_index(base), (2, 2))
                self.assertEqual(extract.call_count, 2)
            self.assertEqual(index_progress(base), (2, 2))

            windows = load_window_index(base, "other")
            np.testing.assert_array_equal(windows.vectors["melody"][:, 0], [10, 10, 20, 20])
            matches = windows.search("other", {
                "timbre": np.array([10, 0], np.float32),
                "rhythm": np.array([10, 0], np.float32),
            }, distinct_songs=True)
            self.assertEqual(len(matches), 2)
            self.assertEqual(matches[0].track_id, "A")
            self.assertEqual(matches[0].match_start_seconds, 5.0)
            self.assertEqual(matches[0].match_duration_seconds, 15.0)
            self.assertEqual(len({result.track_id for result in matches}), 2)

            database = root / "index" / "windows_15.sqlite3"
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("ALTER TABLE windows DROP COLUMN melody")
                connection.execute("UPDATE completed SET signature = 'legacy'")
            self.assertEqual(index_progress(base), (0, 2))
            with self.assertRaisesRegex(SearchError, "incomplete"):
                load_window_index(base, "other")
            with patch("dp3.library.window_index._extract_song", side_effect=fake_extract):
                self.assertEqual(build_window_index(base, limit=1), (1, 2))
                self.assertEqual(index_progress(base), (1, 2))
                with self.assertRaisesRegex(SearchError, "incomplete"):
                    load_window_index(base, "other")
                self.assertEqual(build_window_index(base), (2, 2))
            updated = load_window_index(base, "other")
            np.testing.assert_array_equal(updated.vectors["melody"][:, 0], [10, 10, 20, 20])

    def test_30_second_window_index_resumes_and_records_match_duration(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for number, track in enumerate(("A", "B")):
                mix = root / "audio" / "harmonix" / f"{track}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(_wav(0.1, 62))
                stem = root / "stems" / "harmonix" / track / "other.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.zeros(62 * 8000), 8000)
                rows.append({"dataset": "harmonix", "track_id": track, "stem": "other",
                             "status": "ok", "row": number})
            index = SimilarityIndex(pd.DataFrame(rows), {}, root)

            def extract(mix_path, stem_paths, extractor, seconds):
                self.assertEqual(seconds, 30)
                rows = []
                for start in window_starts(62, seconds):
                    match = mix_path.stem == "A" and start == 32.0
                    vector = np.asarray([10, 0] if match else [0, 2], dtype="<f4").tobytes()
                    rows.append(("other", round(start * 1000), vector, vector, None))
                    rows.append(("vocals", round(start * 1000), vector, vector, None))
                return rows

            with patch("dp3.library.window_index._extract_song", side_effect=extract) as mocked:
                self.assertEqual(build_window_index(index, seconds=30, limit=1), (1, 2))
                self.assertEqual(index_progress(index, 30), (1, 2))
                self.assertEqual(build_window_index(index, seconds=30), (2, 2))
                self.assertEqual(build_window_index(index, seconds=30), (2, 2))
                self.assertEqual(mocked.call_count, 2)
            self.assertFalse((root / "index" / "windows_15.sqlite3").exists())

            windows = load_window_index(index, "other", 30)
            self.assertEqual(set(windows.rows["stem"]), {"other"})
            query = {facet: np.asarray([10, 0], np.float32) for facet in ("timbre", "rhythm")}
            match = windows.search("other", query, distinct_songs=True)[0]
            self.assertEqual(match.track_id, "A")
            self.assertEqual(match.match_start_seconds, 32.0)
            self.assertEqual(match.match_duration_seconds, 30.0)

    def test_short_results_play_and_long_results_need_an_allowance(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.wav"
            path.write_bytes(_wav(0.2, 90))
            short = Path(tmp) / "short.wav"
            short.write_bytes(_wav(0.2, 30))
            padded = Path(tmp) / "padded.wav"
            padded.write_bytes(_wav(0.2, 30.05))
            script = f"""
from pathlib import Path
from dp3.app import show_result_card
from dp3.query.search import SearchResult
path = Path({str(path)!r})
short = Path({str(short)!r})
padded = Path({str(padded)!r})
show_result_card(1, SearchResult('harmonix', 'test', 'vocals', 0.9, path, path))
show_result_card(2, SearchResult('user_added', 'test', 'vocals', 0.9, path, path))
show_result_card(3, SearchResult('harmonix', 'cleared', 'vocals', 0.9, path, path,
                                match_start_seconds=45.0, match_duration_seconds=30.0))
show_result_card(4, SearchResult('previews', 'short', 'vocals', 0.9, short, short))
show_result_card(5, SearchResult('fma', 'padded', 'vocals', 0.9, padded, short,
                                match_start_seconds=0.0, match_duration_seconds=30.0))
show_result_card(6, SearchResult('harmonix', 'long-stem', 'vocals', 0.9, short, path))
"""
            with (patch.dict(config.RESULT_EXCERPT_SECONDS_BY_TRACK, {("harmonix", "cleared"): 12}),
                  patch("dp3.app.waveform_player_html", return_value="<div></div>") as player):
                app = AppTest.from_string(script).run()
            self.assertFalse(app.exception)
            captions = [caption.value for caption in app.caption]
            self.assertEqual(captions.count("Playback unavailable for this result."), 2)
            durations = [sf.info(BytesIO(call.args[0])).duration for call in player.call_args_list]
            self.assertEqual(durations, [30.0, 30.0, 12.0, 12.0, 30.0, 30.0, 30.0, 30.0])

    def test_result_excerpts_are_fifteen_seconds(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "song.wav"
            path.write_bytes(_wav(0.2))
            excerpt = excerpt_file_bytes(path, 7.5)
            audio, sample_rate = sf.read(BytesIO(excerpt))
            self.assertEqual(len(audio), 15 * sample_rate)


if __name__ == "__main__":
    unittest.main()
