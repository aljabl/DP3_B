"""Checks resumable window indexing and best-window result timestamps."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

from dp3 import config
from dp3.search import SimilarityIndex, crop_audio_bytes, excerpt_file_bytes
from dp3.window_index import build_window_index, index_progress, load_window_index, window_starts


def _wav(amplitude: float, seconds: int = 30) -> bytes:
    output = BytesIO()
    sf.write(output, np.full(seconds * 8000, amplitude, np.float32), 8000, format="WAV")
    return output.getvalue()


class WindowIndexTests(unittest.TestCase):
    def test_overlapping_windows_cover_both_ends(self) -> None:
        self.assertEqual(window_starts(30), [0.0, 5.0, 10.0, 15.0])
        self.assertEqual(window_starts(29.9), [0.0, 5.0, 10.0, 14.9])

    def test_index_resumes_and_returns_best_window_per_song(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for number, name in enumerate(("A", "B")):
                mix = root / "audio" / "previews" / f"{name}.wav"
                mix.parent.mkdir(parents=True, exist_ok=True)
                mix.write_bytes(_wav(0.1))
                stem = root / "stems" / "previews" / name / "guitar.flac"
                stem.parent.mkdir(parents=True, exist_ok=True)
                sf.write(stem, np.zeros(30 * 8000), 8000)
                rows.append({"dataset": "previews", "track_id": name, "stem": "guitar",
                             "status": "ok", "row": number})
            base = SimilarityIndex(pd.DataFrame(rows), {
                "timbre": np.zeros((2, 2), np.float32),
                "rhythm": np.zeros((2, 2), np.float32),
            }, root)

            def fake_extract(mix_path, stem_paths, extractor):
                values = (([0, 1], [10, 0]) if mix_path.stem == "A"
                          else ([8, 0], [0, 1]))
                melody = np.zeros(config.MELODY_DIM, dtype="<f4")
                melody[0] = 10 if mix_path.stem == "A" else 20
                return [("guitar", start * 5000,
                         np.asarray(vector, dtype="<f4").tobytes(),
                         np.asarray(vector, dtype="<f4").tobytes(), melody.tobytes())
                        for start, vector in enumerate(values)]

            with patch("dp3.window_index._extract_song", side_effect=fake_extract) as extract:
                self.assertEqual(build_window_index(base), (2, 2))
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(build_window_index(base), (2, 2))
                self.assertEqual(extract.call_count, 2)
            self.assertEqual(index_progress(base), (2, 2))

            windows = load_window_index(base, "guitar")
            np.testing.assert_array_equal(windows.vectors["melody"][:, 0], [10, 10, 20, 20])
            matches = windows.search("guitar", {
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
            legacy = load_window_index(base, "guitar")
            self.assertNotIn(config.MELODY, legacy.vectors)
            with patch("dp3.window_index._extract_song", side_effect=fake_extract):
                self.assertEqual(build_window_index(base, limit=1), (1, 2))
                partially_updated = load_window_index(base, "guitar")
                np.testing.assert_array_equal(partially_updated.vectors["melody"][:, 0], [10, 10, 0, 0])
                self.assertEqual(build_window_index(base), (2, 2))
            updated = load_window_index(base, "guitar")
            np.testing.assert_array_equal(updated.vectors["melody"][:, 0], [10, 10, 20, 20])

    def test_query_and_result_excerpts_are_fifteen_seconds(self) -> None:
        source = _wav(0.2)
        focused = crop_audio_bytes(source, 7.5)
        audio, sample_rate = sf.read(BytesIO(focused))
        self.assertEqual(len(audio), 15 * sample_rate)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "song.wav"
            path.write_bytes(source)
            excerpt = excerpt_file_bytes(path, 7.5)
            audio, sample_rate = sf.read(BytesIO(excerpt))
            self.assertEqual(len(audio), 15 * sample_rate)


if __name__ == "__main__":
    unittest.main()
