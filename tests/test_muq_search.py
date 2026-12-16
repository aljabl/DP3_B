"""Exercise MuQ indexing and retrieval without downloading weights."""

from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from dp3.query import muq_search
from dp3.query.search import SearchError, SimilarityIndex


class MuQTests(unittest.TestCase):
    def test_scope_resume_and_best_window(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for dataset in ("previews", "user_added", "fma", "harmonix"):
                mix = root / "audio" / dataset / "song.wav"
                mix.parent.mkdir(parents=True)
                sf.write(mix, np.full(30 * 8000, 0.1), 8000)
                stem = root / "stems" / dataset / "song" / "bass.flac"
                stem.parent.mkdir(parents=True)
                sf.write(stem, np.full(30 * 8000, 0.1), 8000)
                rows.append(dict(dataset=dataset, track_id="song", status="ok", stem="bass"))
            sf.write(root / "stems" / "previews" / "song" / "vocals.flac", np.full(30 * 8000, 0.1), 8000)
            rows.append(dict(dataset="previews", track_id="song", status="ok", stem="vocals"))
            index = SimilarityIndex(pd.DataFrame(rows), {}, root,
                                    user_source_paths={"song": root / "audio/user_added/song.wav"})
            audio = np.ones(30 * muq_search.RATE, np.float32)
            vectors = np.array([[0, 1], [1, 0], [0, 1], [-1, 0]], np.float32)
            with (patch.object(muq_search.librosa, "load", return_value=(audio, muq_search.RATE)),
                  patch.object(muq_search, "embed", return_value=vectors) as encode):
                muq_search.build(index, seconds=15)
                muq_search.build(index, seconds=15)
                self.assertEqual(encode.call_count, 4)
                self.assertEqual(encode.call_args.args[0].shape, (4, 15 * muq_search.RATE))
                encode.return_value = vectors[:1]
                muq_search.build(index, seconds=30)
                self.assertEqual(encode.call_count, 8)
            db = sqlite3.connect(muq_search.index_path(root, 15))
            with db:
                db.execute("INSERT INTO stems SELECT 'unlisted', track, stem, signature FROM stems LIMIT 1")
                db.execute("INSERT INTO windows SELECT 'unlisted', track, stem, start_ms, vector FROM windows LIMIT 1")
            db.close()
            with patch.object(muq_search, "query_vector", return_value=vectors[1]):
                results = muq_search.search(index, b"", "bass", 15, None)
                self.assertEqual([r.dataset for r in results], ["harmonix", "previews", "user_added"])
                self.assertTrue(all(r.match_start_seconds == 5 and r.similarity == 1 for r in results))
                self.assertTrue(all(r.match_duration_seconds == r.excerpt_seconds == 15 for r in results))
                results = muq_search.search(index, b"", "vocals", 30, None)
                self.assertEqual([(r.dataset, r.stem) for r in results], [("previews", "vocals")])
                with self.assertRaisesRegex(SearchError, "No matching MuQ windows"):
                    muq_search.search(index, b"", "drums", 30, None)
