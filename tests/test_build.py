"""Checks that legacy feature caches become a usable facet index."""

import json
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import soundfile as sf

from dp3.library import build_pipeline
from datasets import get_tracks
from dp3 import config
from dp3.library.cache import FeatureCache
from dp3.query.search import SimilarityIndex


class BuildTests(unittest.TestCase):
    def test_library_pipeline_repairs_partial_stems_and_indexes_snippet(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "audio" / "user_added" / "Saved Song.wav"
            original.parent.mkdir(parents=True)
            sf.write(original, np.full(8000, 0.2, dtype=np.float32), 8000)
            track_id = "saved-snippet"
            names = config.STEM_NAMES
            feature_dir = root / "features" / "user_added" / track_id
            feature_dir.mkdir(parents=True)
            (feature_dir / "meta.json").write_text(json.dumps({
                "song_filename": original.name, "title": "Saved Song", "artist": "Artist",
                "clip_seconds": 15, "rows": [{"stem": name, "row": -1} for name in names],
            }))
            stem_dir = root / "stems" / "user_added" / track_id
            stem_dir.mkdir(parents=True)
            original_stem = stem_dir / "drums.flac"
            sf.write(original_stem, np.full(8000, 0.25, dtype=np.float32), 8000)
            drum_bytes = original_stem.read_bytes()
            separator = Mock(sample_rate=8000)
            separator.separate_array.return_value = ({
                name: np.full((1, 8000), 0.1, dtype=np.float32) for name in names
            }, 0.0)
            extractor = Mock()
            extractor.analyze.return_value = {
                "tempo": 120, "n_beats": 8,
                "stems": {
                    name: {"status": "ok", "rms_db": -2,
                           "timbre": np.ones(config.TIMBRE_DIM, np.float32),
                           "rhythm": np.ones(config.RHYTHM_DIM, np.float32)}
                    for name in names
                },
            }

            with patch.object(config, "DATA", root), patch.object(config, "INDEX_DIR", root / "index"):
                track, = get_tracks("user_added")
                self.assertEqual(track.file_id, track_id)
                self.assertEqual(track.path.parents[2].name, "Saved Song")
                with patch.object(build_pipeline, "StemSeparator", return_value=separator) as factory:
                    self.assertEqual(build_pipeline.stage_separate([track], "user_added"), 0)
                    self.assertEqual(build_pipeline.stage_separate([track], "user_added"), 0)
                    factory.assert_called_once_with()
                with patch.object(build_pipeline, "FeatureExtractor", return_value=extractor):
                    self.assertEqual(build_pipeline.stage_extract([track], "user_added"), 0)
                    self.assertEqual(build_pipeline.stage_extract([track], "user_added"), 0)
                extractor.analyze.assert_called_once()
                self.assertEqual(original_stem.read_bytes(), drum_bytes)
                self.assertEqual({path.stem for path in stem_dir.glob("*.flac")}, set(names))

                build_pipeline.stage_table()
                # Older metadata can still reference a stem we no longer load.
                meta_path = feature_dir / "meta.json"
                meta = json.loads(meta_path.read_text())
                meta["rows"].append({"stem": "retired_stem", "row": -1})
                meta_path.write_text(json.dumps(meta))
                index = SimilarityIndex.load(root)
                self.assertEqual(index.user_titles[track_id], "Saved Song")
                self.assertEqual(set(index.rows["clip_seconds"]), {15})
                self.assertEqual(set(index.rows["stem"]), set(names))

    def test_table_skips_upload_melody_backfill_for_unreadable_stems(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved_vectors = []
            for track_id in ("missing-stem", "invalid-stem"):
                folder = root / "features" / "user_added" / track_id
                folder.mkdir(parents=True)
                (folder / "meta.json").write_text(json.dumps({"rows": [{"stem": "vocals", "row": 0}]}))
                path = folder / "vectors.npz"
                np.savez_compressed(path, timbre=np.ones((1, config.TIMBRE_DIM), dtype=np.float32))
                saved_vectors.append((path, path.read_bytes()))
            stem = root / "stems" / "user_added" / "invalid-stem" / "vocals.flac"
            stem.parent.mkdir(parents=True)
            stem.write_bytes(b"invalid audio")

            with patch.object(config, "DATA", root), patch.object(config, "INDEX_DIR", root / "index"):
                build_pipeline.stage_table()

            self.assertTrue((root / "index" / "embeddings_index.csv").is_file())
            self.assertTrue((root / "index" / "embeddings.npz").is_file())
            for path, original in saved_vectors:
                self.assertEqual(path.read_bytes(), original)

    def test_backfill_legacy_upload_preserves_nonmelodic_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "features" / "user_added" / "saved-song"
            folder.mkdir(parents=True)
            path = folder / "vectors.npz"
            timbre = np.ones((2, config.TIMBRE_DIM), dtype=np.float32)
            np.savez_compressed(path, timbre=timbre, rhythm=np.ones((2, config.RHYTHM_DIM)))
            (folder / "meta.json").write_text(json.dumps({"rows": [
                {"stem": "bass", "row": 0}, {"stem": "drums", "row": 1},
            ]}))
            pattern = np.zeros(config.MELODY_DIM, dtype=np.float32)
            pattern[0] = 42
            extractor = SimpleNamespace(extract=lambda _: pattern)
            with patch.object(build_pipeline, "load_mono", return_value=np.zeros(1)) as load:
                build_pipeline.backfill_upload_melody(folder.parent, root / "stems" / "user_added", extractor)
                build_pipeline.backfill_upload_melody(folder.parent, root / "stems" / "user_added", extractor)
            load.assert_called_once_with(root / "stems" / "user_added" / "saved-song" / "bass.flac")
            with np.load(path) as upgraded:
                np.testing.assert_array_equal(upgraded["timbre"], timbre)
                np.testing.assert_array_equal(upgraded["melody"][0], pattern)
                self.assertFalse(upgraded["melody"][1].any())

    def test_table_backfills_timbre_and_keeps_rows_aligned(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "features" / "previews" / "song" / "part"
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps({
                "tempo": 120, "n_beats": 8,
                "stems": {"drums": {"status": "ok", "rms_db": -2},
                          "vocals": {"status": "silent", "rms_db": -50}},
            }))
            chroma = np.ones(config.CHROMA_DIM, dtype=np.float32)
            mfcc = np.ones(config.MFCC_DIM, dtype=np.float32) * 2
            np.savez_compressed(folder / "features.npz", beat_times=np.arange(8),
                                drums__chroma=chroma, drums__mfcc=mfcc,
                                drums__chroma_beat=np.ones((12, 8)),
                                drums__mfcc_beat=np.ones((19, 8)))
            stem = root / "stems" / "previews" / "song" / "part" / "drums.flac"
            stem.parent.mkdir(parents=True)
            stem.touch()

            class StubTimbre:
                def extract(self, _audio):
                    return np.arange(config.TIMBRE_DIM, dtype=np.float32)

            class StubExtractor:
                def __init__(self):
                    self.extractors = {
                        config.TIMBRE: StubTimbre(),
                        config.RHYTHM: SimpleNamespace(
                            context=lambda *_: SimpleNamespace(meter_beats=4, meter_confidence=0.8),
                            extract=lambda *_: np.arange(config.RHYTHM_DIM, dtype=np.float32),
                        ),
                    }

            with patch.object(config, "DATA", root), patch.object(config, "INDEX_DIR", root / "index"), \
                    patch.object(build_pipeline, "FeatureExtractor", StubExtractor), \
                    patch.object(build_pipeline, "load_mono", return_value=np.zeros(1)):
                build_pipeline.stage_table()
                self.assertEqual(FeatureCache(root / "features" / "previews").missing_facets("song/part"), {})
                table = pd.read_csv(root / "index" / "embeddings_index.csv")
                with np.load(root / "index" / "embeddings.npz") as saved:
                    self.assertEqual(saved["timbre"].shape, (1, config.TIMBRE_DIM))
                    self.assertEqual(saved["rhythm"].shape, (1, config.RHYTHM_DIM))
                    np.testing.assert_array_equal(saved["timbre"][0], np.arange(config.TIMBRE_DIM))
                    np.testing.assert_array_equal(saved["rhythm"][0], np.arange(config.RHYTHM_DIM))
                    self.assertEqual(set(saved.files), set(config.IMPLEMENTED_FACETS))
                with np.load(folder / "features.npz") as cached:
                    np.testing.assert_array_equal(cached["drums__chroma"], chroma)
                    np.testing.assert_array_equal(cached["drums__mfcc"], mfcc)
                self.assertEqual(table["row"].tolist(), [0, -1])
                self.assertEqual(table["track_id"].tolist(), ["song/part", "song/part"])
                self.assertEqual(table["meter_beats"].tolist(), [4, 4])
                self.assertEqual(SimilarityIndex.load(root).vectors["timbre"].shape,
                                 (1, config.TIMBRE_DIM))
                self.assertEqual(FeatureCache(root / "features" / "previews").load("song/part")["meter_beats"], 4)

    def test_empty_table_has_two_dimensional_timbre_array(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "features" / "previews").mkdir(parents=True)
            with patch.object(config, "DATA", root), patch.object(config, "INDEX_DIR", root / "index"):
                build_pipeline.stage_table()
            with np.load(root / "index" / "embeddings.npz") as saved:
                self.assertEqual(saved["timbre"].shape, (0, config.TIMBRE_DIM))
                self.assertEqual(saved["rhythm"].shape, (0, config.RHYTHM_DIM))


if __name__ == "__main__":
    unittest.main()
