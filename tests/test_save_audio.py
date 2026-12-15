"""Saving user uploads keeps the selected 30-second clip and chosen title."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import soundfile as sf

from dp3 import config
from dp3.library import (SnippetAlreadySaved, catalog_snippets, claim_song, correct_song_artist, library_writer,
                         record_snippet, retired_snippet_ids)
from dp3.migrate_library import migrate_library
from dp3.save_audio import USER_ADDED_DIR, save_and_index_upload, save_uploaded_audio
from dp3.search import SearchError, SimilarityIndex
from dp3.stem_service import STEM_NAMES, load_or_separate, stem_names
from dp3.upload import AudioUploadError, crop_audio, inspect_audio, whole_clip_audio
from dp3.window_index import build_window_index, load_window_index


SAMPLE_RATE = 8000


def make_upload(seconds: float):
    output = BytesIO()
    samples = np.arange(round(seconds * SAMPLE_RATE), dtype="float32") / (seconds * SAMPLE_RATE)
    sf.write(output, samples, SAMPLE_RATE, format="WAV")
    return inspect_audio("original.wav", output.getvalue())


class SaveAudioTests(unittest.TestCase):
    def test_song_matching_fills_artist_and_skips_an_existing_length(self) -> None:
        model = "htdemucs"
        names = stem_names(model)

        class Separator:
            sample_rate = SAMPLE_RATE

            def separate_array(self, audio, sample_rate):
                return {name: np.full_like(audio, 0.1) for name in names}, 0.0

        extractor = Mock()
        extractor.analyze.return_value = {"stems": {
            name: {"status": "ok", "rms_db": -2.0,
                   "timbre": np.ones(config.TIMBRE_DIM, np.float32),
                   "rhythm": np.ones(config.RHYTHM_DIM, np.float32)}
            for name in names
        }}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            def save(title, seconds, artist=None, source_seconds=None):
                upload = make_upload(source_seconds or seconds)
                upload.artist = artist
                upload.clip_seconds = seconds
                upload.clip_start_seconds = 0.0
                upload.clip_bytes = crop_audio(upload, 0.0, seconds)
                return save_and_index_upload(
                    upload, title, {}, lambda model: Separator(), data_root=root,
                    extractor_factory=Mock(return_value=extractor), model_name=model,
                )

            original = save("Dead Wrong", 30)
            with self.assertRaises(SnippetAlreadySaved) as skipped:
                save("dead  wrong", 30, "Tiny Jay", source_seconds=31)
            self.assertTrue(skipped.exception.artist_updated)
            relocated = skipped.exception.snippet.audio_file
            self.assertEqual(relocated, original.parents[2] / "Tiny Jay" / "30s" / original.name)
            self.assertFalse(original.exists())
            self.assertTrue((relocated.parents[1] / "15s").is_dir())
            extractor.analyze.assert_called_once()
            with self.assertRaises(SnippetAlreadySaved) as typo:
                save("Dead Wrong", 30, "Tiny Jag")
            self.assertEqual(typo.exception.snippet.audio_file, relocated)
            self.assertFalse(typo.exception.artist_updated)

            short = save("Other Song", 15)
            self.assertTrue((short.parents[1] / "30s").is_dir())
            long = save("Other Song", 30, "Tiny Jay")
            short = long.parents[1] / "15s" / short.name
            different_artist = save("Other Song", 30, "Another Artist", source_seconds=31)
            self.assertEqual(short.parents[1], long.parents[1])
            self.assertNotEqual(short.parents[1], different_artist.parents[1])
            self.assertEqual(short.parents[2].name, "Other Song")

            catalog = catalog_snippets(root)
            songs = {snippet.audio_file: song for song, snippet in catalog.values()}
            self.assertEqual(len(catalog), 4)
            self.assertEqual(songs[relocated].artist, "Tiny Jay")
            self.assertEqual(songs[short].artist, "Tiny Jay")
            self.assertEqual({snippet.length for snippet in songs[long].snippets}, {15, 30})
            self.assertEqual(songs[different_artist].artist, "Another Artist")
            pd.DataFrame(columns=["dataset", "track_id", "stem", "status", "row"]).to_csv(
                root / "index" / "embeddings_index.csv", index=False,
            )
            np.savez_compressed(
                root / "index" / "embeddings.npz",
                timbre=np.empty((0, config.TIMBRE_DIM), np.float32),
                rhythm=np.empty((0, config.RHYTHM_DIM), np.float32),
            )
            index = SimilarityIndex.load(root)
            ids = {snippet.audio_file: snippet.id for _, snippet in catalog.values()}
            self.assertEqual(index.user_artists[ids[short]], "Tiny Jay")
            self.assertEqual(index.user_artists[ids[long]], "Tiny Jay")
            self.assertEqual(index.user_song_ids[ids[short]], index.user_song_ids[ids[long]])
            with self.assertRaisesRegex(ValueError, "different 30s audio"):
                correct_song_artist(root, ids[long], "Tiny Jay", "Another Artist")
            self.assertEqual(catalog_snippets(root), catalog)

    def test_migration_preserves_snippet_ids_and_audio(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio_dir = root / "audio" / "user_added"
            audio_dir.mkdir(parents=True)
            for snippet_id, seconds, artist in (("older", 30, None), ("short", 15, "Tiny Jay")):
                filename = f"{snippet_id}.wav"
                (audio_dir / filename).write_bytes(make_upload(seconds).source_bytes)
                folder = root / "features" / "user_added" / snippet_id
                folder.mkdir(parents=True)
                (folder / "meta.json").write_text(json.dumps({
                    "title": "Dead Wrong", "artist": artist, "clip_seconds": seconds,
                    "song_filename": filename,
                }))
            self.assertEqual(migrate_library(root).imported, 2)
            self.assertEqual(migrate_library(root).imported, 0)

            catalog = catalog_snippets(root)
            self.assertEqual(set(catalog), {"older", "short"})
            self.assertEqual(catalog["older"][0], catalog["short"][0])
            self.assertEqual(catalog["older"][0].artist, "Tiny Jay")
            for snippet_id, seconds in (("older", 30), ("short", 15)):
                snippet = catalog[snippet_id][1]
                self.assertEqual(snippet.length, seconds)
                self.assertEqual(snippet.audio_file.name, "Dead Wrong.wav")
                self.assertEqual(snippet.audio_file.parent, audio_dir / "Dead Wrong" / "Tiny Jay" / f"{seconds}s")
                self.assertEqual(snippet.audio_file.read_bytes(), make_upload(seconds).source_bytes)
                self.assertFalse((audio_dir / f"{snippet_id}.wav").exists())

    def test_catalog_migration_groups_lengths_and_retires_identical_audio(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with library_writer(root) as connection:
                song = claim_song(connection, None, "Dead Wrong", "Tiny Jay",
                                  data_root=root, move=None)
                for snippet_id, seconds, source_seconds in (
                    ("a-original", 30, 30), ("b-duplicate", 30, 30),
                    ("c-distinct", 30, 29), ("d-short", 15, 15),
                ):
                    path = root / "audio" / "user_added" / song.title / song.id / snippet_id / "Dead Wrong.wav"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(make_upload(source_seconds).source_bytes)
                    record_snippet(connection, root, song, snippet_id, seconds, path)

            self.assertEqual(migrate_library(root).relocated, 4)
            self.assertEqual(migrate_library(root).relocated, 0)
            self.assertEqual(retired_snippet_ids(root), {"b-duplicate"})
            catalog = catalog_snippets(root)
            self.assertEqual(set(catalog), {"a-original", "c-distinct", "d-short"})
            artist = root / "audio" / "user_added" / "Dead Wrong" / "Tiny Jay"
            self.assertEqual({path.name for path in artist.iterdir()}, {"15s", "30s"})
            self.assertEqual(catalog["a-original"][1].audio_file, artist / "30s" / "Dead Wrong.wav")
            self.assertEqual(catalog["c-distinct"][1].audio_file.read_bytes(), make_upload(29).source_bytes)
            self.assertFalse((artist.parent / song.id).exists())

    def test_saved_fifteen_second_crop_appears_in_window_search(self) -> None:
        upload = make_upload(32)
        upload.clip_seconds = 15
        upload.clip_start_seconds = 7.0
        upload.clip_bytes = crop_audio(upload, 7.0, 15)
        names = stem_names("htdemucs_6s")
        query = {"timbre": np.ones(config.TIMBRE_DIM, np.float32),
                 "rhythm": np.ones(config.RHYTHM_DIM, np.float32)}
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 15 * SAMPLE_RATE), 0.1, np.float32) for name in names
        }, 0.0)
        extractor = Mock()
        extractor.analyze.return_value = {"stems": {
            name: {"status": "ok", "rms_db": -2.0, **query} for name in names
        }}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            index_dir = root / "index"
            index_dir.mkdir()
            pd.DataFrame(columns=["dataset", "track_id", "stem", "status", "row"]).to_csv(
                index_dir / "embeddings_index.csv", index=False,
            )
            np.savez_compressed(index_dir / "embeddings.npz", **{
                facet: np.empty((0, len(vector)), np.float32) for facet, vector in query.items()
            })
            saved = save_and_index_upload(
                upload, "Short Clip", {}, Mock(return_value=separator), data_root=root,
                extractor_factory=Mock(return_value=extractor), model_name="htdemucs_6s",
            )
            self.assertEqual(saved.parents[3], root / "audio" / "user_added")
            self.assertEqual(saved.name, "Short Clip.wav")
            self.assertEqual(saved.read_bytes(), upload.clip_bytes)
            other = make_upload(32)
            other.clip_seconds = 15
            other.clip_start_seconds = 8.0
            other.clip_bytes = crop_audio(other, 8.0, 15)
            save_and_index_upload(
                other, "Another Clip", {}, Mock(return_value=separator), data_root=root,
                extractor_factory=Mock(return_value=extractor), model_name="htdemucs_6s",
            )

            index = SimilarityIndex.load(root)
            self.assertEqual(set(index.rows["clip_seconds"]), {15})
            track_id = next(key for key, title in index.user_titles.items() if title == "Short Clip")
            stem_dir = root / "stems" / "user_added" / track_id
            self.assertEqual({path.stem for path in stem_dir.glob("*.flac")}, set(names))
            with self.assertRaisesRegex(SearchError, "No indexed vocals stems"):
                index.search("vocals", query)

            with patch("dp3.window_index.FeatureExtractor") as window_extractor:
                window_extractor.return_value.analyze_search_window.side_effect = (
                    lambda mix, stems: {"vocals": {
                        facet: vector * (1 if mix.mean() < 0.48 else 2)
                        for facet, vector in query.items()
                    }}
                )
                self.assertEqual(build_window_index(index), (2, 2))
            windows = load_window_index(index, "vocals")
            result = windows.search("vocals", query)[0]
            self.assertEqual(result.title, "Short Clip")
            self.assertEqual(result.stem_path, stem_dir / "vocals.flac")
            self.assertEqual(result.match_start_seconds, 0.0)
            self.assertEqual(result.match_duration_seconds, 15.0)
            self.assertEqual([match.title for match in windows.search("vocals", query, upload=upload)],
                             ["Another Clip"])

            reupload = inspect_audio(saved.name, saved.read_bytes())
            reupload.clip_seconds = 15
            reupload.clip_start_seconds = 0.0
            reupload.clip_bytes = whole_clip_audio(reupload, 15)
            _, origin = load_or_separate(
                reupload, {}, Mock(side_effect=AssertionError("Demucs was called")),
                data_root=root, model_name="htdemucs_6s",
            )
            self.assertEqual(origin, "disk")

    def test_saved_six_stems_reuse_previous_four_stem_estimates(self) -> None:
        upload = make_upload(30)
        upload.clip_bytes = whole_clip_audio(upload)
        upload.clip_start_seconds = 0.0
        calls = []

        class Separator:
            sample_rate = SAMPLE_RATE

            def __init__(self, model_name):
                self.model_name = model_name

            def separate_array(self, audio, sample_rate):
                calls.append(self.model_name)
                level = 0.1 if self.model_name == "htdemucs" else 0.5
                return {name: np.full((1, audio.shape[1]), level, np.float32)
                        for name in stem_names(self.model_name)}, 0.0

        class Extractor:
            def analyze(self, mix, stems):
                return {"stems": {
                    name: {"status": "ok", "rms_db": -2.0,
                           "timbre": np.ones(config.TIMBRE_DIM, np.float32),
                           "rhythm": np.ones(config.RHYTHM_DIM, np.float32)}
                    for name in stems
                }}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            factory = Separator
            load_or_separate(upload, {}, factory, data_root=root, model_name="htdemucs")
            saved = save_and_index_upload(
                upload, "Shared Stems", {}, factory, data_root=root,
                extractor_factory=Extractor, model_name="htdemucs_6s",
            )
            self.assertEqual(calls, ["htdemucs", "htdemucs_6s"])
            folder = next((root / "features" / "user_added").iterdir())
            meta = json.loads((folder / "meta.json").read_text())
            self.assertEqual(meta["shared_stems_model"], "htdemucs")
            stems_dir = root / "stems" / "user_added" / folder.name
            vocals = sf.read(stems_dir / "vocals.flac")[0]
            guitar = sf.read(stems_dir / "guitar.flac")[0]
            self.assertAlmostEqual(float(vocals.mean()), 0.1, places=3)
            self.assertAlmostEqual(float(guitar.mean()), 0.5, places=3)
            self.assertTrue(saved.is_file())

    def test_four_stem_upload_is_saved_and_indexed(self) -> None:
        upload = make_upload(30)
        upload.artist = "Four Stem Artist"
        upload.clip_bytes = whole_clip_audio(upload)
        upload.clip_start_seconds = 0.0
        model_name = "htdemucs"
        names = stem_names(model_name)

        class Separator:
            sample_rate = SAMPLE_RATE

            def separate_array(self, audio, sample_rate):
                return {name: np.full((1, audio.shape[1]), 0.1, np.float32)
                        for name in names}, 0.0

        class Extractor:
            def analyze(self, mix, stems):
                melody = np.zeros(config.MELODY_DIM, np.float32)
                melody[0] = 7
                return {"stems": {
                    name: {"status": "ok", "rms_db": -2.0,
                           "timbre": np.full(config.TIMBRE_DIM, 2, np.float32),
                           "rhythm": np.full(config.RHYTHM_DIM, 2, np.float32),
                           "melody": melody}
                    for name in stems
                }}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            index_dir = root / "index"
            index_dir.mkdir()
            pd.DataFrame([{
                "dataset": "previews", "track_id": "Existing", "stem": "drums",
                "status": "ok", "row": 0,
            }]).to_csv(index_dir / "embeddings_index.csv", index=False)
            np.savez_compressed(index_dir / "embeddings.npz",
                                timbre=np.ones((1, config.TIMBRE_DIM), np.float32),
                                rhythm=np.ones((1, config.RHYTHM_DIM), np.float32))
            saved = save_and_index_upload(
                upload, "Four Stem Song (Four Stem Artist)", {}, lambda model: Separator(), data_root=root,
                extractor_factory=Extractor, model_name=model_name,
            )
            self.assertEqual(saved.name, "Four Stem Song.wav")
            self.assertEqual(saved.parents[3], root / "audio" / "user_added")
            self.assertFalse((index_dir / "user_added").exists())
            index = SimilarityIndex.load(root)
            rows = index.rows[index.rows["dataset"] == "user_added"]
            self.assertEqual(set(rows["stem"]), set(names))
            track_id = rows.iloc[0]["track_id"]
            features_dir = root / "features" / "user_added" / track_id
            self.assertTrue((features_dir / "meta.json").is_file())
            self.assertTrue((features_dir / "vectors.npz").is_file())
            bass_row = rows.loc[rows["stem"] == "bass", "row"].iloc[0]
            drums_row = rows.loc[rows["stem"] == "drums", "row"].iloc[0]
            self.assertEqual(index.vectors["melody"][bass_row, 0], 7)
            self.assertFalse(index.vectors["melody"][drums_row].any())
            song, snippet = catalog_snippets(root)[track_id]
            self.assertEqual(song.artist, "Four Stem Artist")
            self.assertEqual(song.title, "Four Stem Song")
            self.assertEqual(snippet.audio_file, saved)
            self.assertEqual(index.user_artists[track_id], "Four Stem Artist")
            query = {"timbre": np.full(config.TIMBRE_DIM, 2, np.float32),
                     "rhythm": np.full(config.RHYTHM_DIM, 2, np.float32)}
            results = index.search("drums", query)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].artist, "Four Stem Artist")
            self.assertEqual(results[0].display_artist, "Four Stem Artist")
            self.assertEqual(results[0].title, "Four Stem Song")
            stem_dir = root / "stems" / "user_added" / track_id
            self.assertEqual({path.stem for path in stem_dir.glob("*.flac")}, set(names))
            reupload = inspect_audio(saved.name, saved.read_bytes())
            reupload.clip_bytes = whole_clip_audio(reupload)
            reupload.clip_start_seconds = 0.0
            disk_stems, origin = load_or_separate(
                reupload, {}, Mock(side_effect=AssertionError("Demucs was called")),
                data_root=root, model_name=model_name,
            )
            self.assertEqual(origin, "disk")
            self.assertEqual(set(disk_stems), set(names))

    def test_saved_crop_has_six_stems_and_can_be_a_search_result(self) -> None:
        upload = make_upload(31)
        upload.clip_bytes = crop_audio(upload, 1.0)
        upload.clip_start_seconds = 1.0

        class Separator:
            sample_rate = SAMPLE_RATE

            def separate_array(self, audio, sample_rate):
                self.calls += 1
                return {name: np.full((1, audio.shape[1]), 0.1, np.float32)
                        for name in STEM_NAMES}, 0.0

            calls = 0

        class Extractor:
            def analyze(self, mix, stems):
                return {"stems": {
                    name: {"status": "ok", "rms_db": -2.0,
                           "timbre": np.full(config.TIMBRE_DIM, 2, np.float32),
                           "rhythm": np.full(config.RHYTHM_DIM, 2, np.float32)}
                    for name in stems
                }, "meter_beats": 4, "meter_confidence": 0.8}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_dir = root / "index"
            base_dir.mkdir()
            pd.DataFrame([{
                "dataset": "previews", "track_id": "Existing", "stem": "drums",
                "status": "ok", "row": 0,
            }]).to_csv(base_dir / "embeddings_index.csv", index=False)
            np.savez_compressed(base_dir / "embeddings.npz",
                                timbre=np.ones((1, config.TIMBRE_DIM), np.float32),
                                rhythm=np.ones((1, config.RHYTHM_DIM), np.float32))
            separator = Separator()
            cache = {}
            saved = save_and_index_upload(
                upload, "My Saved Crop", cache, lambda model: separator,
                data_root=root, extractor_factory=Extractor,
            )
            self.assertEqual(separator.calls, 1)
            self.assertEqual(saved.parents[3], root / "audio" / "user_added")
            self.assertFalse((base_dir / "user_added").exists())
            self.assertEqual(saved.read_bytes(), upload.clip_bytes)
            index = SimilarityIndex.load(root)
            user_rows = index.rows[index.rows["dataset"] == "user_added"]
            self.assertEqual(len(user_rows), 6)
            track_id = user_rows.iloc[0]["track_id"]
            for stem in STEM_NAMES:
                path = root / "stems" / "user_added" / track_id / f"{stem}.flac"
                with sf.SoundFile(path) as audio:
                    self.assertEqual(audio.frames, 30 * SAMPLE_RATE)
            query = {"timbre": np.full(config.TIMBRE_DIM, 2, np.float32),
                     "rhythm": np.full(config.RHYTHM_DIM, 2, np.float32)}
            results = index.search("drums", query)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].title, "My Saved Crop")
            self.assertEqual(results[0].mix_path, saved)
            self.assertEqual(results[0].stem_path.name, "drums.flac")
            self.assertIsNone(results[0].artist)
            self.assertEqual(results[0].display_artist, "Unknown Artist")
            self.assertEqual(index.search("drums", query, upload=upload), [])
            reupload = inspect_audio(saved.name, saved.read_bytes())
            reupload.clip_bytes = whole_clip_audio(reupload)
            reupload.clip_start_seconds = 0.0
            disk_stems, origin = load_or_separate(
                reupload, {}, Mock(side_effect=AssertionError("Demucs was called")),
                data_root=root,
            )
            self.assertEqual(origin, "disk")
            self.assertEqual(set(disk_stems), set(STEM_NAMES))
            with self.assertRaises(FileExistsError):
                save_and_index_upload(upload, "My Saved Crop", cache, Mock(), data_root=root)

    def test_exact_upload_uses_edited_title_without_overwriting(self) -> None:
        self.assertEqual(USER_ADDED_DIR, Path(__file__).resolve().parents[1] /
                         "data" / "audio" / "user_added")
        upload = make_upload(30)
        upload.clip_bytes = whole_clip_audio(upload)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "user_added"
            path = save_uploaded_audio(upload, "My New Title", directory=directory)
            self.assertEqual(path.name, "My New Title.wav")
            self.assertEqual(path.read_bytes(), upload.source_bytes)
            with self.assertRaises(FileExistsError):
                save_uploaded_audio(upload, "My New Title", directory=directory)

    def test_long_upload_writes_only_saved_crop(self) -> None:
        upload = make_upload(31)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "user_added"
            with self.assertRaises(AudioUploadError):
                save_uploaded_audio(upload, "Cropped Song", directory=directory)
            self.assertFalse(directory.exists())

            upload.clip_bytes = crop_audio(upload, 1.0)
            upload.clip_start_seconds = 1.0
            path = save_uploaded_audio(upload, "Cropped Song", directory=directory)
            self.assertEqual(path.read_bytes(), upload.clip_bytes)
            with sf.SoundFile(path) as audio:
                self.assertEqual(audio.frames, 30 * SAMPLE_RATE)

    def test_audio_slightly_over_30_seconds_is_cropped(self) -> None:
        upload = make_upload(30.05)
        upload.clip_bytes = whole_clip_audio(upload)
        upload.clip_start_seconds = 0.0
        with TemporaryDirectory() as temporary:
            path = save_uploaded_audio(upload, "Encoder Padded", directory=Path(temporary))
            with sf.SoundFile(path) as audio:
                self.assertEqual(audio.frames, 30 * SAMPLE_RATE)

    def test_title_cannot_escape_save_directory(self) -> None:
        upload = make_upload(30)
        upload.clip_bytes = whole_clip_audio(upload)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "user_added"
            for title in ("../elsewhere", "", "bad\\name"):
                with self.subTest(title=title), self.assertRaises(AudioUploadError):
                    save_uploaded_audio(upload, title, directory=directory)
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
