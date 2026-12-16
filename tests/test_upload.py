"""Checks audio uploads, saved clips, and the crop flow."""

from functools import partial
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from dp3 import config
from dp3.library.catalog import catalog_path, catalog_snippets, claim_song, library_writer
from dp3.library.save_audio import save_and_index_upload, save_uploaded_audio
from dp3.library.stem_service import load_or_separate
from dp3.audio.upload import AudioUploadError, crop_audio, inspect_audio, song_identity, whole_clip_audio


APP_PATH = Path(__file__).resolve().parents[1] / "dp3" / "app.py"
SAMPLE_RATE = 8000


def audio_bytes(seconds: int, *, format: str = "WAV") -> bytes:
    samples = np.repeat(np.arange(seconds, dtype="float32") / 32, SAMPLE_RATE)
    output = BytesIO()
    sf.write(output, samples, SAMPLE_RATE, format=format)
    return output.getvalue()


def alac_bytes(seconds: int, *, sample_rate: int = SAMPLE_RATE,
               container_format: str = "ipod", artist: str | None = None,
               title: str | None = None) -> bytes:
    """Encode a real, seekable ALAC/M4A fixture entirely in memory."""
    output = BytesIO()
    tone = np.sin(2 * np.pi * 440 * np.arange(sample_rate) / sample_rate)
    with av.open(output, mode="w", format=container_format) as container:
        if artist:
            container.metadata["artist"] = artist
        if title:
            container.metadata["title"] = title
        stream = container.add_stream("alac", rate=sample_rate)
        stream.layout = "mono"
        for second in range(seconds):
            samples = (tone * (4000 + second * 100)).astype(np.int16).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(samples, format="s16p", layout="mono")
            frame.sample_rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


class UploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("dp3.library.stem_service.DATA_ROOT", self.data_root))
        self.enterContext(patch("dp3.app.DATA_ROOT", self.data_root))

    def test_sidebar_writes_do_not_invalidate_the_search_catalog(self) -> None:
        from dp3.app import _catalog_index_revision, _file_version
        from dp3.library.sidebar_library import save_sidebar_clip

        path = catalog_path(self.data_root)
        with library_writer(self.data_root):
            pass
        revision = _catalog_index_revision(path, _file_version(path))
        audio = audio_bytes(15)
        upload = inspect_audio("preview.wav", audio)
        upload.clip_bytes = audio
        save_sidebar_clip(self.data_root, "preview", upload)
        self.assertEqual(revision, _catalog_index_revision(path, _file_version(path)))
        with library_writer(self.data_root) as connection:
            claim_song(connection, None, "Searchable song", None, data_root=self.data_root, move=None)
        self.assertNotEqual(revision, _catalog_index_revision(path, _file_version(path)))

    def test_library_restores_saved_clips_and_metadata_after_restart(self) -> None:
        from dp3.library.sidebar_library import save_sidebar_clip

        legacy = inspect_audio("legacy.wav", audio_bytes(30))
        legacy.clip_bytes = legacy.source_bytes
        legacy.clip_start_seconds = 2.0
        save_sidebar_clip(self.data_root, "legacy", legacy)

        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("new.wav", audio_bytes(15), "audio/wav").run()
        next(field for field in app.text_input if field.label == "Artist").set_value("Saved Artist").run()

        restarted = AppTest.from_file(str(APP_PATH)).run()
        self.assertFalse(restarted.exception)
        clips = {upload.title: upload for upload in restarted.session_state["audio_uploads"].values()}
        self.assertEqual(set(clips), {"legacy", "new"})
        self.assertEqual(clips["new"].artist, "Saved Artist")
        self.assertEqual(clips["legacy"].duration_seconds, 30)
        self.assertEqual(clips["legacy"].original_clip_start, 2.0)
        for upload in clips.values():
            self.assertEqual(upload.clip_seconds, 15)
            with sf.SoundFile(BytesIO(upload.clip_bytes)) as audio:
                self.assertEqual(audio.frames, 15 * SAMPLE_RATE)
        with sqlite3.connect(catalog_path(self.data_root)) as connection:
            length, audio = connection.execute(
                "SELECT length, audio FROM sidebar_clips WHERE id='legacy'"
            ).fetchone()
        self.assertEqual(length, 30)
        self.assertEqual(audio, legacy.source_bytes)
        self.assertEqual(catalog_snippets(self.data_root), {})

    def test_filename_artist_is_split_from_title(self) -> None:
        examples = (
            ("Boy Afraid (Saro).wav", "Boy Afraid", "Saro"),
            ("Artist - Song.wav", "Song", "Artist"),
            ("The Thizzle Dance - DJ Vlad Mix (DJ Vlad, Mac Dre).wav",
             "The Thizzle Dance - DJ Vlad Mix", "DJ Vlad, Mac Dre"),
            ("Song (Live).wav", "Song (Live)", None),
            ("Song (2011 Remaster).wav", "Song (2011 Remaster)", None),
            ("Song (Artist Remix).wav", "Song (Artist Remix)", None),
            ("Lava Lamps (feat. Beekwilder).wav",
             "Lava Lamps (feat. Beekwilder)", None),
        )
        source = audio_bytes(30)
        for filename, title, artist in examples:
            with self.subTest(filename=filename):
                upload = inspect_audio(filename, source)
                self.assertEqual(upload.title, title)
                self.assertEqual(upload.artist, artist)

    def test_metadata_artist_is_removed_from_embedded_title(self) -> None:
        upload = inspect_audio("opaque.m4a", alac_bytes(
            30, artist="Maty Noyes, Beekwilder",
            title="Lava Lamps (feat. Beekwilder)",
        ))
        self.assertEqual(upload.title, "Lava Lamps")
        self.assertEqual(upload.artist, "Maty Noyes, Beekwilder")
        self.assertEqual(song_identity("Song - Singer.wav", "Song"), ("Song", "Singer"))
        self.assertEqual(song_identity("Song (Singer) - Live.wav", metadata_artist="Singer"),
                         ("Song - Live", "Singer"))

    def test_artist_metadata_and_unknown_artist_fallback(self) -> None:
        tagged = inspect_audio("tagged.m4a", alac_bytes(30, artist="Tagged Artist"))
        self.assertEqual(tagged.artist, "Tagged Artist")
        self.assertEqual(tagged.display_artist, "Tagged Artist")
        unknown = inspect_audio("untagged.wav", audio_bytes(30))
        self.assertIsNone(unknown.artist)
        self.assertEqual(unknown.display_artist, "Unknown Artist")

    def test_alac_upload_crops_and_saves_as_playable_wav(self) -> None:
        source = alac_bytes(31)
        upload = inspect_audio("lossless.m4a", source)
        self.assertEqual(upload.duration_seconds, 31)
        clip = crop_audio(upload, 1.0)
        first_second = crop_audio(upload, 0.0)
        with sf.SoundFile(BytesIO(clip)) as audio:
            self.assertEqual(audio.frames, 30 * SAMPLE_RATE)
            cropped_peak = max(abs(audio.read(SAMPLE_RATE).ravel()))
        with sf.SoundFile(BytesIO(first_second)) as audio:
            original_peak = max(abs(audio.read(SAMPLE_RATE).ravel()))
        self.assertGreater(cropped_peak, original_peak)
        upload.clip_bytes = clip
        upload.clip_start_seconds = 1.0
        with TemporaryDirectory() as temporary:
            path = save_uploaded_audio(upload, "Lossless", directory=Path(temporary))
            self.assertEqual(path.name, "Lossless.wav")
            self.assertEqual(path.read_bytes(), clip)

        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("lossless.m4a", source, "audio/mp4").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["audio_uploads"])
        self.assertIn("15-second", app.error[0].value)

    def test_alac_exact_and_short_playback(self) -> None:
        exact = inspect_audio("exact.m4a", alac_bytes(30))
        exact.clip_bytes = whole_clip_audio(exact)
        with sf.SoundFile(BytesIO(exact.clip_bytes)) as audio:
            self.assertEqual(audio.frames, 30 * SAMPLE_RATE)
        with TemporaryDirectory() as temporary:
            path = save_uploaded_audio(exact, "Exact ALAC", directory=Path(temporary))
            self.assertEqual(path.name, "Exact ALAC.wav")
            self.assertEqual(path.read_bytes(), exact.clip_bytes)
        short = inspect_audio("short.m4a", alac_bytes(29))
        with sf.SoundFile(BytesIO(whole_clip_audio(short, None))) as audio:
            self.assertEqual(audio.format, "WAV")
            self.assertEqual(audio.frames, 29 * SAMPLE_RATE)
        with self.assertRaisesRegex(AudioUploadError, "does not contain ALAC"):
            inspect_audio("aac.m4a", audio_bytes(30))

        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value([
            ("ready.m4a", alac_bytes(15), "audio/mp4"),
            ("short.m4a", short.source_bytes, "audio/mp4"),
        ]).run()
        self.assertFalse(app.exception)
        accepted, = app.session_state["audio_uploads"].values()
        self.assertEqual(accepted.name, "ready.m4a")
        self.assertEqual(sf.info(BytesIO(accepted.clip_bytes)).frames, 15 * SAMPLE_RATE)
        self.assertIn("short.m4a", app.error[0].value)

    def test_alac_caf_container_is_accepted(self) -> None:
        upload = inspect_audio(
            "lossless.caf", alac_bytes(30, sample_rate=44100, container_format="caf")
        )
        from dp3.audio.upload import whole_clip_audio
        clip = whole_clip_audio(upload)
        with sf.SoundFile(BytesIO(clip)) as audio:
            self.assertLess(abs(audio.frames - upload.frames), 0.1 * upload.sample_rate)

    def test_only_fifteen_second_uploads_enter_the_library(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value([
            ("ready.mp3", audio_bytes(15, format="MP3"), "audio/mpeg"),
            ("exact.wav", audio_bytes(15), "audio/wav"),
            ("short.wav", audio_bytes(8), "audio/wav"),
            ("long.wav", audio_bytes(30), "audio/wav"),
        ]).run()

        self.assertFalse(app.exception)
        uploads = {upload.name: upload for upload in app.session_state["audio_uploads"].values()}
        self.assertEqual(set(uploads), {"ready.mp3", "exact.wav"})
        for upload in uploads.values():
            self.assertEqual(upload.clip_seconds, 15)
            self.assertEqual(sf.info(BytesIO(upload.clip_bytes)).frames, 15 * SAMPLE_RATE)
        self.assertEqual(len(app.error), 2)
        self.assertTrue(all("15-second" in error.value for error in app.error))
        self.assertFalse(any(radio.label == "Crop length" for radio in app.radio))
        self.assertTrue(any(button.label == "Separate into 4 stems" for button in app.button))
        self.assertIn("0:15", [caption.value for caption in app.caption])

    def test_invalid_and_short_audio_cannot_be_cropped(self) -> None:
        with self.assertRaises(AudioUploadError):
            inspect_audio("broken.mp3", b"not audio")
        short = inspect_audio("short.wav", audio_bytes(29))
        with self.assertRaises(AudioUploadError):
            crop_audio(short, 0)

    def test_encoder_padding_is_normalized_to_fifteen_seconds(self) -> None:
        from dp3.audio.upload import prepare_search_clip

        for offset in (-200, 200):
            with self.subTest(offset=offset):
                output = BytesIO()
                sf.write(output, np.zeros(15 * SAMPLE_RATE + offset), SAMPLE_RATE, format="WAV")
                upload = inspect_audio("preview.wav", output.getvalue())
                prepare_search_clip(upload)
                self.assertEqual(sf.info(BytesIO(upload.clip_bytes)).frames, 15 * SAMPLE_RATE)

    def test_separation_uses_four_stems_without_a_model_picker(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(15), "audio/wav").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.selectbox)
        self.assertTrue(any(button.label == "Separate into 4 stems" for button in app.button))

    def test_separation_saves_search_entry_only_when_checked_and_clicked(self) -> None:
        names = config.STEM_NAMES
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 15 * SAMPLE_RATE), 0.1, np.float32) for name in names
        }, 0.0)
        extractor = Mock()
        extractor.analyze.return_value = {"stems": {
            name: {"status": "ok", "rms_db": -2.0,
                   "timbre": np.ones(config.TIMBRE_DIM, np.float32),
                   "rhythm": np.ones(config.RHYTHM_DIM, np.float32)}
            for name in names
        }}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = root / "features" / "user_added"
            save = partial(save_and_index_upload, data_root=root,
                           extractor_factory=Mock(return_value=extractor))
            separate = partial(load_or_separate, data_root=root)
            with (patch("dp3.app.get_separator", return_value=separator),
                  patch("dp3.app.load_or_separate", separate),
                  patch("dp3.app.DATA_ROOT", root),
                  patch("dp3.app._prepare_short_search", return_value=(None, False)),
                  patch("dp3.app.save_and_index_upload", save)):
                app = AppTest.from_string("from dp3.app import main\nmain()").run()
                app.get("file_uploader")[0].upload("song.wav", audio_bytes(15), "audio/wav").run()
                separate_key = next(button.key for button in app.button if button.label.startswith("Separate into"))
                save_key = app.checkbox[0].key
                columns = app.get("column")
                left = next(i for i, column in enumerate(columns)
                            if app.button(key=separate_key) in column.children.values())
                self.assertEqual(columns[left + 1].checkbox[0].key, save_key)

                app.button(key=separate_key).click().run()
                self.assertFalse(features.exists())
                self.assertTrue(app.button(key=separate_key).disabled)

                app.checkbox(key=save_key).check().run()
                self.assertFalse(features.exists())
                self.assertFalse(app.button(key=separate_key).disabled)
                app.button(key=separate_key).click().run()

                self.assertFalse(app.exception)
                self.assertFalse(app.error, [error.value for error in app.error])
                self.assertTrue(app.button(key=separate_key).disabled)
                entry, = features.iterdir()
                self.assertTrue((entry / "vectors.npz").is_file())
                song, snippet = catalog_snippets(root)[entry.name]
                self.assertEqual(snippet.audio_file.name, "song.wav")
                self.assertTrue(snippet.audio_file.is_file())
                self.assertEqual(song.title, "song")
                self.assertIn("song", [button.label for button in app.button])
                self.assertEqual(next(iter(app.session_state["audio_uploads"].values())).title, "song")
                stem_dir = root / "stems" / "user_added" / entry.name
                self.assertEqual({path.stem for path in stem_dir.glob("*.flac")}, set(names))

                artist_key = next(field.key for field in app.text_input if field.label == "Artist")
                app.text_input(key=artist_key).set_value("Tiny Jay").run()
                app.button(key=separate_key).click().run()
                self.assertEqual(set(catalog_snippets(root)), {snippet.id})
                credited, saved = catalog_snippets(root)[snippet.id]
                self.assertEqual(credited.artist, "Tiny Jay")
                self.assertEqual(saved.audio_file.parent.parent.name, "Tiny Jay")

                app.text_input(key=artist_key).set_value("Tiny Jag").run()
                app.button(key=separate_key).click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error, [error.value for error in app.error])
                self.assertTrue(any("already saved" in element.value for element in app.success))
                self.assertEqual(set(catalog_snippets(root)), {snippet.id})
                self.assertEqual(catalog_snippets(root)[snippet.id][0].artist, "Tiny Jay")
                audio = saved.audio_file.read_bytes()
                next(button for button in app.button if button.label == "Correct saved artist to Tiny Jag").click().run()
                self.assertFalse(app.error, [error.value for error in app.error])
                self.assertEqual(set(catalog_snippets(root)), {snippet.id})
                corrected, moved = catalog_snippets(root)[snippet.id]
                self.assertEqual(corrected.artist, "Tiny Jag")
                self.assertEqual(moved.audio_file.parent.parent.name, "Tiny Jag")
                self.assertEqual(moved.audio_file.read_bytes(), audio)
                self.assertFalse(saved.audio_file.exists())
                separator.separate_array.assert_called_once()
                restarted = AppTest.from_string("from dp3.app import main\nmain()").run()
                restored, = restarted.session_state["audio_uploads"].values()
                self.assertEqual(restored.artist, "Tiny Jag")
                self.assertEqual(restored.clip_bytes, audio)
                next(button for button in restarted.button if button.label == "song").click().run()
                self.assertFalse(restarted.exception)
                self.assertTrue(any(button.label == "Vocals" for button in restarted.button))
                separator.separate_array.assert_called_once()

    def test_restarted_sidebar_loads_cached_four_stem_separation(self) -> None:
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 15 * SAMPLE_RATE), 0.1, np.float32) for name in config.STEM_NAMES
        }, 0.0)
        script = "from dp3.app import main\nmain()"
        with (patch("dp3.app.get_separator", return_value=separator),
              patch("dp3.app.load_or_separate", partial(load_or_separate, data_root=self.data_root))):
            app = AppTest.from_string(script).run()
            app.get("file_uploader")[0].upload("cached.wav", audio_bytes(15), "audio/wav").run()
            next(button for button in app.button if button.label == "Separate into 4 stems").click().run()
            self.assertEqual(catalog_snippets(self.data_root), {})

            restarted = AppTest.from_string(script).run()
            next(button for button in restarted.button if button.label == "cached").click().run()
            self.assertFalse(restarted.exception)
            self.assertTrue(any(button.label == "Vocals" for button in restarted.button))
            self.assertTrue(next(button for button in restarted.button
                                 if button.label == "Separate into 4 stems").disabled)
            separator.separate_array.assert_called_once()

    def test_separating_short_upload_starts_index_before_stem_selection(self) -> None:
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 15 * SAMPLE_RATE), 0.1, np.float32) for name in config.STEM_NAMES
        }, 0.0)
        job = Mock()
        job.status.return_value = True, None
        index = Mock(data_root=self.data_root)
        with (patch("dp3.app.get_separator", return_value=separator),
              patch("dp3.app.load_or_separate", partial(load_or_separate, data_root=self.data_root)),
              patch("dp3.app.get_similarity_index", return_value=index),
              patch("dp3.app._index_status", return_value=(0, 1, 0)),
              patch("dp3.app._window_build", return_value=job)):
            app = AppTest.from_string("from dp3.app import main\nmain()").run()
            app.get("file_uploader")[0].upload("short.wav", audio_bytes(15), "audio/wav").run()
            job.request.assert_not_called()
            next(button for button in app.button if button.label == "Separate into 4 stems").click().run()
            self.assertFalse(app.exception)
            job.request.assert_called_with(index)
            self.assertEqual(catalog_snippets(self.data_root), {})
            self.assertFalse(any("Find similar" in button.label for button in app.button))

    def test_edited_save_title_updates_library_label(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("original.wav", audio_bytes(15), "audio/wav").run()

        title = next(field for field in app.text_input if field.label == "Song title")
        title.set_value("My Library Title").run()

        self.assertFalse(app.exception)
        self.assertTrue(any(button.label == "My Library Title" for button in app.button))
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.name, "original.wav")

    def test_artist_field_updates_song_and_library_labels(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("original.wav", audio_bytes(15), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertTrue(any("Play original by Unknown Artist" in item.value
                            for item in app.get("html")))

        artist = next(field for field in app.text_input if field.label == "Artist")
        artist.set_value("  My Artist  ").run()
        self.assertFalse(app.exception)
        self.assertEqual(upload.artist, "My Artist")
        html = [item.value for item in app.get("html")]
        self.assertTrue(any("library-artist\">My Artist</h3>" in item for item in html))
        self.assertTrue(any("Play original by My Artist" in item
                            for item in html))

        next(field for field in app.text_input
             if field.label == "Artist").set_value(" ").run()
        self.assertIsNone(upload.artist)
        self.assertTrue(any("Unknown Artist" in item.value for item in app.get("html")))

    def test_filename_artist_populates_save_fields_and_display(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload(
            "Boy Afraid (Saro).wav", audio_bytes(15), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.title, "Boy Afraid")
        self.assertEqual(upload.artist, "Saro")
        self.assertTrue(any(button.label == "Boy Afraid" for button in app.button))
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Song title"), "Boy Afraid")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Artist"), "Saro")

    def test_edited_title_removes_artist_credit(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(15), "audio/wav").run()
        next(field for field in app.text_input
             if field.label == "Song title").set_value("Song (Singer)").run()

        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.title, "Song")
        self.assertEqual(upload.artist, "Singer")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Song title"), "Song")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Artist"), "Singer")


if __name__ == "__main__":
    unittest.main()
