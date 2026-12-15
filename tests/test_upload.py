"""Checks audio uploads, saved clips, and the crop flow."""

from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from dp3 import config
from dp3.crop_window import waveform_peaks
from dp3.library import catalog_path, catalog_snippets, claim_song, library_writer
from dp3.save_audio import save_and_index_upload, save_uploaded_audio
from dp3.stem_service import load_or_separate, stem_names
from dp3.upload import (AudioUploadError, crop_audio, inspect_audio, song_identity,
                        source_audio_for_playback)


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
        self.enterContext(patch("dp3.stem_service.DATA_ROOT", self.data_root))
        self.enterContext(patch("dp3.app.DATA_ROOT", self.data_root))

    def test_sidebar_writes_do_not_invalidate_the_search_catalog(self) -> None:
        from dp3.app import _catalog_index_revision, _file_version
        from dp3.sidebar_library import save_sidebar_clip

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
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value([
            ("short.wav", audio_bytes(19), "audio/wav"),
            ("unfinished.wav", audio_bytes(35), "audio/wav"),
            ("long.wav", audio_bytes(31), "audio/wav"),
        ]).run()
        crop_key = next(key for key in app.session_state if key.startswith("crop_window_"))
        app.session_state[crop_key] = {"start": 1.0}
        app.run()
        next(button for button in app.button if button.label == "Save this 30-second crop").click().run()
        next(field for field in app.text_input if field.label == "Artist").set_value("Saved Artist").run()

        restarted = AppTest.from_file(str(APP_PATH)).run()
        self.assertFalse(restarted.exception)
        clips = {upload.title: upload for upload in restarted.session_state["audio_uploads"].values()}
        self.assertEqual(set(clips), {"short", "long"})
        saved = clips["long"]
        self.assertEqual(saved.artist, "Saved Artist")
        self.assertEqual(saved.duration_seconds, 30)
        self.assertEqual(saved.original_clip_start, 1.0)
        with sf.SoundFile(BytesIO(saved.clip_bytes)) as audio:
            self.assertAlmostEqual(audio.read(1)[0], 1 / 32)
        self.assertEqual(catalog_snippets(self.data_root), {})

        restarted.get("file_uploader")[0].upload("long.wav", audio_bytes(31), "audio/wav").run()
        reattached = next(item for item in restarted.session_state["audio_uploads"].values()
                          if item.title == "long")
        self.assertEqual(reattached.duration_seconds, 31)
        self.assertEqual(reattached.clip_start_seconds, 1.0)
        self.assertEqual(reattached.clip_bytes, saved.clip_bytes)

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
        session_upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertIsNone(session_upload.clip_bytes)
        self.assertTrue(any(button.label == "Save this 30-second crop" for button in app.button))

    def test_alac_exact_and_short_playback(self) -> None:
        exact = inspect_audio("exact.m4a", alac_bytes(30))
        from dp3.upload import whole_clip_audio
        exact.clip_bytes = whole_clip_audio(exact)
        with sf.SoundFile(BytesIO(exact.clip_bytes)) as audio:
            self.assertEqual(audio.frames, 30 * SAMPLE_RATE)
        with TemporaryDirectory() as temporary:
            path = save_uploaded_audio(exact, "Exact ALAC", directory=Path(temporary))
            self.assertEqual(path.name, "Exact ALAC.wav")
            self.assertEqual(path.read_bytes(), exact.clip_bytes)
        short = inspect_audio("short.m4a", alac_bytes(29))
        playable, mime_type = source_audio_for_playback(short)
        self.assertEqual(mime_type, "audio/wav")
        self.assertIs(playable, source_audio_for_playback(short)[0])
        with sf.SoundFile(BytesIO(playable)) as audio:
            self.assertEqual(audio.frames, 29 * SAMPLE_RATE)
        with self.assertRaisesRegex(AudioUploadError, "does not contain ALAC"):
            inspect_audio("aac.m4a", audio_bytes(30))

        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value([
            ("exact.m4a", exact.source_bytes, "audio/mp4"),
            ("short.m4a", short.source_bytes, "audio/mp4"),
        ]).run()
        self.assertFalse(app.exception)
        uploads = {item.name: item for item in app.session_state["audio_uploads"].values()}
        self.assertIsNotNone(uploads["exact.m4a"].clip_bytes)
        self.assertIsNotNone(uploads["short.m4a"].clip_bytes)

    def test_alac_caf_container_is_accepted(self) -> None:
        upload = inspect_audio(
            "lossless.caf", alac_bytes(30, sample_rate=44100, container_format="caf")
        )
        from dp3.upload import whole_clip_audio
        clip = whole_clip_audio(upload)
        with sf.SoundFile(BytesIO(clip)) as audio:
            self.assertLess(abs(audio.frames - upload.frames), 0.1 * upload.sample_rate)

    def test_long_upload_requires_saved_crop_and_remains_in_session(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(31), "audio/wav").run()

        self.assertFalse(app.exception)
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertIsNone(upload.clip_bytes)
        self.assertFalse(any(button.key.startswith("choose_audio_") for button in app.button))
        self.assertTrue(any(button.label == "Save this 30-second crop" for button in app.button))
        self.assertFalse(app.checkbox)

        crop_key = next(key for key in app.session_state if key.startswith("crop_window_"))
        peaks = waveform_peaks(upload)
        self.assertEqual(len(peaks), 96)
        self.assertLess(peaks[0], peaks[-1])
        app.session_state[crop_key] = {"start": 1.0}
        app.run()
        next(button for button in app.button if button.label == "Save this 30-second crop").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(upload.clip_start_seconds, 1.0)
        self.assertTrue(any(button.key.startswith("choose_audio_") for button in app.button))
        self.assertFalse(any(button.label == "Save this 30-second crop" for button in app.button))
        self.assertFalse(app.checkbox[0].disabled)
        self.assertIn("0:30", [caption.value for caption in app.caption])
        with sf.SoundFile(BytesIO(upload.clip_bytes)) as clip:
            self.assertEqual(clip.frames, 30 * SAMPLE_RATE)
            self.assertAlmostEqual(clip.read(1)[0], 1 / 32, places=3)

        app.session_state[crop_key] = {"start": 0.0}
        app.run()
        self.assertFalse(app.checkbox)
        self.assertTrue(any(button.label == "Save this 30-second crop" for button in app.button))
        self.assertEqual(upload.clip_start_seconds, 1.0)

        app.get("file_uploader")[0].clear().run()
        self.assertEqual(len(app.session_state["audio_uploads"]), 1)
        self.assertIsNotNone(upload.clip_bytes)

    def test_fifteen_second_length_is_chosen_during_cropping(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(31), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))

        self.assertEqual(app.radio[0].label, "Crop length")
        app.radio[0].set_value(15).run()
        self.assertTrue(any(button.label == "Save this 15-second crop" for button in app.button))
        crop_key = next(key for key in app.session_state if key.startswith("crop_window_")
                        and key.endswith("_15"))
        app.session_state[crop_key] = {"start": 10.0}
        app.run()
        next(button for button in app.button if button.label == "Save this 15-second crop").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(upload.clip_seconds, 15)
        self.assertEqual(upload.clip_start_seconds, 10.0)
        with sf.SoundFile(BytesIO(upload.clip_bytes)) as clip:
            self.assertEqual(clip.frames, 15 * SAMPLE_RATE)
            self.assertAlmostEqual(clip.read(1)[0], 10 / 32, places=3)
        self.assertFalse(app.checkbox[0].disabled)
        self.assertIn("0:15", [caption.value for caption in app.caption])
        self.assertFalse(any(radio.label == "Search excerpt" for radio in app.radio))
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(AudioUploadError, "30-second crop"):
                save_uploaded_audio(upload, "Short query", directory=Path(temporary))

    def test_exact_fifteen_second_upload_is_ready_for_separation(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("short.wav", audio_bytes(15), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))

        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, 15)
        self.assertEqual(upload.clip_seconds, 15)
        self.assertIsNotNone(upload.clip_bytes)
        self.assertTrue(any(button.label.startswith("Separate into") for button in app.button))
        self.assertFalse(any(button.label.startswith("Save this") for button in app.button))
        self.assertFalse(app.checkbox[0].disabled)

    def test_switching_back_to_full_length_restores_exact_upload(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(30), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))
        app.radio[0].set_value(15).run()
        next(button for button in app.button if button.label == "Save this 15-second crop").click().run()
        self.assertEqual(upload.clip_seconds, 15)

        app.radio[0].set_value(30).run()
        self.assertFalse(app.exception)
        self.assertEqual(upload.clip_seconds, 30)
        with sf.SoundFile(BytesIO(upload.clip_bytes)) as clip:
            self.assertEqual(clip.frames, 30 * SAMPLE_RATE)
        self.assertFalse(any(button.label.startswith("Save this") for button in app.button))
        self.assertFalse(app.checkbox[0].disabled)
        self.assertIn("0:30", [caption.value for caption in app.caption])

    def test_thirty_seconds_or_less_appears_in_library_on_upload(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value(
            [
                ("ready.mp3", audio_bytes(30, format="MP3"), "audio/mpeg"),
                ("short.wav", audio_bytes(29), "audio/wav"),
                ("brief.wav", audio_bytes(8), "audio/wav"),
            ]
        ).run()

        self.assertFalse(app.exception)
        uploads = {upload.name: upload for upload in app.session_state["audio_uploads"].values()}
        self.assertEqual(len(uploads), 3)
        for name, seconds in (("ready.mp3", 30), ("short.wav", 29), ("brief.wav", 8)):
            with sf.SoundFile(BytesIO(uploads[name].clip_bytes)) as clip:
                self.assertEqual(clip.frames, seconds * SAMPLE_RATE)
        self.assertEqual({button.label for button in app.button if button.key.startswith("choose_audio_")},
                         {"ready", "short", "brief"})
        self.assertFalse(any(button.label.startswith("Save this") for button in app.button))

    def test_multiple_long_uploads_can_be_cropped_independently(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].set_value([
            ("first.wav", audio_bytes(31), "audio/wav"),
            ("second.wav", audio_bytes(32), "audio/wav"),
        ]).run()
        next(button for button in app.button if button.label == "Crop first").click().run()
        next(button for button in app.button if button.label == "Save this 30-second crop").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([button.label for button in app.button if button.key.startswith("choose_audio_")],
                         ["first"])
        self.assertTrue(any(button.label == "Crop second" for button in app.button))

    def test_invalid_and_short_audio_cannot_be_cropped(self) -> None:
        with self.assertRaises(AudioUploadError):
            inspect_audio("broken.mp3", b"not audio")
        short = inspect_audio("short.wav", audio_bytes(29))
        with self.assertRaises(AudioUploadError):
            crop_audio(short, 0)

    def test_preview_just_under_30_seconds_is_accepted(self) -> None:
        output = BytesIO()
        sf.write(output, np.zeros(30 * SAMPLE_RATE - 200), SAMPLE_RATE, format="WAV")
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("preview.wav", output.getvalue(), "audio/wav").run()

        self.assertFalse(app.exception)
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertIsNotNone(upload.clip_bytes)
        self.assertTrue(any(button.label.startswith("Separate into") for button in app.button))
        self.assertFalse(any(button.label.startswith("Save this") for button in app.button))

    def test_upload_just_over_30_seconds_stays_outside_library_until_cropped(self) -> None:
        output = BytesIO()
        sf.write(output, np.zeros(30 * SAMPLE_RATE + 200), SAMPLE_RATE, format="WAV")
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("over-limit.wav", output.getvalue(), "audio/wav").run()

        self.assertFalse(any(button.key.startswith("choose_audio_") for button in app.button))
        next(button for button in app.button if button.label == "Save this 30-second crop").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(button.key.startswith("choose_audio_") for button in app.button))
        upload = next(iter(app.session_state["audio_uploads"].values()))
        with sf.SoundFile(BytesIO(upload.clip_bytes)) as clip:
            self.assertEqual(clip.frames, 30 * SAMPLE_RATE)

    def test_model_selector_changes_available_separation(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(30), "audio/wav").run()

        model = next(field for field in app.selectbox if field.label == "Demucs model")
        self.assertEqual(model.value, "htdemucs_6s")
        model.set_value("htdemucs").run()

        self.assertFalse(app.exception)
        self.assertTrue(any(button.label == "Separate into 4 stems" for button in app.button))

    def test_separation_saves_search_entry_only_when_checked_and_clicked(self) -> None:
        names = stem_names("htdemucs_6s")
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 30 * SAMPLE_RATE), 0.1, np.float32) for name in names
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
                  patch("dp3.app.save_and_index_upload", save)):
                app = AppTest.from_string("from dp3.app import main\nmain()").run()
                app.get("file_uploader")[0].upload("song.wav", audio_bytes(30), "audio/wav").run()
                app.selectbox[0].set_value("htdemucs_6s").run()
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
                self.assertFalse(app.error)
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
                self.assertFalse(app.error)
                self.assertTrue(any("already saved" in element.value for element in app.success))
                self.assertEqual(set(catalog_snippets(root)), {snippet.id})
                self.assertEqual(catalog_snippets(root)[snippet.id][0].artist, "Tiny Jay")
                audio = saved.audio_file.read_bytes()
                next(button for button in app.button if button.label == "Correct saved artist to Tiny Jag").click().run()
                self.assertFalse(app.error)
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
                self.assertEqual(restarted.selectbox[0].value, "htdemucs_6s")
                self.assertTrue(any(button.label == "Guitar" for button in restarted.button))
                separator.separate_array.assert_called_once()

    def test_restarted_sidebar_loads_cached_four_stem_separation(self) -> None:
        separator = Mock(sample_rate=SAMPLE_RATE)
        separator.separate_array.return_value = ({
            name: np.full((1, 30 * SAMPLE_RATE), 0.1, np.float32) for name in stem_names("htdemucs")
        }, 0.0)
        script = "from dp3.app import main\nmain()"
        with (patch("dp3.app.get_separator", return_value=separator),
              patch("dp3.app.load_or_separate", partial(load_or_separate, data_root=self.data_root))):
            app = AppTest.from_string(script).run()
            app.get("file_uploader")[0].upload("cached.wav", audio_bytes(30), "audio/wav").run()
            app.selectbox[0].set_value("htdemucs").run()
            next(button for button in app.button if button.label == "Separate into 4 stems").click().run()
            self.assertEqual(catalog_snippets(self.data_root), {})

            restarted = AppTest.from_string(script).run()
            next(button for button in restarted.button if button.label == "cached").click().run()
            self.assertFalse(restarted.exception)
            self.assertTrue(any(button.label == "Vocals" for button in restarted.button))
            self.assertTrue(next(button for button in restarted.button
                                 if button.label == "Separate into 4 stems").disabled)
            separator.separate_array.assert_called_once()

    def test_edited_save_title_updates_library_label(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("original.wav", audio_bytes(30), "audio/wav").run()

        title = next(field for field in app.text_input if field.label == "Title for saved audio")
        title.set_value("My Library Title").run()

        self.assertFalse(app.exception)
        self.assertTrue(any(button.label == "My Library Title" for button in app.button))
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.name, "original.wav")

    def test_artist_field_updates_song_and_secondary_headings(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("original.wav", audio_bytes(30), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertTrue(any("<h2 class=\"artist-heading\">Unknown Artist</h2>" in item.value
                            for item in app.get("html")))

        artist = next(field for field in app.text_input if field.label == "Artist for saved audio")
        artist.set_value("  My Artist  ").run()
        self.assertFalse(app.exception)
        self.assertEqual(upload.artist, "My Artist")
        html = [item.value for item in app.get("html")]
        self.assertTrue(any("library-artist\">My Artist</h3>" in item for item in html))
        self.assertTrue(any("<h2 class=\"artist-heading\">My Artist</h2>" in item
                            for item in html))

        next(field for field in app.text_input
             if field.label == "Artist for saved audio").set_value(" ").run()
        self.assertIsNone(upload.artist)
        self.assertTrue(any("Unknown Artist" in item.value for item in app.get("html")))

    def test_filename_artist_populates_save_fields_and_display(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload(
            "Boy Afraid (Saro).wav", audio_bytes(30), "audio/wav").run()
        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.title, "Boy Afraid")
        self.assertEqual(upload.artist, "Saro")
        self.assertTrue(any(button.label == "Boy Afraid" for button in app.button))
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Title for saved audio"), "Boy Afraid")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Artist for saved audio"), "Saro")

    def test_edited_title_removes_artist_credit(self) -> None:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.get("file_uploader")[0].upload("song.wav", audio_bytes(30), "audio/wav").run()
        next(field for field in app.text_input
             if field.label == "Title for saved audio").set_value("Song (Singer)").run()

        upload = next(iter(app.session_state["audio_uploads"].values()))
        self.assertEqual(upload.title, "Song")
        self.assertEqual(upload.artist, "Singer")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Title for saved audio"), "Song")
        self.assertEqual(next(field.value for field in app.text_input
                              if field.label == "Artist for saved audio"), "Singer")


if __name__ == "__main__":
    unittest.main()
