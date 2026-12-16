"""Checks for disk reuse, in-memory caching, and Demucs fallback."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from dp3 import config
from dp3.library.stem_service import load_or_separate, stem_cache_key
from dp3.audio.upload import crop_audio, inspect_audio, whole_clip_audio


SAMPLE_RATE = 8000


def make_upload(name: str = "song.wav"):
    output = BytesIO()
    sf.write(output, np.zeros(30 * SAMPLE_RATE, dtype="float32"), SAMPLE_RATE, format="WAV")
    upload = inspect_audio(name, output.getvalue())
    upload.clip_bytes = whole_clip_audio(upload)
    upload.clip_start_seconds = 0.0
    return upload


def write_stems(folder: Path, *, count: int | None = None) -> None:
    folder.mkdir(parents=True)
    for name in config.STEM_NAMES[:count]:
        sf.write(folder / f"{name}.flac", np.zeros(30 * SAMPLE_RATE), SAMPLE_RATE)


class FakeSeparator:
    sample_rate = SAMPLE_RATE

    def __init__(self, expected_seconds: int = 30):
        self.calls = 0
        self.names = config.STEM_NAMES
        self.expected_seconds = expected_seconds

    def separate_array(self, audio, sample_rate):
        self.calls += 1
        assert sample_rate == SAMPLE_RATE
        assert audio.shape == (1, self.expected_seconds * SAMPLE_RATE)
        return {name: np.zeros_like(audio) for name in self.names}, 0.0


class StemServiceTests(unittest.TestCase):
    def test_fifteen_second_crop_does_not_reuse_full_length_dataset_stems(self) -> None:
        upload = make_upload()
        upload.clip_bytes = crop_audio(upload, 5.0, 15)
        upload.clip_start_seconds = 5.0
        upload.clip_seconds = 15
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "audio" / "previews" / upload.name
            source.parent.mkdir(parents=True)
            source.write_bytes(upload.source_bytes)
            write_stems(root / "stems" / "previews" / "song")
            separator = FakeSeparator(expected_seconds=15)
            stems, origin = load_or_separate(
                upload, {}, lambda: separator, data_root=root,
            )
            self.assertEqual(origin, "Demucs")
            self.assertEqual(separator.calls, 1)
            self.assertTrue(all(sf.info(BytesIO(stem)).frames == 15 * SAMPLE_RATE
                                for stem in stems.values()))

    def test_disk_stems_are_loaded_into_ram_without_model(self) -> None:
        upload = make_upload()
        with TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            source = data_root / "audio" / "previews" / upload.name
            source.parent.mkdir(parents=True)
            source.write_bytes(upload.source_bytes)
            write_stems(data_root / "stems" / "previews" / "song")

            cache = {}
            def no_model():
                self.fail("Demucs should not load for a verified disk cache hit")

            stems, origin = load_or_separate(upload, cache, no_model, data_root=data_root)
            self.assertEqual(origin, "disk")
            self.assertEqual(set(stems), set(config.STEM_NAMES))
            self.assertIs(cache[stem_cache_key(upload)], stems)

            cached, origin = load_or_separate(upload, cache, no_model, data_root=data_root)
            self.assertEqual(origin, "memory")
            self.assertIs(cached, stems)

    def test_same_name_with_different_audio_runs_model(self) -> None:
        upload = make_upload()
        with TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            source = data_root / "audio" / "previews" / upload.name
            source.parent.mkdir(parents=True)
            source.write_bytes(upload.source_bytes + b"different")
            write_stems(data_root / "stems" / "previews" / "song")

            separator = FakeSeparator()
            cache = {}
            stems, origin = load_or_separate(upload, cache, lambda: separator, data_root=data_root)
            self.assertEqual(origin, "Demucs")
            self.assertEqual(separator.calls, 1)
            self.assertEqual(set(stems), set(config.STEM_NAMES))
            self.assertTrue(all(sf.info(BytesIO(stem)).frames == 30 * SAMPLE_RATE for stem in stems.values()))

            load_or_separate(upload, cache, lambda: separator, data_root=data_root)
            self.assertEqual(separator.calls, 1)

    def test_incomplete_disk_cache_runs_model(self) -> None:
        upload = make_upload()
        with TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            write_stems(data_root / "stems" / "uploads" / stem_cache_key(upload), count=1)
            separator = FakeSeparator()
            _stems, origin = load_or_separate(upload, {}, lambda: separator, data_root=data_root)
            self.assertEqual(origin, "Demucs")
            self.assertEqual(separator.calls, 1)

    def test_upload_stems_survive_a_new_session(self) -> None:
        upload = make_upload()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            separator = FakeSeparator()
            load_or_separate(upload, {}, lambda: separator, data_root=root)
            stems, origin = load_or_separate(upload, {}, lambda: self.fail("model loaded"),
                                             data_root=root)
            self.assertEqual(origin, "disk")
            self.assertEqual(set(stems), set(config.STEM_NAMES))
            self.assertEqual(separator.calls, 1)


if __name__ == "__main__":
    unittest.main()
