"""Regression checks for ordered pitch and the optional melody score."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from dp3 import config
from dp3.audio.melody import MelodyExtractor, melody_scores
from dp3.query.search import SimilarityIndex


NOTES = (60, 64, 62, 67, 65, 62, 69, 60)
REORDERED = (64, 67, 60, 62, 65, 60, 69, 62)


def tune(notes, seconds):
    time = np.arange(int(0.35 * config.ANALYSIS_SR)) / config.ANALYSIS_SR
    envelope = np.clip(np.minimum(time, time[-1] - time) * 100, 0, 1)
    pitches = 440 * 2 ** ((np.asarray(notes) - 69) / 12)
    motif = np.sin(2 * np.pi * pitches[:, None] * time) * envelope
    return np.resize(motif, seconds * config.ANALYSIS_SR).astype(np.float32)


class MelodyTests(unittest.TestCase):
    def test_transposed_melodies_beat_reordered_notes_at_both_lengths(self):
        extractor = MelodyExtractor()
        for seconds in (15, 30):
            with self.subTest(seconds=seconds):
                query = extractor.extract(tune(NOTES, seconds))
                candidates = np.stack([
                    extractor.extract(tune([note + 5 for note in NOTES], seconds)),
                    extractor.extract(tune(REORDERED, seconds)),
                ])
                scores = melody_scores(query, candidates)
                self.assertGreater(scores[0], 0.9)
                self.assertGreater(scores[0] - scores[1], 0.75)

    def test_noise_and_single_pitch_do_not_supply_a_melody(self):
        extractor = MelodyExtractor()
        noise = np.random.default_rng(37).normal(size=15 * config.ANALYSIS_SR).astype(np.float32)
        self.assertFalse(extractor.extract(noise).any())
        self.assertFalse(extractor.extract(tune((48,), 15)).any())

    def test_search_uses_melody_only_when_both_stems_have_patterns(self):
        extractor = MelodyExtractor()
        query_pitch = extractor.extract(tune(NOTES, 15))
        other_pitch = extractor.extract(tune(REORDERED, 15))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            names = ("wrong_order", "same_order", "no_melody", "different", "other")
            for i, name in enumerate(names):
                rows.append(dict(dataset="previews", track_id=name, stem="other", status="ok", row=i))
                for path in (root / "audio" / "previews" / f"{name}.wav",
                             root / "stems" / "previews" / name / "other.flac"):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            base = np.array([[1, 1], [1, 1], [1, 1], [0, 2], [2, 1]], dtype=np.float32)
            vectors = {"timbre": base, "rhythm": base, "melody": np.stack([
                other_pitch, query_pitch, np.zeros_like(query_pitch), other_pitch, other_pitch,
            ])}
            index = SimilarityIndex(pd.DataFrame(rows), vectors, root)
            baseline_query = {"timbre": np.array([0.8, 0.85]), "rhythm": np.array([0.8, 0.85])}
            baseline = index.search("other", baseline_query, limit=4)
            augmented = index.search("other", {**baseline_query, "melody": query_pitch}, limit=4)
            pitchless = index.search(
                "other", {**baseline_query, "melody": np.zeros_like(query_pitch)}, limit=4
            )
            self.assertEqual(baseline[0].track_id, "wrong_order")
            self.assertEqual(augmented[0].track_id, "same_order")
            self.assertEqual(pitchless, baseline)
            self.assertEqual(
                next(x.similarity for x in augmented if x.track_id == "no_melody"),
                next(x.similarity for x in baseline if x.track_id == "no_melody"),
            )
