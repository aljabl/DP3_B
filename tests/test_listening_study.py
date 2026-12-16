"""Checks blind trial persistence and playback boundaries."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from dp3.evaluation import listening_study as study


class ListeningStudyTests(unittest.TestCase):
    def test_answers_survive_reload_and_shared_trials_export_all_conditions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            trials = [
                dict(session=1, stem="drums", anchor=("anchor", 5000),
                     a=("match", 0), b=("random", 10000),
                     algorithms=[study.ALGORITHMS[0], study.ALGORITHMS[1]], algorithm_side="A"),
                dict(session=2, stem="bass", anchor=("anchor", 5000),
                     a=("random", 10000), b=("random", 10000),
                     algorithms=[study.ALGORITHMS[2]], algorithm_side="B"),
            ]
            with patch.object(study, "_preview_windows", return_value=([], [], {})), \
                    patch.object(study, "_legacy_index", return_value={}), \
                    patch.object(study, "_build_trials", return_value=trials):
                study.prepare_study(root, workers=1)
            pending, tie = study.read_trials(root)
            self.assertIsNone(pending["choice"])
            self.assertEqual(tie["choice"], "tie")
            study.record_choice(root, pending["id"], "A", "Very sure")
            study.record_choice(root, pending["id"], "B", "Guessing")
            study.prepare_study(root, workers=1)
            saved = study.read_trials(root)
            self.assertEqual(saved[0]["choice"], "A")
            self.assertEqual(saved[0]["confidence"], "Very sure")
            self.assertTrue(saved[0]["recorded_at"])
            exported = list(csv.DictReader(StringIO(study.export_csv(saved))))
            self.assertEqual([row["outcome"] for row in exported], ["win"] * 3 + ["tie"])
            self.assertEqual([row["algorithm"] for row in exported[:3]], list(study.ALGORITHMS))

    def test_playback_uses_middle_ten_seconds_of_selected_window(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = study.stem_path(root, "track", "bass")
            path.parent.mkdir(parents=True)
            sample_rate = 8000
            audio = np.ones(30 * sample_rate, dtype=np.float32) * 0.3
            audio[int(7.5 * sample_rate):int(17.5 * sample_rate)] = 0
            sf.write(path, audio, sample_rate)
            played, rate = sf.read(BytesIO(study.playback(root, "track", "bass", 5000)))
            self.assertEqual(rate, sample_rate)
            self.assertEqual(len(played), 10 * sample_rate)
            self.assertFalse(played.any())
