"""Compare short, transposition-invariant sequences of detected pitch intervals."""

from itertools import groupby

import librosa
import numpy as np
from scipy.ndimage import median_filter

from dp3 import config


class MelodyExtractor:
    """Extract ordered interval patterns from a reliable predominant pitch."""

    def extract(self, stem: np.ndarray) -> np.ndarray:
        patterns = np.zeros(config.MELODY_DIM, dtype=np.float32)
        sample_rate, frame_length, hop = 11025, 1024, 256
        if len(stem) < config.ANALYSIS_SR // 2 or not np.any(stem):
            return patterns
        audio = librosa.resample(stem, orig_sr=config.ANALYSIS_SR, target_sr=sample_rate)
        # Estimate one predominant pitch about every 23 ms.
        pitch = librosa.yin(audio, fmin=35, fmax=1600, sr=sample_rate,
                            frame_length=frame_length, hop_length=hop)
        frames = librosa.util.frame(np.pad(audio, frame_length // 2),
                                    frame_length=frame_length, hop_length=hop).T
        # Compare each frame with itself shifted by the estimated period.
        # Keep estimates supported by waveform repetition and enough energy.
        period = np.rint(sample_rate / pitch).astype(int)
        region = np.arange(256, 640)
        original = frames[:, region]
        shifted = np.take_along_axis(frames, region + period[:, None], axis=1)
        original -= original.mean(axis=1, keepdims=True)
        shifted -= shifted.mean(axis=1, keepdims=True)
        energy = np.linalg.norm(original, axis=1)
        similarity = np.sum(original * shifted, axis=1) / (
            energy * np.linalg.norm(shifted, axis=1) + 1e-12
        )
        voiced = (similarity >= 0.78) & (energy >= 0.06 * energy.max()) & (energy > 1e-5)
        # Represent reliable pitches as whole semitones on the MIDI scale.
        midi = np.rint(median_filter(librosa.hz_to_midi(pitch), size=3))
        notes = np.where(voiced, midi, -1).astype(int)

        phrases = [[]]
        first, last_note_end = 0, 0
        for note, run in groupby(notes):
            length = sum(1 for _ in run)
            # Require three stable frames and split phrases at long gaps.
            if note >= 0 and length >= 3:
                gap = first - last_note_end
                if gap > 24 and phrases[-1]:
                    phrases.append([])
                phrase = phrases[-1]
                if not phrase or note != phrase[-1] or gap > 3:
                    phrase.append(note)
                last_note_end = first + length
            first += length

        # Require four notes and two distinct pitches. Successive semitone
        # differences let a phrase match across keys, such as (+2, +2, +3)
        # for both C-D-E-G and G-A-B-D.
        intervals = [np.diff(phrase) for phrase in phrases
                     if len(phrase) >= 4 and len(set(phrase)) >= 2]
        width = config.MELODY_PATTERNS_PER_LENGTH
        for block, length in enumerate(config.MELODY_PATTERN_LENGTHS):
            tokens = []
            for changes in intervals:
                if len(changes) < length:
                    continue
                windows = np.lib.stride_tricks.sliding_window_view(changes, length)
                windows = windows[(np.abs(windows) <= 18).all(axis=1)]
                # Base-37 digits encode signed semitone intervals in order.
                tokens.extend((windows + 18) @ (37 ** np.arange(length - 1, -1, -1)) + 1)
            if len(tokens) > width:
                tokens = np.asarray(tokens)[np.linspace(0, len(tokens) - 1, width, dtype=int)]
            # Store distinct IDs in each length's 128-slot block. Zero marks
            # unused space. Order is preserved within each pattern ID.
            unique = np.unique(tokens)
            patterns[block * width:block * width + len(unique)] = unique
        return patterns


def melody_scores(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Weighted Dice overlap on ordered patterns, or NaN when pitch is unavailable."""
    weights = (0.5, 1.0, 1.5)  # Longer sequences give more specific matches.
    totals = np.zeros(len(candidates))
    available = np.zeros(len(candidates))
    for weight, requested, values in zip(weights, np.split(query, len(weights)),
                                         np.split(candidates, len(weights), axis=1)):
        requested = requested[requested > 0]
        if not len(requested):
            continue
        counts = np.count_nonzero(values, axis=1)
        # Sorted distinct query tokens make membership checks scale with the
        # size of the index, without comparing every pair of note sequences.
        slots = np.searchsorted(requested, values).clip(max=len(requested) - 1)
        shared = np.count_nonzero(requested[slots] == values, axis=1)
        totals += weight * (2 * shared / (len(requested) + counts))
        available += weight * (counts > 0)
    return np.divide(totals, available, out=np.full_like(totals, np.nan), where=available > 0)
