"""Extract search descriptors and the listening study's Chroma/MFCC baseline."""

import librosa
import numpy as np

from dp3 import config
from .melody import MelodyExtractor
from .rhythm import RhythmExtractor


def load_mono(path) -> np.ndarray:
    """
    Load any audio file as mono at the analysis sample rate.
    Feature extraction doesn't need the same specs as the Demucs model;
    a smaller sample rate and mono audio makes the process faster.
    """

    y, _ = librosa.load(str(path), sr=config.ANALYSIS_SR, mono=True)
    return y


def to_analysis(audio: np.ndarray, sr: int) -> np.ndarray:
    """Convert in-memory audio shaped (channels, samples) at sr to mono at the analysis rate."""

    return librosa.resample(librosa.to_mono(audio), orig_sr=sr, target_sr=config.ANALYSIS_SR)

def pool(beat_matrix: np.ndarray) -> np.ndarray:
    """Pool each feature across frames or beats into its mean and standard deviation."""

    # Keep typical values and variation. Pooling discards frame or beat order.
    return np.concatenate([beat_matrix.mean(axis=1), beat_matrix.std(axis=1)]).astype(np.float32)

class TimbreExtractor:
    """
    Describes the timbre of a mono stem as one fixed-size vector.

    Frame-level spectral features are computed over the whole stem, quiet
    frames are dropped, and each feature is summarised by its mean and std.
    """

    def __init__(self, active_range_db: float = config.TIMBRE_ACTIVE_RANGE_DB):
        self.active_range_db = active_range_db

    def extract(self, stem: np.ndarray) -> np.ndarray:
        """Return the pooled timbre vector (mean and std of every feature)."""

        features = self._frame_features(stem)
        # Summarize only active frames. The 49 feature rows yield 49 means
        # followed by 49 standard deviations.
        return pool(features[:, self._active_frames(stem)])

    @staticmethod
    def _frame_features(stem: np.ndarray) -> np.ndarray:
        """Frame-level features, shaped (n_features, n_frames)."""

        sr, hop = config.ANALYSIS_SR, config.HOP
        spectrum = np.abs(librosa.stft(stem, hop_length=hop))
        # Keep the 19 coefficients that describe the spectral envelope.
        # Coefficient zero mostly represents overall level.
        mfcc = librosa.feature.mfcc(y=stem, sr=sr, hop_length=hop, n_mfcc=config.N_MFCC)[1:]

        return np.vstack([
            mfcc,                                                    # spectral envelope
            librosa.feature.delta(mfcc),                             # how the envelope changes
            librosa.feature.spectral_contrast(S=spectrum, sr=sr),    # peaks vs valleys per band
            librosa.feature.spectral_centroid(S=spectrum, sr=sr),    # brightness
            librosa.feature.spectral_rolloff(S=spectrum, sr=sr),     # high-frequency extent
            librosa.feature.spectral_flatness(S=spectrum),           # noisy vs tonal
            # Spectral flux describes how strongly the spectrum changes.
            # Pooling retains its typical strength and variation.
            librosa.onset.onset_strength(y=stem, sr=sr, hop_length=config.HOP)[np.newaxis, :],
        ])

    def _active_frames(self, stem: np.ndarray) -> np.ndarray:
        """Boolean mask of frames within active_range_db of the stem's loudest frame."""

        rms = librosa.feature.rms(y=stem, hop_length=config.HOP)[0]
        level_db = 20 * np.log10(rms + 1e-12)
        # Use the stem's own peak frame as the reference for quiet frames.
        return level_db >= level_db.max() - self.active_range_db

class FeatureExtractor:
    """
    Beat tracking on the full audio mix, plus beat-synchronous features per stem.
    """

    def __init__(self, silence_db: float = config.SILENCE_DB, min_beats: int = config.MIN_BEATS):
        self.silence_db = silence_db
        self.min_beats = min_beats
        self.extractors = {
            config.TIMBRE: TimbreExtractor(), config.RHYTHM: RhythmExtractor(),
            config.MELODY: MelodyExtractor(),
        }

    def track_beats(self, mix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Track the mix pulse, checking fast grids for recurring subdivisions."""
        sr, hop = config.ANALYSIS_SR, config.HOP
        # A broadband mean retains accents confined to a few frequency bands.
        onset = librosa.onset.onset_strength(y=mix, sr=sr, hop_length=hop, aggregate=np.mean)
        tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop)
        tempo = float(np.atleast_1d(tempo)[0])
        if tempo >= 140 and len(frames) >= 2 * max(self.min_beats, 6):
            tempo, frames = self._check_subdivisions(onset, tempo, frames)
        return self._beat_result(tempo, frames)

    def _check_subdivisions(self, onset: np.ndarray, tempo: float,
                            frames: np.ndarray) -> tuple[float, np.ndarray]:
        """Keep the slower phase only when accent and periodicity evidence agree.

        Compare related pulse periods in the onset envelope as in Tzanetakis's
        CSC475 Rhythm Analysis slides (tempo estimation and beat tracking).
        """
        sampling_rate = config.ANALYSIS_SR / config.HOP
        period = float(np.median(np.diff(frames)))
        radius = max(1, round(0.10 * period))
        nearby = frames[:, None] + np.arange(-radius, radius + 1)
        strengths = onset[np.clip(nearby, 0, len(onset) - 1)].max(axis=1)
        centered = onset - onset.mean()
        ac = librosa.autocorrelate(centered, max_size=round(3 * period) + radius + 1)
        if ac[0] <= 0:
            return tempo, frames

        def recurrence(beats: int) -> float:
            lag = round(period * beats)
            return float(ac[max(1, lag - radius):lag + radius + 1].max() / ac[0])

        fast_recurrence = recurrence(1)
        best_evidence = 0.0
        best_frames = frames
        for subdivisions in (2, 3):
            # Avoid interpreting a recurring bar accent as a slow beat.
            if tempo / subdivisions < 65 or len(frames) // subdivisions < max(self.min_beats, 6):
                continue
            groups = strengths[:len(frames) // subdivisions * subdivisions].reshape(-1, subdivisions)
            phase_strength = groups.mean(axis=0)
            phase = int(phase_strength.argmax())
            other = np.delete(phase_strength, phase).max()
            support = np.mean(groups[:, phase] > np.delete(groups, phase, axis=1).max(axis=1))
            slow_recurrence = recurrence(subdivisions)
            if (support >= 0.70 and phase_strength[phase] >= 1.25 * other
                    and slow_recurrence >= max(0.20, fast_recurrence + 0.025)):
                evidence = slow_recurrence - fast_recurrence
                if evidence > best_evidence:
                    best_evidence, best_frames = evidence, frames[phase::subdivisions]
        if best_evidence == 0:
            return tempo, frames
        return float(60 * sampling_rate / np.median(np.diff(best_frames))), best_frames

    def track_legacy_beats(self, mix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Keep the original beat grid for fixed-preview features and the pilot."""
        tempo, frames = librosa.beat.beat_track(y=mix, sr=config.ANALYSIS_SR, hop_length=config.HOP)
        return self._beat_result(float(np.atleast_1d(tempo)[0]), frames)

    def _beat_result(self, tempo: float, frames: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        frames = np.asarray(frames)
        if len(frames) < self.min_beats:
            raise ValueError(f"only {len(frames)} beats found (min {self.min_beats})")
        times = librosa.frames_to_time(frames, sr=config.ANALYSIS_SR, hop_length=config.HOP)
        return tempo, frames, times

    def stem_vectors(self, audio: np.ndarray, context, facets: tuple[str, ...]) -> dict:
        return {
            facet: self.extractors[facet].extract(audio, context)
            if facet == config.RHYTHM else self.extractors[facet].extract(audio)
            for facet in facets
        }

    def _analyze_stems(self, mix: np.ndarray, stems: dict[str, np.ndarray], context):
        # Check the whole-window stem level relative to the original mix.
        mix_rms = self._rms(mix) + 1e-12
        for name, audio in stems.items():
            level = float(20 * np.log10(self._rms(audio) / mix_rms + 1e-12))
            vectors = (None if level < self.silence_db else
                       self.stem_vectors(audio, context, config.facets_for(name)))
            yield name, level, vectors

    def analyze_search_window(self, mix: np.ndarray, stems: dict[str, np.ndarray]) -> dict:
        """Compute the stem descriptors shared by the window index and Features queries."""
        # Use one shared beat grid for every stem. An empty grid still permits
        # rhythm periodicity, timbre, and melody extraction.
        try:
            tempo, _, times = self.track_beats(mix)
        except ValueError:
            tempo, times = 0.0, np.empty(0)
        context = self.extractors[config.RHYTHM].context(mix, times, tempo)
        results = {}
        # Keep a row for quiet stems by filling their descriptors with zeros.
        for name, _, vectors in self._analyze_stems(mix, stems, context):
            results[name] = vectors if vectors is not None else {
                facet: np.zeros(config.FACET_DIMENSIONS[facet], dtype=np.float32)
                for facet in config.facets_for(name)
            }
        return results

    def analyze(self, mix: np.ndarray, stems: dict[str, np.ndarray]) -> dict:
        """Analyze a whole clip using the fixed-preview beat grid."""
        if not stems:
            raise ValueError("no stems to analyze")

        tempo, frames, times = self.track_legacy_beats(mix)
        context = self.extractors[config.RHYTHM].context(mix, times, tempo)
        results = {}
        for name, level, vectors in self._analyze_stems(mix, stems, context):
            results[name] = {"status": "silent" if vectors is None else "ok",
                             "rms_db": level, **(vectors or {})}

        return {"tempo": tempo, "beat_times": times, "n_beats": len(frames),
                "meter_beats": context.meter_beats, "meter_confidence": context.meter_confidence,
                "stems": results}

    @staticmethod
    def chroma_beats(stem: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
        """
        Beat-synchronous chroma, shaped (12, n). Uses the median per beat
        (control for outliers).

        Averages the feature between consecutive beats, so we get one
        feature column per beat.

        librosa.util.sync pads the boundaries with the start and end of the
        audio, so n = n_beats + 1 and the material before the first / after the
        last beat is kept.
        """

        chroma = librosa.feature.chroma_cqt(y=stem, sr=config.ANALYSIS_SR, hop_length=config.HOP)
        return librosa.util.sync(chroma, beat_frames, aggregate=np.median)

    @staticmethod
    def mfcc_beats(stem: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
        """
        Beat-synchronous MFCC without the 0th coefficient, shaped (N_MFCC - 1, n).
        Uses the mean per beat.

        Averages the feature between consecutive beats, so we get one
        feature column per beat.

        librosa.util.sync pads the boundaries with the start and end of the
        audio, so n = n_beats + 1 and the material before the first / after the
        last beat is kept.
        """

        mfcc = librosa.feature.mfcc(y=stem, sr=config.ANALYSIS_SR, hop_length=config.HOP,
                                    n_mfcc=config.N_MFCC)[1:]
        return librosa.util.sync(mfcc, beat_frames, aggregate=np.mean)

    @staticmethod
    def _rms(y: np.ndarray) -> float:
        """Measures the average loudness of a signal."""
        return float(np.sqrt(np.mean(y ** 2)))

