
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model

from dp3 import config

class StemSeparator:
    """Separate audio into four stems with pretrained Demucs."""

    def __init__(self):
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.model = get_model(config.SEPARATION_MODEL).to(self.device).eval()
        self.sample_rate = self.model.samplerate

    def separate(self, path: str) -> tuple:
        """Separates one audio file into stems. Returns (stems, residual)."""

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return self.separate_array(data.T, sr)

    def separate_array(self, audio: np.ndarray, sr: int) -> tuple:
        """Separate in-memory audio shaped (channels, samples) at sample rate sr.

        Returns (stems, residual): stems maps name -> Numpy array (channels, samples)
        at self.sample_rate, and residual is the relative reconstruction error
        (0 if the stems sum exactly to the mix).
        """

        # Match the model's sample rate and channel count.
        mix = convert_audio(torch.from_numpy(audio), sr, self.sample_rate, self.model.audio_channels)

        # Average the channels at each sample to get a mono reference for the
        # statistics. Sharing one offset and scale preserves the stereo balance.
        ref = mix.mean(0)
        scale = ref.std()
        # A nearly flat reference makes division unstable. Carry the mix in
        # "other" and return silence for the remaining stems.
        if not torch.isfinite(scale) or scale <= 1e-8:
            stems = {name: np.zeros(tuple(mix.shape), dtype=np.float32) for name in self.model.sources}
            stems["other"] = mix.numpy()
            return stems, 0.0
        normalized = (mix - ref.mean()) / scale

        # Add a batch dimension for one stereo mix. Demucs can process long
        # input in internal chunks and returns stems on the input timeline.
        with torch.inference_mode():
            sources = apply_model(self.model, normalized[None], device=self.device, split=True, progress=False)[0] # [0] drops the batch dimension

        # Restore the original signal level.
        sources = sources.cpu() * scale + ref.mean()

        # Measure how closely the stems sum to the mix, relative to mix magnitude.
        # This measures reconstruction of the mix as a whole.
        residual = ((sources.sum(0) - mix).norm() / mix.norm()).item()

        sources = self._prevent_clipping(sources).numpy()
        return dict(zip(self.model.sources, sources)), residual

    @staticmethod
    def _prevent_clipping(sources: torch.Tensor) -> torch.Tensor:
        """Scales everything down slightly if any sample exceeds the maximum level (1.0) to prevent distortions."""

        peak = sources.abs().max()
        # Apply the same gain to every stem to preserve their relative levels.
        return sources / (1.01 * peak) if peak > 1 else sources



