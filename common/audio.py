"""Audio loading shared by training, scoring and the notebooks."""
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000  # what Whisper's feature extractor expects


def load_audio(path) -> np.ndarray:
    """A clip as float32 samples at 16 kHz, averaged to mono.

    Other sample rates are refused rather than silently resampled, so a wrong file
    shows up at once instead of as a mysteriously bad score.
    """
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path} is {rate} Hz; convert it to 16 kHz mono WAV first, "
                         "for example: ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav")
    return audio.mean(axis=1)
