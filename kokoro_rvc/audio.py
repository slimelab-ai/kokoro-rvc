from __future__ import annotations

from io import BytesIO

import numpy as np
import soundfile as sf


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2 and data.shape[0] == 1:
        data = data[0]
    buf = BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def duration_seconds(audio: np.ndarray, sample_rate: int) -> float:
    data = np.asarray(audio)
    if data.ndim == 2:
        samples = data.shape[-1] if data.shape[0] <= data.shape[1] else data.shape[0]
    else:
        samples = data.shape[0]
    return samples / float(sample_rate)
