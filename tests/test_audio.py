import wave
from io import BytesIO

import numpy as np

from kokoro_rvc.audio import duration_seconds, wav_bytes


def test_wav_bytes_writes_pcm16_wav():
    audio = np.zeros(24000, dtype=np.float32)
    data = wav_bytes(audio, 24000)
    with wave.open(BytesIO(data), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == 24000


def test_duration_seconds_for_mono():
    audio = np.zeros(40000, dtype=np.float32)
    assert duration_seconds(audio, 40000) == 1.0
