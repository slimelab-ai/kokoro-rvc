from __future__ import annotations

import base64
import json
import sys
import time
from dataclasses import dataclass

from .audio import duration_seconds, wav_bytes
from .config import Settings


@dataclass(frozen=True)
class WorkerRequest:
    text: str
    voice: str
    lang: str
    speed: float


def write_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    settings = Settings.from_env()

    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(settings.kokoro_model), str(settings.kokoro_voices))
    get_voices = getattr(kokoro, "get_voices", None)
    write_json(
        {
            "type": "ready",
            "voices": list(get_voices()) if callable(get_voices) else [],
        }
    )

    for line in sys.stdin:
        try:
            payload = json.loads(line)
            request = WorkerRequest(**payload)
            t0 = time.perf_counter()
            audio, sample_rate = kokoro.create(
                request.text,
                request.voice,
                speed=request.speed,
                lang=request.lang,
            )
            t1 = time.perf_counter()
            data = wav_bytes(audio, sample_rate)
            write_json(
                {
                    "type": "result",
                    "audio": base64.b64encode(data).decode("ascii"),
                    "sample_rate": sample_rate,
                    "duration": duration_seconds(audio, sample_rate),
                    "timings": {"kokoro": t1 - t0},
                }
            )
        except Exception as error:
            write_json({"type": "error", "error": str(error)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
