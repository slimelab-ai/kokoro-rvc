from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import duration_seconds, wav_bytes
from .config import Settings

MIN_RVC_INPUT_SECONDS = 3.25


@dataclass(frozen=True)
class SynthesisResult:
    audio: bytes
    sample_rate: int
    duration: float
    timings: dict[str, float]


def patch_torch_load() -> None:
    import torch

    if getattr(torch.load, "_kokoro_rvc_compat", False):
        return

    original_load = torch.load

    def compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    compat_load._kokoro_rvc_compat = True
    torch.load = compat_load


def import_inferrvc():
    patch_torch_load()
    sys.argv = [sys.argv[0]]
    from inferrvc import RVC

    return RVC


class KokoroRvcPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._kokoro = None
        self._kokoro_process: subprocess.Popen[str] | None = None
        self._voices: list[str] = []
        self._rvc = None
        self._rvc_cls = None

    def load(self) -> None:
        self._ensure_kokoro()
        _ = self.rvc

    def _ensure_kokoro(self) -> None:
        if self.settings.kokoro_python:
            self._ensure_kokoro_process()
        else:
            _ = self.kokoro

    @property
    def kokoro(self):
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(
                str(self.settings.kokoro_model),
                str(self.settings.kokoro_voices),
            )
        return self._kokoro

    def _ensure_kokoro_process(self) -> None:
        if self._kokoro_process is not None and self._kokoro_process.poll() is None:
            return

        package_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        env["PYTHONPATH"] = (
            package_root
            if not env.get("PYTHONPATH")
            else f"{package_root}{os.pathsep}{env['PYTHONPATH']}"
        )
        process = subprocess.Popen(
            [str(self.settings.kokoro_python), "-m", "kokoro_rvc.kokoro_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            env=env,
        )
        self._kokoro_process = process
        ready = self._read_worker_json()
        if ready.get("type") != "ready":
            raise RuntimeError(f"kokoro worker failed to start: {ready}")
        self._voices = list(ready.get("voices") or [])

    def _read_worker_json(self) -> dict:
        if self._kokoro_process is None or self._kokoro_process.stdout is None:
            raise RuntimeError("kokoro worker is not running")
        line = self._kokoro_process.stdout.readline()
        if not line:
            code = self._kokoro_process.poll()
            raise RuntimeError(f"kokoro worker stopped unexpectedly (exit={code})")
        payload = json.loads(line)
        if payload.get("type") == "error":
            raise RuntimeError(f"kokoro worker error: {payload.get('error')}")
        return payload

    def _run_kokoro(
        self,
        text: str,
        *,
        voice: str,
        lang: str,
        speed: float,
    ) -> tuple[bytes, int, float, dict[str, float]]:
        if self.settings.kokoro_python:
            self._ensure_kokoro_process()
            assert self._kokoro_process is not None
            assert self._kokoro_process.stdin is not None
            request = {"text": text, "voice": voice, "lang": lang, "speed": speed}
            self._kokoro_process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self._kokoro_process.stdin.flush()
            response = self._read_worker_json()
            if response.get("type") != "result":
                raise RuntimeError(f"unexpected kokoro worker response: {response}")
            return (
                base64.b64decode(response["audio"]),
                int(response["sample_rate"]),
                float(response["duration"]),
                dict(response.get("timings") or {}),
            )

        t0 = time.perf_counter()
        base_audio, base_sr = self.kokoro.create(text, voice, speed=speed, lang=lang)
        t1 = time.perf_counter()
        return (
            wav_bytes(base_audio, base_sr),
            int(base_sr),
            duration_seconds(base_audio, int(base_sr)),
            {"kokoro": t1 - t0},
        )

    def _pad_short_base_wav(self, wav_data: bytes, duration: float) -> tuple[bytes, float | None]:
        if duration >= MIN_RVC_INPUT_SECONDS:
            return wav_data, None
        audio, sample_rate = sf.read(BytesIO(wav_data), dtype="float32", always_2d=False)
        target_samples = int(MIN_RVC_INPUT_SECONDS * sample_rate)
        current_samples = audio.shape[0]
        if current_samples >= target_samples:
            return wav_data, None
        pad_shape = (target_samples - current_samples,) if audio.ndim == 1 else (
            target_samples - current_samples,
            audio.shape[1],
        )
        padded = np.concatenate([audio, np.zeros(pad_shape, dtype=np.float32)], axis=0)
        return wav_bytes(padded, int(sample_rate)), duration

    @property
    def rvc(self):
        if self._rvc is None:
            RVC = import_inferrvc()
            self._rvc_cls = RVC
            self._rvc = RVC(
                str(self.settings.rvc_model),
                str(self.settings.rvc_index) if self.settings.rvc_index else None,
            )
            self._rvc.outputfreq = None
        return self._rvc

    def voices(self) -> list[str]:
        if self.settings.kokoro_python:
            self._ensure_kokoro_process()
            return list(self._voices)
        get_voices = getattr(self.kokoro, "get_voices", None)
        return list(get_voices()) if callable(get_voices) else []

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        lang: str | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        f0_method: str | None = None,
        index_rate: float | None = None,
        protect: float | None = None,
    ) -> SynthesisResult:
        clean = text.strip()
        if not clean:
            raise ValueError("text is required")

        voice = voice or self.settings.default_voice
        lang = lang or self.settings.default_lang
        speed = self.settings.default_speed if speed is None else speed
        pitch = self.settings.default_pitch if pitch is None else pitch
        f0_method = f0_method or self.settings.default_f0_method
        index_rate = self.settings.default_index_rate if index_rate is None else index_rate
        protect = self.settings.default_protect if protect is None else protect

        t0 = time.perf_counter()
        base_wav, _base_sr, base_duration, kokoro_timings = self._run_kokoro(
            clean,
            voice=voice,
            lang=lang,
            speed=speed,
        )
        base_wav, trim_to_seconds = self._pad_short_base_wav(base_wav, base_duration)
        t1 = time.perf_counter()

        with tempfile.NamedTemporaryFile(suffix=".wav") as base_file:
            base_file.write(base_wav)
            base_file.flush()
            converted = self.rvc.run(
                base_file.name,
                f0_up_key=pitch,
                f0_method=f0_method,
                index_rate=index_rate,
                protect=protect,
                output_device="cpu",
                output_volume=self._rvc_cls.NO_CHANGE,
            )

        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        if hasattr(converted, "detach"):
            converted_np = converted.detach().cpu().float().numpy()
        else:
            converted_np = np.asarray(converted, dtype=np.float32)

        sample_rate = int(self.rvc.tgt_sr)
        if trim_to_seconds is not None:
            trim_samples = max(1, int(trim_to_seconds * sample_rate))
            converted_np = converted_np[..., :trim_samples]
        audio = wav_bytes(converted_np, sample_rate)
        t3 = time.perf_counter()

        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            duration=duration_seconds(converted_np, sample_rate),
            timings={
                "kokoro": t1 - t0,
                **kokoro_timings,
                "rvc": t2 - t1,
                "encode": t3 - t2,
                "total": t3 - t0,
            },
        )
