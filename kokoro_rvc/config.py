from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    return float(value)


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    return int(value)


@dataclass(frozen=True)
class Settings:
    kokoro_model: Path
    kokoro_voices: Path
    kokoro_python: Path | None
    rvc_model: Path
    rvc_index: Path | None
    default_voice: str = "am_eric"
    default_lang: str = "en-us"
    default_speed: float = 1.0
    default_pitch: float = 0.0
    default_f0_method: str = "rmvpe"
    default_index_rate: float = 0.75
    default_protect: float = 0.33
    host: str = "127.0.0.1"
    port: int = 7862
    api_key: str | None = None
    username: str | None = None
    password: str | None = None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            kokoro_model=Path(_env("KOKORO_RVC_KOKORO_MODEL", "models/kokoro-v1.0.onnx")),
            kokoro_voices=Path(_env("KOKORO_RVC_KOKORO_VOICES", "models/voices-v1.0.bin")),
            kokoro_python=Path(value) if (value := _env("KOKORO_RVC_KOKORO_PYTHON")) else None,
            rvc_model=Path(_env("KOKORO_RVC_RVC_MODEL", "models/rvc/model.pth")),
            rvc_index=Path(value) if (value := _env("KOKORO_RVC_RVC_INDEX")) else None,
            default_voice=_env("KOKORO_RVC_DEFAULT_VOICE", "am_eric") or "am_eric",
            default_lang=_env("KOKORO_RVC_DEFAULT_LANG", "en-us") or "en-us",
            default_speed=_env_float("KOKORO_RVC_DEFAULT_SPEED", 1.0),
            default_pitch=_env_float("KOKORO_RVC_DEFAULT_PITCH", 0.0),
            default_f0_method=_env("KOKORO_RVC_DEFAULT_F0_METHOD", "rmvpe") or "rmvpe",
            default_index_rate=_env_float("KOKORO_RVC_DEFAULT_INDEX_RATE", 0.75),
            default_protect=_env_float("KOKORO_RVC_DEFAULT_PROTECT", 0.33),
            host=_env("KOKORO_RVC_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("KOKORO_RVC_PORT", 7862),
            api_key=_env("KOKORO_RVC_API_KEY"),
            username=_env("KOKORO_RVC_USERNAME"),
            password=_env("KOKORO_RVC_PASSWORD"),
        )
