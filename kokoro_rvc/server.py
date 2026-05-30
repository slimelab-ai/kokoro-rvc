from __future__ import annotations

import base64
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .pipeline import KokoroRvcPipeline


class TtsRequest(BaseModel):
    text: str
    voice: str | None = None
    lang: str | None = None
    speed: float | None = Field(default=None, gt=0.1, le=3.0)
    pitch: float | None = None
    f0_method: str | None = None
    index_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    protect: float | None = Field(default=None, ge=0.0, le=1.0)
    format: str = "wav"

    # Accepted and ignored for compatibility with simple VoxCPM-style clients.
    cfg_value: float | None = None
    inference_timesteps: int | None = None
    seed: int | None = None


class TtsResponse(BaseModel):
    audio: str
    format: str = "wav"
    sample_rate: int
    duration: float
    timings: dict[str, float]
    model: str = "kokoro-rvc"


def _basic_auth_value(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def check_auth(
    settings: Settings,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if settings.api_key:
        expected = f"Bearer {settings.api_key}"
        if not authorization or not secrets.compare_digest(authorization, expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")
    elif settings.username and settings.password:
        expected = _basic_auth_value(settings.username, settings.password)
        if not authorization or not secrets.compare_digest(authorization, expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    pipeline = KokoroRvcPipeline(settings)
    app = FastAPI(title="kokoro-rvc", version=__version__)

    def auth_dependency(authorization: Annotated[str | None, Header()] = None) -> None:
        check_auth(settings, authorization)

    @app.on_event("startup")
    def _startup() -> None:
        pipeline.load()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"ok": "true", "version": __version__}

    @app.get("/voices")
    def voices(_auth: None = Depends(auth_dependency)) -> dict[str, list[str]]:
        return {"voices": pipeline.voices()}

    @app.post("/tts", response_model=TtsResponse)
    async def tts(
        body: TtsRequest,
        request: Request,
        _auth: None = Depends(auth_dependency),
    ) -> TtsResponse:
        if body.format.lower() != "wav":
            raise HTTPException(status_code=400, detail="only wav output is currently supported")
        try:
            result = pipeline.synthesize(
                body.text,
                voice=body.voice,
                lang=body.lang,
                speed=body.speed,
                pitch=body.pitch,
                f0_method=body.f0_method,
                index_rate=body.index_rate,
                protect=body.protect,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        request.app.state.last_timings = result.timings
        return TtsResponse(
            audio=base64.b64encode(result.audio).decode("ascii"),
            sample_rate=result.sample_rate,
            duration=result.duration,
            timings=result.timings,
        )

    return app


app = create_app()
