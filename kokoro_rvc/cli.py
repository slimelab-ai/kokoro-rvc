from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from .config import Settings
from .pipeline import KokoroRvcPipeline
from .server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kokoro-rvc")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    synth = sub.add_parser("synthesize", help="write one WAV file")
    synth.add_argument("text")
    synth.add_argument("-o", "--output", required=True)
    synth.add_argument("--json", action="store_true", help="print JSON metadata")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "serve":
        app = create_app(settings)
        uvicorn.run(app, host=args.host or settings.host, port=args.port or settings.port)
        return 0

    if args.command == "synthesize":
        pipeline = KokoroRvcPipeline(settings)
        pipeline.load()
        result = pipeline.synthesize(args.text)
        Path(args.output).write_bytes(result.audio)
        if args.json:
            print(
                json.dumps(
                    {
                        "output": args.output,
                        "sample_rate": result.sample_rate,
                        "duration": result.duration,
                        "timings": result.timings,
                    }
                )
            )
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
