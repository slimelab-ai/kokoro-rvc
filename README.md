# kokoro-rvc

Local text-to-speech service that runs:

```text
text -> Kokoro ONNX TTS -> RVC voice conversion -> WAV
```

It is meant to be a small, local, OpenClaw-compatible speech provider. Model files are not bundled in this repo. Bring your own Kokoro ONNX model/voices and your own RVC `.pth`/`.index` files.

## Why

Kokoro is a decent free/local base TTS. RVC can then convert that base speech into a target voice. Keeping the process resident matters: the first request loads Kokoro, HuBERT, RMVPE, and the RVC model, while warm requests avoid most of that overhead.

## Install

Kokoro currently wants NumPy 2.x, while the common FAISS/RVC stack still wants NumPy 1.x. The reliable setup is two Python environments: one resident Kokoro worker and one RVC/server environment.

Create the RVC/server environment. Install your preferred Torch build first, especially if you want CUDA.

```bash
python3 -m venv .venv-rvc
. .venv-rvc/bin/activate
python -m pip install --upgrade pip

# Example CUDA build; choose the Torch build that fits your machine.
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

python -m pip install -e '.[rvc]'
```

Create the Kokoro worker environment:

```bash
python3 -m venv .venv-kokoro
. .venv-kokoro/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[kokoro]'
```

Download Kokoro model files, for example from the `kokoro-onnx` release assets:

```bash
mkdir -p models/kokoro
curl -L -o models/kokoro/kokoro-v1.0.onnx \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/kokoro/voices-v1.0.bin \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

Put your RVC files somewhere local:

```text
models/rvc/model.pth
models/rvc/model.index
```

Configure paths:

```bash
export KOKORO_RVC_KOKORO_MODEL=$PWD/models/kokoro/kokoro-v1.0.onnx
export KOKORO_RVC_KOKORO_VOICES=$PWD/models/kokoro/voices-v1.0.bin
export KOKORO_RVC_KOKORO_PYTHON=$PWD/.venv-kokoro/bin/python
export KOKORO_RVC_RVC_MODEL=$PWD/models/rvc/model.pth
export KOKORO_RVC_RVC_INDEX=$PWD/models/rvc/model.index
export KOKORO_RVC_DEFAULT_VOICE=am_eric
```

## Run

One-shot CLI:

```bash
. .venv-rvc/bin/activate
kokoro-rvc synthesize "hello from local text to speech" -o out.wav --json
```

HTTP server:

```bash
. .venv-rvc/bin/activate
kokoro-rvc serve --host 127.0.0.1 --port 7862
```

API:

```bash
curl -s http://127.0.0.1:7862/tts \
  -H 'content-type: application/json' \
  -d '{"text":"hello from local text to speech","voice":"am_eric"}' \
  | jq -r .audio | base64 -d > out.wav
```

The `/tts` response is intentionally close to the simple VoxCPM-style contract:

```json
{
  "audio": "<base64 wav>",
  "format": "wav",
  "sample_rate": 40000,
  "duration": 1.23,
  "timings": { "kokoro": 0.2, "rvc": 0.3, "encode": 0.01, "total": 0.51 },
  "model": "kokoro-rvc"
}
```

## OpenClaw plugin

This repo also contains an OpenClaw speech provider plugin. Install it as a local plugin:

```bash
openclaw plugins install -l /path/to/kokoro-rvc
openclaw config set plugins.entries.kokoro-rvc.enabled true
openclaw config set plugins.entries.kokoro-rvc.config.baseUrl http://127.0.0.1:7862
openclaw config set plugins.entries.kokoro-rvc.config.defaultVoice am_eric
```

If you already have a VoxCPM-compatible OpenClaw speech plugin, you can also point it at this server because `/tts` returns `audio`, `sample_rate`, and `duration`.

## Notes

- The repo intentionally does not include any trained voices, samples, private hostnames, credentials, or local paths.
- RVC model licenses and consent requirements depend on the model you use. Check them before publishing generated audio.
- `inferrvc` and `fairseq` currently need a compatibility shim for PyTorch 2.6 checkpoint loading. The service applies that shim internally before importing RVC.
- If your Kokoro and RVC dependencies eventually agree on one NumPy version, you can omit `KOKORO_RVC_KOKORO_PYTHON` and run Kokoro in-process.
