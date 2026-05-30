const DEFAULT_BASE_URL = "http://127.0.0.1:7862";
const DEFAULT_FORMAT = "wav";
const DEFAULT_TIMEOUT_MS = 120000;

function resolveConfig(raw) {
  return raw || {};
}

function resolveBaseUrl(cfg, ctx) {
  const base = (cfg.baseUrl || DEFAULT_BASE_URL).trim();
  const clean = base.replace(/\/+$/u, "");
  ctx.logger?.debug?.(`kokoro-rvc: using baseUrl=${clean}`);
  return clean;
}

function buildHeaders(cfg) {
  const headers = {};
  if (cfg.apiKey) {
    headers.Authorization = `Bearer ${cfg.apiKey}`;
  } else if (cfg.username && cfg.password) {
    const token = Buffer.from(`${cfg.username}:${cfg.password}`).toString("base64");
    headers.Authorization = `Basic ${token}`;
  }
  return headers;
}

function normalizeFormat(raw) {
  const format = (raw || DEFAULT_FORMAT).toString().trim().toLowerCase();
  return format === "wav" ? "wav" : DEFAULT_FORMAT;
}

function maybeSet(body, key, value) {
  if (value !== undefined && value !== null && value !== "") {
    body[key] = value;
  }
}

function decodeBase64Audio(encoded) {
  if (!encoded || typeof encoded !== "string") {
    throw new Error("Kokoro-RVC response missing base64 audio payload");
  }
  return Buffer.from(encoded, "base64");
}

async function requestTts(ctx, cfg, body, timeoutMs) {
  const baseUrl = resolveBaseUrl(cfg, ctx);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetch(`${baseUrl}/tts`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...buildHeaders(cfg),
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") {
      throw new Error(`Kokoro-RVC request timed out after ${timeoutMs}ms`);
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }

  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`Kokoro-RVC request failed (${response.status}): ${text || response.statusText}`);
  }

  const payload = await response.json();
  const buffer = decodeBase64Audio(payload.audio);
  if (!buffer.length) {
    throw new Error("Kokoro-RVC response contained no audio");
  }
  return { payload, buffer };
}

export function buildKokoroRvcSpeechProvider(ctx) {
  const cfg = resolveConfig(ctx.config);

  return {
    id: "kokoro-rvc",
    label: "Kokoro-RVC",
    isConfigured(_ctx) {
      const baseUrl = (cfg.baseUrl || DEFAULT_BASE_URL).toString().trim();
      return Boolean(baseUrl);
    },
    async synthesize(request) {
      const outputFormat = normalizeFormat(request.format || "wav");
      const body = {
        text: request.text,
        format: outputFormat,
      };

      maybeSet(body, "voice", request.voice || cfg.defaultVoice);
      maybeSet(body, "speed", request.speed ?? cfg.defaultSpeed);
      maybeSet(body, "pitch", request.pitch ?? cfg.defaultPitch);
      maybeSet(body, "index_rate", request.indexRate ?? cfg.defaultIndexRate);
      maybeSet(body, "protect", request.protect ?? cfg.defaultProtect);
      maybeSet(body, "f0_method", request.f0Method ?? cfg.defaultF0Method);

      const timeoutMs = request.timeoutMs ?? cfg.requestTimeoutMs ?? DEFAULT_TIMEOUT_MS;
      const { buffer } = await requestTts(ctx, cfg, body, timeoutMs);

      return {
        audioBuffer: buffer,
        outputFormat,
        fileExtension: ".wav",
        voiceCompatible: false,
      };
    },
    async synthesizeTelephony(request) {
      const body = {
        text: request.text,
        format: "wav",
      };

      maybeSet(body, "voice", cfg.telephonyVoice || cfg.defaultVoice);
      maybeSet(body, "speed", cfg.telephonySpeed ?? cfg.defaultSpeed);
      maybeSet(body, "pitch", cfg.telephonyPitch ?? cfg.defaultPitch);
      maybeSet(body, "index_rate", cfg.telephonyIndexRate ?? cfg.defaultIndexRate);
      maybeSet(body, "protect", cfg.telephonyProtect ?? cfg.defaultProtect);

      const timeoutMs = request.timeoutMs ?? cfg.requestTimeoutMs ?? DEFAULT_TIMEOUT_MS;
      const { payload, buffer } = await requestTts(ctx, cfg, body, timeoutMs);
      const sampleRate = Number(payload.sample_rate);
      if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
        throw new Error("Kokoro-RVC telephony response missing valid sample_rate");
      }

      return {
        audioBuffer: buffer,
        outputFormat: "wav",
        sampleRate,
      };
    },
  };
}
