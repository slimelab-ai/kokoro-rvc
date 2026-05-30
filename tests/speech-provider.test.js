import assert from "node:assert/strict";
import { test } from "node:test";
import { buildKokoroRvcSpeechProvider } from "../speech-provider.js";

test("provider decodes base64 wav response", async () => {
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async (_url, options) => {
    const body = JSON.parse(options.body);
    assert.equal(body.text, "hello");
    assert.equal(body.voice, "am_eric");
    return {
      ok: true,
      async json() {
        return {
          audio: Buffer.from("RIFFfake").toString("base64"),
          sample_rate: 40000,
        };
      },
    };
  };

  try {
    const provider = buildKokoroRvcSpeechProvider({
      config: { baseUrl: "http://example.test", defaultVoice: "am_eric" },
      logger: null,
    });
    const result = await provider.synthesize({ text: "hello" });
    assert.equal(result.outputFormat, "wav");
    assert.equal(result.fileExtension, ".wav");
    assert.equal(result.audioBuffer.toString(), "RIFFfake");
  } finally {
    globalThis.fetch = oldFetch;
  }
});
