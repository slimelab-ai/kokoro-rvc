import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import { buildKokoroRvcSpeechProvider } from "./speech-provider.js";

export default definePluginEntry({
  id: "kokoro-rvc",
  name: "Kokoro-RVC",
  description: "Speech provider for local Kokoro TTS plus RVC voice conversion",
  register(api) {
    api.registerSpeechProvider(
      buildKokoroRvcSpeechProvider({
        config: api.pluginConfig || {},
        logger: api.logger,
      }),
    );
  },
});
