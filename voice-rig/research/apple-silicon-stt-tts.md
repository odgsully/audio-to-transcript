# Research: Apple Silicon STT/TTS, iOS Shortcuts, Tailscale

Research compiled late April 2026 for the voice-rig project. Source links at
the bottom.

---

## 1. Streaming STT on Apple Silicon (M2 Ultra Mac Studio)

For 5–30s utterances with road noise, the landscape shifted dramatically in
2025:

- **Apple SpeechAnalyzer / SpeechTranscriber** (macOS 26+): Apple's new
  on-device API beat MacWhisper Large-V3-Turbo by ~2.2x with comparable
  quality. Designed for low-latency real-time use, distant-mic robust.
  Callable from a small Swift helper that the FastAPI service shells out to.
- **FluidAudio + Parakeet-TDT-0.6B-v3 (CoreML/ANE):** ~0.19s avg per sample,
  ~66MB working memory on the Neural Engine. There's also a dedicated
  `parakeet-realtime-eou-120m-coreml` with end-of-utterance detection —
  purpose-built for this use case.
- **parakeet-mlx (senstella):** GPU path, ~0.5s avg, ~2.6x slower than CoreML
  Parakeet but easier Python integration.
- **mlx-whisper:** 30–40% faster than `whisper.cpp`; ~1.0s avg. Whisper still
  wins on multilingual and noisy edge cases.
- **whisper.cpp:** Solid baseline, ~1.2s avg, slowest of the modern options
  but most portable.
- **faster-whisper (CTranslate2):** Still strong on x86; on Apple Silicon,
  MLX/CoreML paths now beat it.
- **Newer models:** Whisper large-v3-turbo (809M, 6x faster, ~1–2% WER hit)
  is the sweet spot if Whisper-family multilingual robustness is needed.
  Distil-Whisper is ~6x faster but English-only. **Moonshine v2** (Ergodic
  Streaming Encoder) is purpose-built for short, edge, real-time English
  commands — strong fit for road-noise voice control.

**Pick:** FluidAudio with `parakeet-realtime-eou-120m-coreml` for streaming +
EOU; fall back to `parakeet-tdt-0.6b-v3-coreml` for accuracy on longer
utterances. If on macOS 26, native SpeechAnalyzer is easiest and nearly as
fast.

---

## 2. Streaming TTS on Apple Silicon

- **Kokoro-82M via mlx-audio:** Native MLX, `--stream` flag streams PCM
  chunks as generated; 20–50x real-time on M4-class; 1–2s time-to-first-audio
  with chunked text feed. 60+ voices, very natural.
- **Piper:** ONNX, fast and lightweight, streams chunks. Voice quality clearly
  below Kokoro (more "robotic"). Low overhead for marginal quality.
- **Coqui XTTSv2:** <200ms streaming latency possible. Voice cloning is its
  draw, but slower than Kokoro and the project is now community-maintained
  (idiap fork).
- **AVSpeechSynthesizer:** Free, instant, zero infra — quality is dated even
  with "Premium/Enhanced" voices.
- **ElevenLabs:** Best naturalness, real streaming. Cloud dependency adds
  200–400ms and breaks if cellular drops.
- **MLX-Audio (Blaizzy):** 2025's MLX-native umbrella — Kokoro is the
  headline streaming model; PocketTTS and other ports are emerging.

**Naturalness ranking:** ElevenLabs > Kokoro ≈ XTTSv2 > Piper >
AVSpeechSynthesizer.

**Pick:** Kokoro-82M via `mlx-audio --stream`, fed from the LLM token stream
chunked at sentence/clause boundaries. Best quality/latency/local trade.

---

## 3. iOS Shortcuts + CarPlay

- **Loop pattern:** Shortcuts has `Repeat` and `Repeat with Each`, but each
  `Dictate Text` action re-invokes Siri's listening UI; there's no documented
  way to suppress the chime / "Go ahead" between turns from a Shortcut.
  CarPlay automations can auto-launch on connect, but they don't bypass
  per-turn Siri prompts.
- **Dictate Text vs Record Audio:** Use **Record Audio** (m4a). Dictate Text
  adds Apple's STT latency and another Siri-listening UX hop; since the Mac
  does the real STT, raw audio is cleaner and lets the server control VAD/EOU.
- **CarPlay differences:** Some Shortcut actions (UI-presenting ones, share
  sheets, certain `Show Result` flows) silently fail or behave oddly on the
  CarPlay screen vs. the phone. Audio playback and HTTP / `Get Contents of
  URL` work fine. Test each action — Apple doesn't document which fail.
- **"Hey Siri" reliability with road noise:** Works but degrades; Apple
  recommends voice-training and lowering ambient. Steering-wheel PTT button
  is far more reliable than wake word in a moving car.
- **Bypassing "Go ahead":** No supported bypass. The closest workaround is
  binding the Shortcut to a steering-wheel button or the iPhone Action Button
  (no Siri prompt) instead of "Hey Siri, run X".

**Pick:** Action-button or steering-wheel-PTT trigger → Record Audio → POST →
play streamed response → bound to a single Shortcut you re-invoke per turn.
Skip the loop; one button = one turn is more reliable than fighting the Siri
pipeline.

---

## 4. Tailscale on iOS

- Survives Wi-Fi/cellular handoffs in normal conditions; runs as a
  NetworkExtension VPN, so iOS keeps it alive across transitions.
  Reconnection is usually a few seconds.
- Battery drain is the recurring pain point: known issues spiked again on
  iOS 18 and again in October 2025; ~2% of clients still see pronounced
  drain. Worst when using an exit node or with MagicDNS misconfigured.
- When the phone is locked in a car mount on power, battery is moot — but
  background execution can still be deprioritized; keeping CarPlay active or
  Shortcuts in foreground prevents the OS from suspending the network
  extension.
- Wi-Fi Calling interaction was fixed in 2025 (client launches as expected).

**Pick:** Tailscale is fine for this; keep the phone on power, disable any
exit node, ensure MagicDNS is clean, and trigger requests while CarPlay is in
foreground to avoid background-execution edge cases.

---

## Bottom-line stack

- **STT:** FluidAudio Parakeet streaming (CoreML/ANE)
- **TTS:** Kokoro-82M via `mlx-audio --stream`
- **Trigger:** Action button / steering-wheel PTT, not "Hey Siri"
- **Audio:** Record Audio (raw m4a) → POST over Tailscale → stream PCM back
- **Transport:** Tailscale, phone on power, no exit node

---

## Sources

- [llimllib mlx_whisper vs whisper.cpp benchmark (Jan 2026)](https://notes.billmill.org/dev_blog/2026/01/updated_my_mlx_whisper_vs._whisper.cpp_benchmark.html)
- [Northflank: Best open source STT 2026](https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks)
- [MacParakeet: Whisper, Parakeet, and the Race on Apple Silicon](https://macparakeet.com/blog/whisper-to-parakeet-neural-engine/)
- [parakeet-mlx (senstella)](https://github.com/senstella/parakeet-mlx)
- [FluidAudio Swift SDK](https://github.com/FluidInference/FluidAudio)
- [parakeet-realtime-eou-120m-coreml](https://huggingface.co/FluidInference/parakeet-realtime-eou-120m-coreml)
- [Apple SpeechAnalyzer docs](https://developer.apple.com/documentation/speech/speechanalyzer)
- [MacStories: Apple Speech APIs vs Whisper](https://www.macstories.net/stories/hands-on-how-apples-new-speech-apis-outpace-whisper-for-lightning-fast-transcription/)
- [Whisper Variants Comparison (Towards AI)](https://towardsai.net/p/machine-learning/whisper-variants-comparison-what-are-their-features-and-how-to-implement-them)
- [Demystifying Whisper Turbo](https://amgadhasan.substack.com/p/demystifying-openais-new-whisper)
- [mlx-audio (Blaizzy)](https://github.com/Blaizzy/mlx-audio)
- [Inferless: 12 Best Open-Source TTS 2025](https://www.inferless.com/learn/comparing-different-text-to-speech---tts--models-part-2)
- [Coqui XTTS docs](https://docs.coqui.ai/en/latest/models/xtts.html)
- [Tailscale battery drain issue #17439 (Oct 2025)](https://github.com/tailscale/tailscale/issues/17439)
- [Tailscale iOS 18 battery issue #13615](https://github.com/tailscale/tailscale/issues/13615)
- [Tailscale mobile battery troubleshooting docs](https://tailscale.com/docs/reference/troubleshooting/mobile/battery-drains)
- [CarPlay Shortcuts automations (Shane Whatley)](https://shanewhatley.com/supercharge-carplay-with-these-shortcut-automations/)
- [Automating with iOS using CarPlay and the Action Button](https://jasontucker.blog/automating-with-ios-using-carplay-and-the-action-button/)
