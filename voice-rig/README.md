# Voice-to-Mac Coding Rig

Hands-free, in-car delegation of coding tasks to Claude Code running on a home
Mac Studio, with spoken status and results returned through CarPlay. Press a
button, speak a request, Claude works on the repo at home, audio reply when
done.

> Status: scoping. No code yet. See `PHASES.md` (below) for the build plan.

---

## Goal

Press button → speak request → Claude executes on the home Mac → spoken reply.
Optimized for delegating real coding work while driving (e.g., *"in
audio-to-transcript, add a `--language` flag and run the tests"*), not for
dictating code character-by-character.

## Non-goals (v1)

- Live, character-level dictation of code.
- Continuous "always listening" wake-word in the car.
- Multi-user / multi-tenant / public exposure.
- iOS App Store distribution. Shortcut + sideloaded helper only.

---

## Architecture

```
[iPhone]                          [Internet]              [Home / Mac Studio]
  Action Button or                                          ┌──────────────────┐
  Steering-wheel PTT  ──────►  Tailscale tunnel  ──────►   │ FastAPI gateway  │
  → Shortcut: Record Audio (m4a)                            │   :8443 (HTTPS)  │
  → POST /turn                                              ├──────────────────┤
                                                            │ STT: FluidAudio  │
  ◄── streamed Opus/MP3 audio ─────── Tailscale ────◄──    │   Parakeet+EOU   │
  Shortcut: Play Sound                                      │   (Swift helper) │
                                                            ├──────────────────┤
                                                            │ Brain: Claude    │
                                                            │  Agent SDK       │
                                                            │  (Python, async) │
                                                            │  session cache   │
                                                            ├──────────────────┤
                                                            │ TTS: Kokoro-82M  │
                                                            │  via mlx-audio   │
                                                            │  --stream        │
                                                            └──────────────────┘
```

One button press = one full turn. Multi-turn conversations are stitched
together server-side via a session cache, not by holding a long Shortcut loop
open. This avoids the per-turn Siri "Go ahead" prompt and is the most reliable
pattern in road-noise conditions.

---

## Component picks

Backed by research in `research/`. Snapshot:

| Layer | Pick | Why |
|---|---|---|
| **Trigger** | iPhone Action Button or steering-wheel PTT bound to one Shortcut | More reliable than "Hey Siri" in road noise; no per-turn "Go ahead" prompt |
| **Capture** | Shortcut `Record Audio` → m4a | Raw audio is cleaner than `Dictate Text`; do real STT server-side |
| **Transport** | Tailscale (phone on power, no exit node) | Survives Wi-Fi↔cellular handoffs; no port-forwarding |
| **STT** | FluidAudio Parakeet TDT 0.6B (CoreML/ANE) + EOU model | ~0.19s/utterance, end-of-utterance detection, ANE-resident |
| **Brain** | Claude Agent SDK (Python), persistent FastAPI process | No cold start per request; native streaming; cleaner session handle than `claude --resume` |
| **TTS** | Kokoro-82M via `mlx-audio --stream` | Streams PCM as text arrives, ~1–2s time-to-first-audio, natural quality, fully local |
| **Server** | FastAPI + uvicorn behind a `launchd` service | Survives reboot; one persistent Python process |
| **Permissions** | `.claude/settings.json` allowlist + `permission_mode="acceptEdits"` | Edits and tests allowed; `git push`, `rm -rf`, `.git/**` denied |

---

## Phases

**Phase 0 — Plumbing (1 evening)**
- Install Tailscale on iPhone + Mac Studio; verify reachability.
- Stub FastAPI service: `POST /turn` accepts m4a, returns hardcoded MP3.
- iOS Shortcut: Record Audio → POST → Play Sound. Bind to Action Button.
- Acceptance: press button in driveway, hear canned response.

**Phase 1 — STT + dumb echo (1 evening)**
- Wire FluidAudio Parakeet via small Swift helper (or Python bridge).
- `/turn` returns "you said: <transcript>" via Kokoro.
- Acceptance: speak something, hear it spoken back accurately.

**Phase 2 — Claude Agent SDK integration (1–2 evenings)**
- Python SDK, persistent client, `cwd` per request.
- Session cache: dict `{user_id: session_id}` with 10-minute TTL; resume on subsequent turns.
- `.claude/settings.json` with allow/deny lists scoped to the dev directories.
- System prompt appended: *"Be brief. Speak in 1–2 sentences. Avoid code blocks. Bullet results."*
- Acceptance: *"in audio-to-transcript, what does transcribe.py do?"* → spoken summary.

**Phase 3 — Streaming + status (1–2 evenings)**
- `--output-format stream-json --include-partial-messages` → push token deltas through to Kokoro chunked at clause boundaries.
- Tool-use events → spoken status: *"running tests…"*, *"tests passed"*, *"edit applied"*.
- Server streams Opus/MP3 chunks via HTTP chunked transfer or WebSocket.
- Acceptance: first audible response within ~2s of finishing speaking.

**Phase 4 — Driving polish (1 evening)**
- Verbal cancel: *"stop"* / *"cancel"* mid-turn aborts the SDK call (server holds an asyncio task handle keyed by session).
- Hard timeout per turn (~90s).
- *"Repeat that"* handler that replays last response without burning a model call.
- Quiet retry on Tailscale flakes (cell-tower handoffs).
- Acceptance: drive a 20-minute route, complete 3 real coding tasks.

**Phase 5 (optional) — Sharper UX**
- Custom output style for terse audio.
- MCP server exposing the repo index / git log for faster context.
- Whitelist of safe high-level commands (*"ship it"* → run tests + commit on a working branch, never push to main).

---

## Open decisions

1. **Brain: Claude API (cloud) vs local LLM (Ollama / MLX)?**
   For coding quality, Claude Code is dramatically better. Pure-local
   (Qwen2.5-Coder, Llama 3.3) is doable but the gap is real on actual tasks.
   Recommendation: **Claude API for the brain, everything else local.**
   Pure-local only if privacy/offline is the dealbreaker.

2. **STT helper language: Swift vs Python wrapper?**
   FluidAudio's best path is Swift; Python wrappers exist but lag. A ~50-line
   Swift sidecar binary is the right call. Pure-Python fallback:
   `mlx-whisper` with `large-v3-turbo` — slower but works.

3. **Trigger button: iPhone Action Button or steering-wheel PTT?**
   Action Button is faster but requires reaching the phone. Steering-wheel PTT
   goes through Siri (~0.5–1s overhead) but is fully hands-free. Probably bind
   both to the same Shortcut.

4. **Repo scope per request:**
   Explicit per turn (*"in repo X, …"*) vs an `ACTIVE_REPO` env var on the
   server you can switch verbally? Start explicit; add verbal switch in
   Phase 5.

5. **Where does this code live?**
   This repo (`audio-to-transcript`) already has Whisper deps and is a
   natural home. Recommend extending it: keep the m4a→markdown CLI, add
   `voice-rig/server/` and `voice-rig/ios/` directories. New repo only if
   the voice rig grows enough to warrant separation.

---

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Cell-tower handoff drops a turn | Idempotent `/turn` keyed by client-generated `turn_id`; phone retries on timeout |
| Claude makes a destructive edit while you're driving | Strict deny list (no `git push`, no `rm -rf`, no `.git/**` edits); operate on a dedicated branch only |
| Battery drain from Tailscale on iOS | Keep phone on power; disable exit node; clean MagicDNS config |
| Road noise wrecks STT | Parakeet EOU model is purpose-built for short noisy commands; fall back to Whisper turbo if accuracy is bad |
| Long-running tasks block the audio loop | Async job queue: short tasks reply inline; long tasks return *"I'll text you when done"* + push notification |
| Apple changes Shortcuts/CarPlay behavior | All glue is in 1 Shortcut + 1 FastAPI service — easy to adapt |

---

## Effort estimate

~5–8 focused evenings to a usable Phase 0–4 system. Phase 5 is open-ended
polish.

---

## Layout (planned)

```
voice-rig/
├── README.md                          ← this file
├── research/
│   ├── apple-silicon-stt-tts.md       ← STT/TTS landscape, iOS Shortcuts/CarPlay, Tailscale
│   └── claude-code-integration.md     ← Agent SDK, sessions, permissions, streaming
├── server/                            ← Phase 0+ FastAPI service (not yet built)
│   ├── main.py
│   ├── stt.py
│   ├── brain.py
│   ├── tts.py
│   └── pyproject.toml
├── ios/                               ← Phase 0+ Shortcut export + notes
│   └── shortcut.md
└── ops/                               ← Phase 0+ launchd plist, Tailscale notes
    └── launchd.plist
```

---

## Next step

Pick the brain (decision #1). Then lay down Phase 0: FastAPI stub, the iOS
Shortcut spec, and a `launchd` plist. That gets a working
button-to-canned-response loop in one evening.
