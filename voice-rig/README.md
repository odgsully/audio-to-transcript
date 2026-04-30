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
                                                            │ Brain: opencode  │
                                                            │  (sst) serve +   │
                                                            │  Python SDK      │
                                                            │  → Claude Sonnet │
                                                            │    4.6 (default) │
                                                            │  → Qwen2.5-Coder │
                                                            │    -32B MLX      │
                                                            │    (fallback)    │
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
| **Harness** | opencode (sst) `opencode serve` + opencode-sdk-python | Real HTTP+SSE+OpenAPI; supports Claude API and local backends in the same harness; user already has it downloaded |
| **Brain (default)** | Claude Sonnet 4.6 via opencode | "Great code" goal — 79.6% SWE-bench Verified, ~6 pts above best fitting local; ~$10–40/mo at typical voice-rig usage with prompt caching |
| **Brain (fallback)** | Qwen2.5-Coder-32B-Instruct (4-bit MLX) via opencode | ~50 tok/s, ~20 GB resident; opt-in for offline / cost-conscious / privacy tasks |
| **TTS** | Kokoro-82M via `mlx-audio --stream` | Streams PCM as text arrives, ~1–2s time-to-first-audio, natural quality, fully local |
| **Server** | FastAPI + uvicorn behind a `launchd` service | Survives reboot; one persistent Python process |
| **Permissions** | opencode permissions config + repo allowlist | Edits and tests allowed; `git push`, `rm -rf`, `.git/**` denied |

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

**Phase 2 — opencode + Claude Sonnet 4.6 integration (1–2 evenings)**
- Run `opencode serve` as a launchd service; FastAPI calls it via opencode-sdk-python.
- Configure Anthropic provider with prompt caching enabled.
- Session cache: dict `{user_id: opencode_session_id}` with 10-minute TTL; resume on subsequent turns.
- opencode permissions config with allow/deny lists scoped to the dev directories.
- System prompt: *"Be brief. Speak in 1–2 sentences. Avoid code blocks. Bullet results."*
- Acceptance: *"in audio-to-transcript, what does transcribe.py do?"* → spoken summary.

**Phase 3 — Streaming + status (1–2 evenings)**
- Subscribe to opencode's SSE event stream → push assistant text deltas through to Kokoro chunked at clause boundaries.
- Tool-use events → spoken status: *"running tests…"*, *"tests passed"*, *"edit applied"*.
- Server streams Opus/MP3 chunks via HTTP chunked transfer or WebSocket back to the phone.
- Acceptance: first audible response within ~2s of finishing speaking.

**Phase 4 — Driving polish (1 evening)**
- Verbal cancel: *"stop"* / *"cancel"* mid-turn aborts the opencode session (server holds an asyncio task handle keyed by session).
- Hard timeout per turn (~90s).
- *"Repeat that"* handler that replays last response without burning a model call.
- Verbal *"use local"* / *"use Claude"* swaps the opencode session backend mid-conversation.
- Quiet retry on Tailscale flakes (cell-tower handoffs).
- Acceptance: drive a 20-minute route, complete 3 real coding tasks.

**Phase 5 (optional) — Sharper UX**
- Custom output style for terse audio.
- MCP server exposing the repo index / git log for faster context.
- Whitelist of safe high-level commands (*"ship it"* → run tests + commit on a working branch, never push to main).

---

## Open decisions

1. **Brain: Claude API vs local LLM?** — **RESOLVED.**
   See [`research/local-compute-options.md`](research/local-compute-options.md)
   for the data. Verdict: opencode harness, Claude Sonnet 4.6 default, local
   Qwen2.5-Coder-32B (MLX) configured as fallback. Best-fitting local model
   (GLM-4.7) trails Sonnet 4.6 by ~6 SWE-bench points and the gap widens on
   multi-file agentic work — too large to give up given the "great code"
   goal. Claude API at typical voice-rig usage runs ~$10–40/mo with prompt
   caching, which is not "overspending." opencode keeps the local fallback
   path open without lock-in.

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
│   ├── claude-code-integration.md     ← Agent SDK reference patterns (sessions, permissions, streaming)
│   └── local-compute-options.md       ← M2 Ultra capability, local model + harness landscape, verdict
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

Decision #1 is resolved. Phase 0 is the next concrete build step: FastAPI
stub, the iOS Shortcut spec, and a `launchd` plist. That gets a working
button-to-canned-response loop in one evening.
