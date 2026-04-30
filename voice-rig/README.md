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
| **Repos** | Local checkouts on Mac Studio, registered in `server/repos.yaml`, voice session works on a dedicated `voice/...` branch | Phone never talks to GitHub directly; everything routes through the Mac via existing `gh auth` / SSH; never edits or pushes to `main` |

---

## GitHub workflow

Local checkouts on the Mac Studio are the source of truth. opencode operates
with `cwd` pointed at a registered local repo path. The phone never talks to
GitHub directly — everything routes through the Mac, using the existing
`gh auth` / SSH keys.

**Repo registry.** `server/repos.yaml` maps spoken names to local paths:

```yaml
audio-to-transcript: ~/code/audio-to-transcript
work-app: ~/code/work/main-app
notes: ~/code/personal/notes
```

Saying *"in audio-to-transcript, …"* resolves the name and pins the opencode
session's `cwd` to that path. Exact-name registry beats fuzzy match — STT in
road noise plus similar repo names would mis-route too often.

**Per-session lifecycle**

1. **Session start:** server runs `git fetch && git pull --ff-only origin <default-branch>` in parallel with STT (invisible). If there are local uncommitted changes, TTS asks: *"you have uncommitted changes on main, want me to stash?"*
2. **Working branch:** server creates and checks out `voice/<YYYY-MM-DD>-<short-topic>`. Hard rule: **never edits `main`, never pushes to `main`.**
3. **Per-turn commit:** after each turn that touched files, server runs `git add -A && git commit -m "<voice-derived message>"`. One turn = one commit. Easy to review and revert per step.
4. **End-of-session push:** when you say *"that's it"* / *"ship it"* or after 5 minutes of voice idle, server pushes the working branch to `origin`. You pull and review on your desktop later.
5. **Never auto-PRs and never auto-merges.** Opening a PR is an explicit verbal command (*"open a PR"*); merging is always done from your desktop.

**Cloud touchpoints**

- `git fetch` / `git pull` / `git push` over HTTPS via the Mac's existing GitHub auth.
- Phase 5 (optional): GitHub MCP server connected to opencode for read PR comments, browse issues, run code search by voice. Read-only by default.

**Edge cases**

- **Repo not cloned yet:** v1.5 — server can `git clone` on demand if the URL is in the registry.
- **Mac offline / no GitHub access:** pull fails silently, work continues locally, push happens later when connectivity returns.
- **Conflicts on `voice/...` from a previous session:** server creates a new branch with a `-2` suffix and warns over TTS.
- **Coworker editing the same repo:** moot — voice rig works on `voice/...`, never their branch.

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

**Phase 2 — opencode + Claude Sonnet 4.6 integration + git workflow (1–2 evenings)**
- Run `opencode serve` as a launchd service; FastAPI calls it via opencode-sdk-python.
- Configure Anthropic provider with prompt caching enabled.
- Session cache: dict `{user_id: opencode_session_id}` with 10-minute TTL; resume on subsequent turns.
- opencode permissions config with allow/deny lists scoped to the dev directories.
- System prompt: *"Be brief. Speak in 1–2 sentences. Avoid code blocks. Bullet results."*
- `server/repos.yaml` registry; `/turn` resolves spoken repo name → local path → opencode `cwd`.
- Session-start hook: `git fetch && git pull --ff-only`, then create/checkout `voice/<date>-<topic>` branch. Refuses to edit on `main`.
- Per-turn auto-commit on the working branch with a voice-derived message.
- Acceptance: *"in audio-to-transcript, what does transcribe.py do?"* → spoken summary; first edit-touching turn lands as a commit on a new `voice/...` branch.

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
- *"That's it"* / *"ship it"* (or 5-min idle) → push the working branch to `origin`. Never auto-PRs; never auto-merges.
- Quiet retry on Tailscale flakes (cell-tower handoffs).
- Acceptance: drive a 20-minute route, complete 3 real coding tasks, branch is pushed and reviewable on desktop afterward.

**Phase 5 (optional) — Sharper UX**
- Custom output style for terse audio.
- GitHub MCP server connected to opencode — read PR comments, browse issues, run code search by voice (*"any review comments to address?"*). Read-only by default; PR creation requires explicit *"open a PR"* phrase.
- On-demand `git clone` if a registered repo URL isn't checked out yet.
- Verbal repo switching mid-session (*"switch to work-app"*).
- Whitelist of safe high-level commands (*"run the tests on the working branch"*).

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

4. **Repo scope per request:** — **RESOLVED.**
   Explicit per turn via `server/repos.yaml` registry (exact-name match on
   the spoken repo name). Mid-session verbal switching deferred to Phase 5.
   Auto-pull at session start, working branch per session
   (`voice/<date>-<topic>`), per-turn auto-commit, end-of-session push on
   *"ship it"* / *"that's it"* / 5-min idle. Never edits or pushes to
   `main`; never auto-PRs. See **GitHub workflow** above for the full
   lifecycle.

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
| Claude makes a destructive edit while you're driving | Strict deny list (no `rm -rf`, no `.git/**` edits); operate only on `voice/<date>-<topic>` branch; never edit `main` |
| Voice rig pushes to the wrong branch | Server-enforced rule: only `voice/...` branches push, only to `origin`, never force-push, never auto-PR or auto-merge |
| Auto-pull conflicts with local uncommitted changes | TTS asks: *"you have uncommitted changes, want me to stash?"* — explicit confirmation only |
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
│   ├── brain.py                       ← opencode SDK client + session cache
│   ├── git_workflow.py                ← repo registry, branch lifecycle, commit/push
│   ├── repos.yaml                     ← spoken-name → local-path registry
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
