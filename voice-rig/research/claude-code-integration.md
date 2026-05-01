# Research: Claude Code integration patterns

Research compiled late April 2026 for the voice-rig project. Concrete flag and
code-shape recommendations for the Mac-side brain.

---

## 1. Best invocation pattern from a long-running FastAPI process

**Use the Claude Agent SDK (Python) over shell invocation.** Shell calls
(`claude -p`) work but incur cold-start overhead per request.

Recommended shape:

```python
from claude_agent_sdk import query, ClaudeAgentOptions

# Persistent client reused across requests
async def handle_coding_request(repo_path, prompt):
    async for message in query(
        prompt=prompt,
        cwd=repo_path,  # Set working directory per request
        options=ClaudeAgentOptions(
            allowed_tools=["Read", "Edit", "Bash", "Glob"],
            permission_mode="acceptEdits"
        )
    ):
        if hasattr(message, "result"):
            yield message.result  # Stream to HTTP response
```

**Pros:** No startup overhead, direct streaming, session reuse.
**Cons:** Runs in-process (thread-safety / isolation needed). If isolation
matters, fall back to `claude -p --bare` in a subprocess per request.

---

## 2. Multi-turn session continuity across separate HTTP requests

**Use the Agent SDK `resume` parameter, not the CLI `--resume`.**

```python
session_id = None

# Turn 1
async for message in query(
    prompt="In repo X, read auth.py",
    options=ClaudeAgentOptions(allowed_tools=["Read", "Glob"])
):
    if isinstance(message, SystemMessage) and message.subtype == "init":
        session_id = message.data["session_id"]

# Turn 2 (15 seconds later) — same conversation
async for message in query(
    prompt="Now add --language flag to the CLI",
    options=ClaudeAgentOptions(resume=session_id, allowed_tools=["Edit", "Bash"])
):
    pass
```

**Session ID surfacing:** emit from the first turn's `SystemMessage` init
event. Store it in your HTTP session/cache. The SDK preserves full context
across resumed calls without explicit history passing.

---

## 3. Autonomous tool permissions (driving = no approval prompts)

A combination that's safe for a personal dev machine:

```json
{
  "permissions": {
    "allow": [
      "Read",
      "Bash(npm run test*)",
      "Bash(npm run build*)",
      "Bash(git status)",
      "Bash(git diff *)",
      "Bash(git add *)",
      "Bash(git commit *)",
      "Edit(/src/**)",
      "Edit(/tests/**)"
    ],
    "deny": [
      "Bash(git push*)",
      "Bash(rm -rf *)",
      "Edit(/.git/**)",
      "Edit(/.claude/**)"
    ]
  },
  "defaultMode": "acceptEdits"
}
```

**CLI overrides:** `--dangerously-skip-permissions` is too permissive.
Instead: `--permission-mode acceptEdits` + `--allowedTools` whitelisting
exactly what each request can do. Example for "add flag and test":

```bash
claude -p "add --language flag" \
  --permission-mode acceptEdits \
  --allowedTools "Read,Edit(src/**),Bash(npm run test*)"
```

---

## 4. Streaming output for sentence-by-sentence TTS

**Use `--output-format stream-json` with `--include-partial-messages`:**

```bash
claude -p "add flag" \
  --output-format stream-json \
  --include-partial-messages \
  --verbose
```

Event stream includes:

- `stream_event` with `delta.type == "text_delta"` → new prose tokens (stream
  to TTS immediately)
- `tool_use` → tool invocation start (emit *"running tests"*)
- `tool_result` → tool completion (emit *"tests passed"*)

Parse with JSON-lines in Python:

```python
for line in stream:
    event = json.loads(line)
    if event.get("type") == "stream_event" \
       and event["event"]["delta"].get("type") == "text_delta":
        text_chunk = event["event"]["delta"]["text"]
        yield text_chunk  # Send to TTS
```

---

## 5. Per-request working directory / project context

**Use `cwd` in the SDK** (cleanest):

```python
async for message in query(
    prompt="...",
    cwd="/Users/me/code/repo-x",
    options=ClaudeAgentOptions(...)
):
    pass
```

**For CLI** (subprocess context):

```bash
cd /Users/me/code/repo-x && claude -p "task" --bare
```

---

## Other features worth using

1. **Hooks for status updates** — `PreToolUse` / `PostToolUse` hooks can
   inject *"Running tests…"* into stderr; the TTS handler reads from there
   for spoken progress narration.

2. **Audio-friendly output** — no built-in terse mode, but
   `--append-system-prompt "Be brief, omit code blocks, bullet-point results"`
   produces voice-readable output.

3. **MCP for repo context** — a custom MCP server (git history, CI logs,
   ticket tracker) enriches Claude's understanding without explicit file
   reads each turn. Worth doing in Phase 5.

**Files to configure:**
- `.claude/settings.json` — permissions, default mode
- FastAPI middleware to extract session ID from the first turn and cache it
  per user
