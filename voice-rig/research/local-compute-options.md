# Local compute on M2 Ultra 192GB: models, harnesses, and the verdict

Research compiled late April 2026 to answer scope decision #1 (Claude API
brain vs. local LLM brain) with data, given user goals: **"great code
written, budget exists but don't overspend if not needed."**

---

## TL;DR — verdict

**Use opencode (sst) as the harness, Claude Sonnet 4.6 as the default brain,
local Qwen2.5-Coder-32B (MLX) configured as a fallback.**

- The hardware is genuinely strong, but the best-fitting open-source model
  (GLM-4.7 at ~73.8% SWE-bench Verified) still trails Claude Sonnet 4.6
  (~79.6%) by ~6 points and Opus 4.7 (~87.6%) by ~14 points. The gap is real
  on multi-file agentic work.
- "Great code" is the stated goal; Sonnet 4.6 at $3/MTok input + $15/MTok
  output with prompt caching is the price/performance sweet spot. Realistic
  voice-rig usage is roughly **$10–40/mo**. That's not "overspend" given
  the goal.
- opencode supports both Anthropic and local providers (Ollama / LM Studio /
  MLX via `oMLX`), so the same harness drives either backend. No lock-in.
- Local stays useful for: offline (no cell signal), privacy-sensitive
  prompts, and high-volume throwaway exploration where you don't care if
  it's 90% as good.

---

## 1. M2 Ultra capability envelope

**Specs:** 192GB unified memory, ~800 GB/s memory bandwidth, 76-core GPU,
32-core Neural Engine, 24-core CPU.

LLM inference is bandwidth-bound, so a useful upper bound is:

```
tok/s ≈ memory_bandwidth / (active_params × bytes_per_param)
```

Concrete examples:

| Model class | Active params | Q4 size | Theoretical tok/s | Real-world (MLX) |
|---|---|---|---|---|
| Dense 32B Q4 | 32B | ~20GB | ~40 | 40–50 |
| Dense 70B Q4 | 70B | ~42GB | ~20 | 12–15 |
| Dense 70B Q8 | 70B | ~70GB | ~12 | 8–10 |
| Dense 123B Q4 | 123B | ~70GB | ~12 | 8–10 |
| MoE 235B-A22B Q4 | 22B active | ~120GB total | ~36 | 25–35 |
| MoE 355B-A32B Q4 (GLM-4.6/4.7) | 32B active | ~180GB total | ~25 | 20–25 |
| MoE 480B-A35B Q4 (Qwen3-Coder-480B) | 35B active | ~250GB total | — | **does not fit** |
| MoE 671B-A37B Q4 (DeepSeek-V3) | 37B active | ~370GB total | — | **does not fit** |

**Headroom budget** for a single-Mac voice rig:

- macOS + browser + apps: ~12–16 GB
- Parakeet STT + Kokoro TTS resident: ~1 GB
- KV cache at 32k+ agentic context: ~8–16 GB
- Working headroom: ~8 GB

That leaves **~150–160 GB practical for model weights**. Anything ≤ 235B
parameters fits comfortably; GLM-4.6/4.7 fits tightly; Qwen3-Coder-480B and
DeepSeek-V3 do not.

**MoE wins on this hardware.** Bandwidth pressure scales with *active*
params, not total. A 235B MoE with 22B active outruns a dense 70B by ~2×
while delivering frontier-ish quality.

**MLX > llama.cpp/Ollama on Apple Silicon.** MLX is 1.3–1.8× faster than
llama.cpp with Metal on these MoE models per current benchmarks. Use
`mlx-lm.server` for the OpenAI-compatible endpoint; keep Ollama as a
familiar backup.

---

## 2. Local coding model landscape

| Model | Params | Type | MLX | Q4 mem | tok/s | SWE-bench V | Tool use |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-32B-Instruct | 32B dense | yes | ~20 GB | 40–50 | ~70% | good |
| Qwen2.5-Coder-72B-Instruct | 72B dense | yes | ~42 GB | 12–15 | ~65% | good |
| Qwen3-Coder-Next (~120B-A10B) | hybrid MoE | yes | ~70 GB | 35–50 | open SOTA | excellent |
| Qwen3-235B-A22B | 235B MoE | yes | ~120 GB | 25–35 | mid-60s | good |
| Qwen3-Coder-480B-A35B | 480B MoE | partial | **doesn't fit** | — | 66.5% | excellent |
| GLM-4.6 | 355B-A32B MoE | 4-bit | ~180 GB | 20–25 | ~68% | excellent |
| GLM-4.7 (Nov 2025) | 355B-A32B MoE | 4-bit | ~180 GB | 20–25 | **73.8%** | excellent |
| DeepSeek-V3 / V3.2 | 671B-A37B MoE | partial | **doesn't fit** | — | high | improved |
| DeepSeek-Coder-V2.5 | 236B-A21B MoE | yes | ~120 GB | 25–35 | ~50% | decent |
| Llama 3.3 70B | 70B dense | yes | ~42 GB | 12–15 | ~50% | general |
| Codestral 22B / 25.01 | 22B dense | yes | ~14 GB | 60+ | weak (completion-focused) | weak |
| Mistral Large 2 (123B) | 123B dense | yes | ~70 GB | 8–10 | ~40s | ok |

**Standouts on this hardware:**

- **GLM-4.7** — highest open SWE-bench, fits at 4-bit, MoE so still
  reasonably fast. The "best local code quality" pick if memory pressure is
  acceptable.
- **Qwen2.5-Coder-32B-Instruct** — best speed/quality ratio. 50 tok/s,
  20 GB resident, leaves 170 GB for everything else. The "snappy local
  voice loop" pick.
- **Qwen3-Coder-Next** — designed for agentic loops; if/when MLX releases
  catch up, this is the future-proof local pick.

**Tool-use reliability is the agentic bottleneck.** Many strong "chat"
models fall apart on real function-calling loops. GLM-4.6/4.7 and the
Qwen3-Coder family are the only local options that are credibly close to
Claude on tool reliability per current evals.

---

## 3. Local vs. Claude — honest gap

| Model | SWE-bench Verified | Notes |
|---|---|---|
| Claude Opus 4.7 | **87.6%** | Reference frontier |
| Claude Sonnet 4.6 | **79.6%** | Price/performance sweet spot |
| GLM-4.7 (local) | 73.8% | Best fitting local |
| Qwen2.5-Coder-32B | ~70% | Best speed/quality on M2 Ultra |
| GLM-4.6 (local) | ~68% | |
| Qwen3-Coder-480B | 66.5% | Doesn't fit |

The leaderboard gap is ~6–14 points. On real agentic sessions the practical
gap widens because Anthropic models recover from tool errors better, pick
the right file more reliably, and don't get stuck in retry loops as often.

**Translation:** local is "consistently decent code, occasionally great";
Claude is "consistently great across long agentic sessions."

For a "great code written" goal, that 6–14 point gap matters. For a "decent
code, free" goal, GLM-4.7 / Qwen2.5-Coder-32B are genuinely usable.

---

## 4. Agentic harness landscape

| Harness | Server-callable | Streaming | Resumable session | Claude + local | Verdict |
|---|---|---|---|---|---|
| **opencode (sst)** | Yes (`opencode serve`, OpenAPI, SDKs) | SSE | Yes | Yes (weak on local) | **primary pick** |
| Claude Agent SDK | Yes (library) | Yes | Yes | Claude only | **runner-up** |
| OpenHands SDK | Yes (REST/WS) | Yes | Yes | Yes | heavy, sandboxed |
| goose (Block) | Partial (CLI+API) | Partial | Yes | Yes (best for local) | strong local |
| Aider | Subprocess hack only | stdout | Manual | Yes | great edits, bad embedding |
| Cline CLI 2.0 | Subprocess | Limited | Limited | Yes | usable, less polished |
| Plandex | Custom server | Limited | Yes | Yes | refactor-heavy |
| Continue `cn` | Subprocess (`-p`) | Final-only | No | Yes | CI-shaped, kills early TTS |
| Crush (Charmbracelet) | No | No | n/a | Yes | TUI-bound — wrong shape |
| Roo Code | — | — | — | — | EOL May 15, 2026 |
| Sourcegraph Amp | Enterprise only | — | — | — | gated, skip |

**Why opencode wins here**

It's the only harness in the field with all four properties simultaneously:

1. Real HTTP server (`opencode serve`) with OpenAPI 3.1 spec
2. SSE event stream — feeds tool/text events to TTS for early playback
3. Typed Python/TS/Go SDK generated from the spec
4. Session abstraction that survives multi-turn voice

Backend story is also strong: 75+ providers via the AI SDK
OpenAI-compatible adapter — Anthropic, OpenAI, Ollama (`/v1`), LM Studio,
vLLM, and MLX directly via the community `oMLX` project.

**Known caveat:** opencode tool-call quality is noticeably worse with weaker
local models — issues
[#4385](https://github.com/sst/opencode/issues/4385) and
[#1376](https://github.com/sst/opencode/issues/1376) document this. Mitigation:
default to Claude, only switch to local for tasks where the user has
explicitly opted in or where offline is a hard requirement.

**Why not Claude Agent SDK as primary?** It's the most reliable agentic
loop available, but Anthropic-only. We lose the local fallback path. For a
user who "doesn't want to overspend if not needed," giving up that
optionality up front is the wrong move. Keep it as the runner-up if
opencode's local-model flakiness or config friction bites.

---

## 5. Recommended configuration

### Default: Claude Sonnet 4.6 via opencode

```yaml
# voice-rig/server/opencode.json
provider:
  anthropic:
    models:
      claude-sonnet-4-6:
        # use Anthropic's prompt caching — significant cost savings
        cache: true
model: anthropic/claude-sonnet-4-6
```

Run `opencode serve` as a launchd-managed background service. FastAPI calls
the opencode Python SDK against `http://localhost:4096`.

**Expected costs** at typical voice-rig usage (5–20 turns per drive,
~5K tokens each, 2 drives/day): **$10–40/mo** with prompt caching.

### Fallback: Qwen2.5-Coder-32B via MLX

```yaml
provider:
  mlx-local:
    npm: "@ai-sdk/openai-compatible"
    options:
      baseURL: "http://localhost:8080/v1"
    models:
      qwen-coder-32b:
        name: "Qwen2.5-Coder-32B-Instruct (4bit MLX)"
```

Run `mlx_lm.server --model mlx-community/Qwen2.5-Coder-32B-Instruct-4bit
--port 8080` as a separate launchd service. ~20 GB resident, ~50 tok/s.

**When to switch to local:** add a verbal command (*"use local"* /
*"use Claude"*) handled in the FastAPI layer that swaps the opencode
session config. Phase 4 polish.

### Optional: GLM-4.7 for local "best code"

If you find yourself wanting the absolute best local quality and accept the
memory pressure (~180 GB resident, leaves ~12 GB for OS + STT + TTS — close
other apps):

```bash
mlx_lm.server --model mlx-community/GLM-4.7-4bit --port 8081
```

~20–25 tok/s, much better tool-use and multi-file edit quality than
Qwen2.5-Coder-32B, but loses the snappy voice-loop feel and competes for
memory with everything else.

---

## 6. Implications for the scope doc

This research resolves scope decision #1 and shifts decisions #2 and the
component picks:

- **Scope decision #1 (Claude vs local):** resolved — **opencode harness,
  Claude Sonnet 4.6 default, local Qwen2.5-Coder-32B fallback**.
- **Scope decision #2 (STT helper language):** unaffected; still Swift.
- **Component table — "Brain" row** changes from "Claude Agent SDK" to
  "opencode driving Claude Sonnet 4.6 (default) / Qwen2.5-Coder-32B-MLX
  (fallback)".
- **Phase 2 build steps** change from "Claude Agent SDK" to "opencode serve
  + opencode-sdk-python". Session-resume pattern remains the same shape —
  opencode exposes session IDs over its HTTP API.
- **Phase 3 streaming** — switch from `stream-json` events to opencode's
  SSE event stream. Same idea, different transport.

The `claude-code-integration.md` research is still valuable as a reference
for the underlying patterns (permissions, session continuity, streaming for
TTS) — opencode's design mirrors most of them since opencode itself is
modeled on Claude Code.

---

## Sources

**Models / hardware**

- [Qwen3-Coder-480B-A35B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct)
- [Qwen3-Coder-Next blog](https://qwen.ai/blog?id=qwen3-coder-next)
- [GLM-4.6 vs Sonnet/GPT-5 (IntuitionLabs)](https://intuitionlabs.ai/articles/glm-4-6-open-source-coding-model)
- [GLM-4.7 on Hugging Face](https://huggingface.co/zai-org/GLM-4.7)
- [mlx-community/GLM-4.6-4bit](https://skywork.ai/blog/models/mlx-community-glm-4-6-4bit-free-chat-online-skywork-ai/)
- [SWE-Bench Leaderboard April 2026](https://www.marc0.dev/en/leaderboard)
- [Claude Sonnet 4.6 — 79.6% SWE-bench](https://www.nxcode.io/resources/news/claude-sonnet-4-6-complete-guide-benchmarks-pricing-2026)
- [DeepSeek-V3 at 20 tok/s on Mac Studio (VentureBeat)](https://venturebeat.com/ai/deepseek-v3-now-runs-at-20-tokens-per-second-on-mac-studio-and-thats-a-nightmare-for-openai)
- [Awni Hannun on Qwen3-Coder MLX](https://x.com/awnihannun/status/1947771502058672219)
- [Best Open-Source LLMs for Agentic Coding 2026 (MindStudio)](https://www.mindstudio.ai/blog/best-open-source-llms-agentic-coding-2026)
- [Qwen 2.5 Coder Aider benchmarks on MLX (Ivan Fioravanti)](https://medium.com/@ivanfioravanti/qwen-2-5-coder-quantization-does-not-matter-aider-benchmarks-on-apple-mlx-671e6bd5252a)
- [DeepSeek-V3.2 Technical Report](https://arxiv.org/pdf/2512.02556)
- [Best Local LLMs for Mac 2026](https://insiderllm.com/guides/best-local-llms-mac-2026/)

**Harnesses**

- [opencode SDK docs](https://opencode.ai/docs/sdk/)
- [opencode Server docs](https://opencode.ai/docs/server/)
- [opencode Python SDK](https://github.com/sst/opencode-sdk-python)
- [opencode Providers/Models](https://opencode.ai/docs/providers/)
- [opencode + Ollama (Ollama docs)](https://docs.ollama.com/integrations/opencode)
- [Running opencode fully local with oMLX](https://www.agileguy.ca/opencode-fully-local/)
- [opencode #4385 — local model performance](https://github.com/sst/opencode/issues/4385)
- [opencode #1376 — model compatibility chart](https://github.com/sst/opencode/issues/1376)
- [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview)
- [Aider issue #2081 — server with API](https://github.com/Aider-AI/aider/issues/2081)
- [goose docs](https://goose-docs.ai/)
- [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk)
- [OpenHands SDK paper (arXiv 2511.03690)](https://arxiv.org/html/2511.03690v1)
- [Plandex GitHub](https://github.com/plandex-ai/plandex)
- [Continue CLI guide](https://docs.continue.dev/guides/cli)
- [Cline GitHub](https://github.com/cline/cline)
- [Roo Code shutdown notice](https://docs.roocode.com/)
- [Charmbracelet Crush](https://github.com/charmbracelet/crush)
- [Qwen3-Coder local tool-calling (Unsloth)](https://unsloth.ai/docs/models/tutorials/qwen3-coder-how-to-run-locally)
