# ds41-guard: loop guard for DeepSeek-V4.1-Flash on the m5 pair

The strix DS41 engine has no thinking budget and no repetition penalties: the
DS41 adapter never enables the serve layer's frameworks for either. Since
engine pin db589bf6 it samples when a request sets `temperature`, and decodes
greedy otherwise. The guard gives every request that sets no sampling of its
own DeepSeek's recommended temperature 1.0 / top_p 1.0 (`default_sampling`,
set in the host's `host_vars` file; see Configuration). Under opencode the model
gets stuck in three ways, and this guard detects and recovers each one:

| Mode | What it looks like | Guard response |
|---|---|---|
| **A: announce without calling** | "Let me run it. Run. Executing. Run. …" until the cap; the tool call never comes | Content loop detector, then retry with a one-line nudge. If it loops again, force the `<｜DSML｜ calls>` start. If that fails, end the turn cleanly. Requests without tools get a neutral nudge and no forced call. |
| **B: runaway thinking** | A verification spiral or circular reasoning that never closes `</think>` | Reasoning budget per effort tier, plus a circular-reasoning detector. On trigger, cut, append `</think>`, and let the model answer (two-phase continuation). |
| **C: repeated tool turns** | The same tool calls with the same results, in consecutive turns | Pre-flight history check. A system note tells the model to use what it has. |
| **Think-tag leak** | DS41 quotes `</think>` while thinking (e.g. reading code or templates that contain it). The engine ends the thinking at that text, and the rest of the thinking appears as the visible answer | Detected at the reasoning→content switch: the content continues the broken-off quote. The leaked text is routed back to reasoning, with quoted tags written as `</ think>` so they never become real end-of-thinking tokens. At the model's own close (a sentence end, then a new block), the rest is the answer. The thinking budget applies throughout. If the turn ends still inside thinking, it continues like a budget cut. |
| **Cross-turn thinking runaway** | Once a few turns think to the budget cap, each later turn rereads those capped blocks (opencode sends reasoning back) and thinks to the cap again; every such turn ends in the thinking-off fallback anyway | If 2 of the last 3 thinking turns in the history hit the cap, this turn runs thinking-off right away. That is the same request the fallback would send, with the same seed, so the answer is the one the fallback would give, and no new capped block enters history. After 3 thinking-off turns in a row, one turn may think again (a probe). |
| **Any shape** | A loop the phrase detector can't see: long repeated sentences, unpunctuated runs, repeated table rows or code | Compression backstop on all output (zlib ratio < 0.08 over 4,000 chars, twice), then the mode-A ladder. |

Evidence and design notes: `loop-repro/guard-exp/README.md` (feasibility
experiments E1–E4) and `loop-repro/HANDOFF.md`. Those are uncommitted records.

## Placement

```
opencode -> llama-swap :8000 -> ds41-guard 127.0.0.1:5900 -> strix engine 127.0.0.1:5899
```

The engine port (`ds41_engine_port` in the host's `host_vars` file) must stay outside
llama-swap's `${PORT}` range, which starts at `startPort` 5800 and hands out one
port per model that uses the macro.

- It runs as an always-on systemd **user** unit on the model host (`ds41-guard.service`),
  deployed by the `ds41_guard` ansible role.
- Only `POST /v1/chat/completions` is guarded; every other path passes through
  unchanged, including `/v1/models`, which llama-swap uses as its health check.
- The header `x-ds41-guard: off` bypasses the guard for one request. The repro
  harness uses this.
- **Rollback:** set the DS41 catalog entry's `proxy` to
  the engine port, `http://127.0.0.1:5899` (`ds41_engine_port`), in the host's ansible `host_vars` file,
  re-run the llama_swap role, then `systemctl --user restart llama-swap` on
  the model host. llama-swap runs without `--watch-config`, and the role doesn't restart
  it. The restart stops the running pair; the next request reloads it (about
  7 minutes).
- Restarting `ds41-guard` (any guard deploy) ends DS41 streams that are in flight.

## How it works

1. **Normal path.** The request goes to the engine's chat endpoint and the
   response streams back. The guard changes the request in only these ways:
   - it removes its own fields (`thinking_budget`, `cut_transition`);
   - it applies `default_sampling` and the seed policy (see Configuration);
   - it always streams from the engine and asks for usage. The usage chunk
     reaches the client only if the client asked for it.
   - Reasoning streams immediately.
   - Content is held back by about 800 characters and released only at line
     breaks, so a loop can be cut before it reaches opencode.
2. **Continuations** (mode B, and the forced tool-call step of mode A) go to
   `/v1/completions` with a **token-ID prompt built by the engine itself**:
   `/tokenize` of the chat request, which runs the same `chat_prompt()` as the
   chat endpoint, plus `/tokenize` of the text the guard appends (the reasoning
   so far, then `</think>` or a `<｜DSML｜ calls>` opener). There is no local
   template, so the prompt is exact by construction.
   - A request with image parts (engine started with `--vision`) has no token-ID continuation: its image
     rows are virtual ids that `/v1/completions` cannot take. The guard treats it like an engine that can't
     provide the tokens and takes the fallback path (0.4.12): it asks again with thinking off.
   - With thinking off the engine leaves all earlier thinking out of the prompt, the thinking just cut included. The
     guard therefore adds the latest thinking as a closing system message, in this fallback and in a turn the
     cross-turn breaker runs without thinking (0.4.13). Before that, the model answered as if it had never thought.
   - Verified on a real 27-message opencode request: 28,575 tokens from
     `/tokenize` = 28,575 chat `prompt_tokens`.
   - An **engine self-check** runs at startup and whenever the engine's
     `capabilities_id` changes. `/tokenize` must agree with the chat endpoint and
     `/v1/completions` must accept the IDs. If it fails, or if the reasoning
     itself quotes special-token text (re-encoding it would not reproduce what
     the model generated), mode B re-asks with thinking off, and mode A goes from
     the nudge straight to a clean stop.
   - Thinking is decided **per attempt**, the way the engine reads the request:
     `chat_template_kwargs` first, then top-level keys. Effort counts only as a
     string. Whenever reasoning streams, a budget applies.
3. **Errors.** Once the engine has accepted a request, every later failure ends
   the turn cleanly with `finish_reason: stop` and a short note. That covers an
   HTTP error from a continuation, an error event in the stream, and a stream
   that ends without a finish. A dropped stream or an HTTP error would make the
   client retry the whole request from scratch. Under greedy decoding (a request
   with no temperature, or `default_sampling` left empty), the retry would repeat
   the same failure. Errors before the engine accepts the request are forwarded
   as-is.
   - An engine-side read error (connection reset, timeout, broken chunking) counts
     as an engine error, not a client disconnect. Before 0.4.0 the client stream
     was left without a finish, and opencode retries those.
   - A retry inside a turn (the thinking-off re-ask, the nudge) gets only the
     tokens left of the client's limit, counted over all attempts.
   - An unfinished or malformed calls block in a continuation is dropped
     (`tools/dropped_block`), never shown as raw markup; the finish stays
     `length`.
   - While a continuation holds text back, the guard sends its own SSE keepalive
     every 10 s (`guard_keepalive_s`), so a client that hung up is noticed.
4. **Empty answers** (0.4.4). A turn that stops naturally with no text and no
   tool call (seen twice in 2,974 logged turns: the thinking announced the next
   step, "Let's run.", and then the turn ended) never reaches the client as an
   empty answer. It goes through the mode A ladder with its own notes: a nudge
   retry, then a forced tool call (if the request has tools), then a clean stop
   with a note (`mode A`, `trigger: empty`). The same applies when a continuation
   after a budget cut comes back empty.
5. **Annotation.** Every response carries a `ds41_guard` field listing its
   interventions, and the engine's full `strix` receipt. After a continuation,
   `usage` reports the client's prompt and everything generated.
6. **Logs** go to `~/ds41-guard/logs`:
   - `turns-YYYYMMDD.jsonl`: per-turn metadata, including prefill and decode
     receipts, the guard `version`, a request `fingerprint` (the same fingerprint
     twice = a client retry), and `attempts[]`. That is one entry per engine call,
     with wall, `ttft_s` (≈ queue + prefill), chars and estimated tokens, so cut
     attempts are timed too.
   - Each turn record also has `sampling`: the sampling the engine received,
     after `default_sampling` and the seed policy.
   - `captures/`: gzip request and response for every turn with an
     intervention. Retention is 14 days or 2 GB.

## Configuration

The defaults live in `ds41_guard/config.py`. Override them with
`ds41_guard_config` in the host vars, which renders into `config.json`. The main
knobs:

| Key | Default | Notes |
|---|---|---|
| `budget_by_effort` | low 1536, medium 4096, high 6144, xhigh/max 8192 | Estimated tokens, at 3.5 chars/token |
| `thinking_budget` (request field) | – | Per-request override; removed before forwarding |
| `streak_cap_fraction` / `streak_cap_upper` | 0.95 / 1.10 | A history turn counts as capped when its reasoning is 0.95–1.10× the current cap. A cut lands at 1.000–1.001×, so longer reasoning was cut under a larger budget and doesn't trip the streak breaker (0.4.4) |
| `empty_answer_retry` | true | The empty-answer ladder above; notes in `empty_nudge_text` / `empty_nudge_text_no_tools` |
| `cut_transition` / `cut_transition_text` | `off` / "Considering the limited time, I have to give the answer now, based on the thinking so far." | `no_tools` or `always` appends the sentence to the cut thinking before `</think>` (not streamed to the client). A request field `cut_transition` overrides it per request; removed before forwarding (0.4.4) |
| `cut_thoughts_text` / `off_thoughts_text` | see `config.py` | The closing message that carries the thinking when a turn is answered with thinking off: after a cut without continuation / when the cross-turn breaker turns thinking off. `""` sends none (0.4.13) |
| `content_modal_count` / `content_short_run` | 8 / 16 (the run must also be < 50% unique) | Mode A thresholds; a hit must repeat on two consecutive checks |
| `backstop_ratio` / `backstop_window_chars` | 0.08 / 4000 | Shape-independent loop backstop |
| `reasoning_loop_unique_ratio` | 0.5 over 40 prose lines | Mode B early trigger |
| `repeat_threshold` | 3 consecutive identical tool turns | Mode C. A run ends at a user message or a text answer |
| `repeat_escalate_after` | 2 | After that many more repeats past the note, the turn runs with `tool_choice: "none"` and a final-answer note |
| `guard_keepalive_s` | 10 | Guard-side keepalive while a continuation holds text |
| `default_max_tokens` | 1024 | The engine's default when a request sets no limit. The launchers pin it (and thinking off) with `--default-max-tokens 1024 --default-thinking off`; from engine 9aab39ac the unpinned defaults are 16384 and thinking on |
| `default_sampling` | `{}` (deployed: `{"temperature": 1.0, "top_p": 1.0}`) | Sampling for a request that sets none of `temperature`, `top_p`, `top_k`, `min_p`, `seed`. Explicit client settings win, and a request that sets any one of them gets no defaults; for example, a request with only `top_p` stays greedy. Empty means greedy, the engine's own default. Continuations sample like the request they continue (0.4.1) |
| `retry_window_s` | 600 | Seed policy: a sampled request without a `seed` gets seed = how often the same request (by `fingerprint`) arrived within this window. That is 0 the first time, so turns are reproducible; a client's retry of a failed turn draws differently (0.4.3) |

## Tests

```
python3 -m unittest discover -s tests
```

- `tests/test_guard.py`: the DSML parser, the engine-mirrored thinking rules,
  the detectors (including false-positive cases), mode C, and the recovery
  state machine against a scripted fake engine.
- `tests/test_server.py`: a real guard HTTP server in front of a fake engine.
  It covers SSE ordering, usage gating, error paths after the stream has
  started, client disconnect, the non-stream response shape, request bodies,
  passthrough, the engine self-check, log pruning and config merging.

The tests that use real loop outputs read the uncommitted `loop-repro/`
fixtures and skip when they are absent. Live checks against the engine are in
`loop-repro/guard-exp/g1_live.py`.

## Known limits

- Think-tag leak recovery is calibrated on one day of real data: 212
  reasoning→content transitions, 22 leaks, 157 tags inside them. On that data it
  detects 22/22 leaks with 0 false triggers, and its close rule finds the model's
  own close in the 6 leaks that have one. Unusual phrasing may still misjudge a
  quote.
- The related engine bug where a visible answer QUOTES the calls marker cannot be
  fixed here. In streaming mode the rest of that answer never reaches the guard.
  This includes leaked thinking that quotes it: the engine's splitter matches
  `<｜DSML｜ calls>` anywhere in content, so even 0.3.x's leak recovery sees
  nothing after it (2026-11-24 19:04Z, ~28K tokens). The same applies to an
  oversized tool block in the chat path: the engine streams nothing in its tool
  phase. A silence watchdog is being evaluated.

- The budget is estimated at 3.5 chars per token, measured on English
  reasoning. CJK reasoning gets roughly 3× the intended budget.
- A non-stream client that disconnects is noticed only when the response is
  written, so the engine generates to completion.
- Mode C sees the history as the client sends it. magic-context's `§N§` tags
  and `[dropped §N§]` markers are handled; other context managers might
  rewrite it differently.

## Detector validation (2026-11-24)

Revalidated after the review fixes: on the 1,222 assistant text parts in the
current opencode history, neither the phrase detector nor the backstop fired.
The 41/41 real loop outputs are still caught by both (`test_real_loop_outputs`).
The figures below are from the first validation, which used a broader source.

- **Mode A:** 41/41 real looped payload outputs detected, at 581–1071 chars, well
  before the 2,048-token cap. On 17,505 real assistant texts from the local
  opencode history (all models) it fired 9 times, all on genuine loops from
  other models ("let's go" ×8, "I'll use edit" ×8).
- **Circular reasoning:** 62/16,923 reasoning blocks flagged. All are genuine
  loops ("I'll respond." ×39), including the real DS41 "stuck in a loop" session.
  A DS41 verification spiral (96% unique lines) is *not* flagged; the budget
  handles it.
