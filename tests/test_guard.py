"""Offline tests: DSML parser, detectors, and the recovery state machine (fake engine).

Large real fixtures (loop outputs, E3 forced-DSML outputs) are read from the
uncommitted loop-repro/ folder when present; those tests skip otherwise.
"""
import glob
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ds41_guard import config, detect, dsml, policy  # noqa: E402
from ds41_guard.prompt import CALLS_OPEN, DSML, END_THINK, chat_body_for_tokenize, escape_think_tags, thinking_settings  # noqa: E402
from ds41_guard.upstream import UpstreamError  # noqa: E402

REPRO = os.path.join(os.path.dirname(ROOT), "loop-repro")
CFG = config.load("/nonexistent")


def _load(path):
    with open(path) as fh:
        return json.load(fh)


LOOP_TEXT = ("The release is active. Let me verify the fix works.\n\n" +
             "Let me run it.\n\nRun.\n\nNow.\n\nExecuting.\n\n" * 20)

DSML_CALL = (f"\n\n<{DSML} calls>\n<{DSML} invoke name=\"bash\">\n"
             f"<{DSML} parameter name=\"command\" string=\"true\">ls -la</{DSML} parameter>\n"
             f"<{DSML} parameter name=\"timeout\" string=\"false\">30</{DSML} parameter>\n"
             f"</{DSML} invoke>\n</{DSML} calls>")


def invoke(name, params):
    body = "".join(f"<{DSML} parameter name=\"{k}\" string=\"{s}\">{v}</{DSML} parameter>\n"
                   for k, s, v in params)
    return f"<{DSML} invoke name=\"{name}\">\n{body}</{DSML} invoke>\n"


class TestDsml(unittest.TestCase):
    def test_parse_call(self):
        content, calls, ok = dsml.parse("Checking." + DSML_CALL)
        self.assertTrue(ok)
        self.assertEqual(content, "Checking.")
        self.assertEqual(calls[0]["function"]["name"], "bash")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "ls -la", "timeout": 30})

    def test_plain_text_passthrough(self):
        text = "The fix is applied. All checks pass.\n\nNo tool call needed here."
        content, calls, ok = dsml.parse(text)
        self.assertTrue(ok)
        self.assertEqual(content, text)
        self.assertIsNone(calls)

    def test_multiple_invokes_and_json_params(self):
        text = (f"Two calls.\n\n<{DSML} calls>\n" +
                invoke("read", [("path", "true", "/a <b> & c")]) +
                invoke("edit", [("opts", "false", '{"dry": true, "n": [1, 2]}'), ("ids", "false", "[3, 4]")]) +
                f"</{DSML} calls>")
        content, calls, ok = dsml.parse(text)
        self.assertTrue(ok)
        self.assertEqual(content, "Two calls.")
        self.assertEqual([c["function"]["name"] for c in calls], ["read", "edit"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "/a <b> & c"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]),
                         {"opts": {"dry": True, "n": [1, 2]}, "ids": [3, 4]})

    def test_malformed_is_content(self):
        bad = DSML_CALL.replace("</" + DSML + " invoke>\n", "")
        content, calls, ok = dsml.parse("x" + bad)
        self.assertFalse(ok)
        self.assertIsNone(calls)
        self.assertEqual(content, "x" + bad)

    def test_unfinished_block_is_content(self):
        text = "x" + DSML_CALL[: len(DSML_CALL) // 2]
        content, calls, ok = dsml.parse(text)
        self.assertFalse(ok)
        self.assertIsNone(calls)

    def test_safe_prefix_holds_partial_marker(self):
        t = "Answer text\n\n<" + DSML[:3]
        self.assertEqual(dsml.safe_content_prefix(t), len("Answer text"))
        self.assertEqual(dsml.safe_content_prefix("plain"), 5)

    def test_real_forced_dsml_outputs(self):
        files = sorted(glob.glob(os.path.join(REPRO, "guard-exp/results/e3[de]-*.json")))
        if not files:
            self.skipTest("E3 fixtures not present")
        for f in files:
            text = _load(f)["response"]["choices"][0]["text"]
            content, calls, ok = dsml.parse(dsml.CALLS_START + ">\n" + text)
            self.assertTrue(ok, f)
            self.assertEqual(calls[0]["function"]["name"], "bash")


class TestThinkingSettings(unittest.TestCase):
    """Must read the request exactly as the engine's render_chat_prompt() does."""

    def test_kwargs_then_top_level(self):
        self.assertEqual(thinking_settings({"chat_template_kwargs": {"enable_thinking": True,
                                                                     "reasoning_effort": "medium"}}),
                         (True, "medium"))
        self.assertEqual(thinking_settings({"enable_thinking": True, "reasoning_effort": "max"}), (True, "max"))
        self.assertEqual(thinking_settings({"chat_template_kwargs": {"enable_thinking": False},
                                            "enable_thinking": True}), (False, None))

    def test_engine_value_rules(self):
        self.assertEqual(thinking_settings({}), (False, None))  # default_thinking is false
        self.assertEqual(thinking_settings({"enable_thinking": "yes"}), (False, None))  # bool only
        self.assertEqual(thinking_settings({"enable_thinking": True, "reasoning_effort": 62}), (True, None))
        self.assertEqual(thinking_settings({"enable_thinking": True, "reasoning_effort": "minimal"}), (True, "low"))
        self.assertEqual(thinking_settings({"enable_thinking": True, "reasoning_effort": "none"}), (False, None))
        # "thinking" is not an engine alias
        self.assertEqual(thinking_settings({"chat_template_kwargs": {"thinking": True}}), (False, None))


class TestDetect(unittest.TestCase):
    def feed(self, text, step=7):
        d = detect.ContentLoopDetector(CFG)
        for i in range(0, len(text), step):
            if d.feed(text[i:i + step]):
                return True
        return d.feed("\n")

    def backstop(self, text, step=13):
        b = detect.RepetitionBackstop(CFG)
        return any(b.feed(text[i:i + step]) for i in range(0, len(text), step))

    def test_loop_fires(self):
        self.assertTrue(self.feed(LOOP_TEXT))

    def test_normal_text_does_not_fire(self):
        prose = ("I checked the config. The context value is stale: it says 147456 while the "
                 "launcher uses 251937. I will update both places and rerun the playbook.\n") * 3
        table = "| item | verdict |\n|---|---|\n" + "| a | correct |\n| b | incorrect |\n" * 15
        code = "```\n" + "}\n" * 60 + "```\n"
        steps = "".join(f"{i}. Check item {i} against the launcher.\n" for i in range(1, 40))
        for t in (prose, table, code, steps):
            self.assertFalse(self.feed(t), t[:60])

    def test_short_unique_lists_do_not_fire(self):
        # review findings: a final summary of short unique items is not a loop
        files = "Changed files:\n" + "".join(f"- `src/mod_{i}.py`\n" for i in range(20))
        flags = "".join(f"- `--flag-{i}`: OK\n" for i in range(18))
        sentences = "".join(f"Sentence number {i} is here. " for i in range(20)) + "\n"
        for t in (files, flags, sentences):
            self.assertFalse(self.feed(t), t[:60])

    def test_real_loop_outputs(self):
        files = glob.glob(os.path.join(REPRO, "experiments/raw/box-host1/home-user-loop-repro/results/*-t*.json"))
        if not files:
            self.skipTest("loop fixtures not present")
        for f in files:
            c = (_load(f).get("choices") or [{}])[0].get("message", {}).get("content") or ""
            if c:
                self.assertTrue(self.feed(c), f)
                self.assertTrue(self.backstop(c), f)

    def test_backstop_catches_loops_of_any_shape(self):
        loops = {
            "long sentence": "I will now run the full test suite to verify that the fix works. " * 200,
            "unpunctuated": "Run " * 2000,
            "table rows": "| a | b | ok |\n" * 600,  # >= window + step (two checks)
            "code fence": "```python\n" + "result = compute(value)\n" * 400,
        }
        for name, t in loops.items():
            self.assertFalse(self.feed(t) and name == "code fence")  # phrase detector skips code
            self.assertTrue(self.backstop(t), name)

    def test_backstop_spares_legitimate_structure(self):
        table = "".join(f"| src/module_{i}/file_{i * 7 % 13}.py | {i * 37 % 101} | OK |\n" for i in range(200))
        steps = "".join(f"{i}. Updated `config_{i}.yaml` to set timeout to {i * 3} seconds.\n" for i in range(150))
        with open(os.path.join(ROOT, "README.md")) as f:
            readme = f.read()
        for t in (table, steps, readme):
            self.assertFalse(self.backstop(t), t[:60])

    def test_circular_reasoning(self):
        circ = "Let me check the log.\nActually, I'll check the journal.\n" * 30
        spiral = "".join(f"{i}. `flag_{i}` is quoted correctly in the template; fine.\n" for i in range(60))
        self.assertTrue(detect.reasoning_is_circular(circ, CFG))
        self.assertFalse(detect.reasoning_is_circular(spiral, CFG))


def tool_turn(i, calls, results):
    """calls: [(name, args_dict)], results: [content] in call order."""
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}_{k}", "type": "function",
                 "function": {"name": n, "arguments": json.dumps(a)}} for k, (n, a) in enumerate(calls)]}] + \
           [{"role": "tool", "tool_call_id": f"c{i}_{k}", "content": r} for k, r in enumerate(results)]


class TestModeC(unittest.TestCase):
    CALLS = [("shell", {"command": "grep x"}), ("read", {"path": "/a"})]

    def test_three_consecutive_identical_turns(self):
        msgs = [{"role": "user", "content": "go"}]
        for i in range(2):
            msgs += tool_turn(i, self.CALLS, ["x found", "file a"])
        self.assertIsNone(detect.repeated_tool_turns(msgs, CFG))
        msgs += tool_turn(2, self.CALLS, ["x found", "file a"])
        self.assertEqual(detect.repeated_tool_turns(msgs, CFG), (3, ["read", "shell"]))
        msgs[-1] = dict(msgs[-1], content="file a changed")  # different result: not a loop
        self.assertIsNone(detect.repeated_tool_turns(msgs, CFG))

    def test_non_consecutive_repeats_do_not_count(self):
        # edit -> test -> edit -> test with unchanged test output is legitimate work
        msgs = [{"role": "user", "content": "fix it"}]
        for i in range(4):
            msgs += tool_turn(2 * i, [("edit", {"path": "a.py", "n": i})], ["ok"])
            msgs += tool_turn(2 * i + 1, [("bash", {"command": "pytest"})], ["1 failed"])
        self.assertIsNone(detect.repeated_tool_turns(msgs, CFG))

    def test_results_paired_with_their_calls(self):
        a = [("read", {"path": "/a"}), ("read", {"path": "/b"})]
        msgs = [{"role": "user", "content": "go"}]
        msgs += tool_turn(0, a, ["A", "B"])
        msgs += tool_turn(1, a, ["B", "A"])  # results swapped between calls
        msgs += tool_turn(2, a, ["A", "B"])
        self.assertIsNone(detect.repeated_tool_turns(msgs, CFG))
        # call order inside a turn does not matter when each call keeps its result
        msgs = [{"role": "user", "content": "go"}]
        for i in range(3):
            order = a if i % 2 == 0 else list(reversed(a))
            res = ["A", "B"] if i % 2 == 0 else ["B", "A"]
            msgs += tool_turn(i, order, res)
        self.assertEqual(detect.repeated_tool_turns(msgs, CFG)[0], 3)

    def test_magic_context_tags_and_drops(self):
        # opencode + cortexkit magic-context: every tool output carries a unique
        # "§N§ " tag; content may arrive as parts; old outputs become "[dropped §N§]"
        args = {"pattern": "opencode_default_model|vllm_base_url", "path": "ansible"}
        out = "ansible/roles/opencode/defaults/main.yaml:\n  Line 3: vllm_base_url: x"
        msgs = [{"role": "user", "content": "go"}]
        for i in range(3):
            msgs += tool_turn(i, [("grep", args)], [[{"type": "text", "text": f"§{101 + 2 * i}§ {out}"}]])
        self.assertEqual(detect.repeated_tool_turns(msgs, CFG), (3, ["grep"]))
        dropped = [{"role": "user", "content": "go"}]
        for i in range(3):
            dropped += tool_turn(i, [("grep", args)], [f"[dropped §{101 + 2 * i}§]"])
        self.assertIsNone(detect.repeated_tool_turns(dropped, CFG))


# ---------------- state machine with a fake engine ----------------
class FakeStream:
    def __init__(self, events):
        self.events, self.closed = events, False

    def __iter__(self):
        for e in self.events:
            if self.closed:
                return
            yield "data", e

    def close(self):
        self.closed = True


def chat_ev(delta=None, finish=None):
    return {"id": "chatcmpl-x", "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def comp_ev(text="", finish=None):
    return {"id": "cmpl-x", "choices": [{"index": 0, "text": text, "finish_reason": finish}]}


def usage_ev(prompt, completion, cached=0):
    return {"id": "x", "choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                                "total_tokens": prompt + completion,
                                                "prompt_tokens_details": {"cached_tokens": cached}}}


CHAT_IDS = [0, 11, 22, 33]


def text_ids(text):
    return [ord(ch) for ch in text]


class FakeUpstream:
    def __init__(self, scripts, tokenize_fails=False):
        self.scripts, self.calls = list(scripts), []
        self.tokenize_fails = tokenize_fails
        self.tokenized = []

    def stream(self, path, body):
        self.calls.append((path, body))
        script = self.scripts.pop(0)
        if isinstance(script, Exception):
            raise script
        return FakeStream(script)

    def tokenize_chat(self, body):
        if self.tokenize_fails:
            raise UpstreamError(404, b"no /tokenize")
        self.tokenized.append(body)
        return list(CHAT_IDS)

    def tokenize_text(self, text):
        return text_ids(text)


def chars(text, key, n=9):
    return [chat_ev({key: text[i:i + n]}) for i in range(0, len(text), n)]


BODY = {"model": "deepseek-v4.1-flash-tp2", "stream": True, "max_tokens": 32768,
        "messages": [{"role": "user", "content": "Run the check."}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]}
THINK_LOW = dict(BODY, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
TOOL_CALL = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
SPIRAL = "".join(f"{i}. item {i} checked against the launcher; fine.\n" for i in range(2000))
LOOP = chars(LOOP_TEXT, "content") + [chat_ev(finish="length")]
FORCED = DSML_CALL.split(CALLS_OPEN + "\n", 1)[1]


def run(body, scripts, engine=True, cfg=None, **kw):
    up = FakeUpstream(scripts, **kw)
    t = policy.Turn(body, cfg or CFG, up, lambda: engine)
    return t, list(t.run()), up


def actions(t):
    return [i.get("action") or i.get("path") or i.get("mode") for i in t.interventions]


class TestPolicy(unittest.TestCase):
    def test_clean_turn_passthrough(self):
        t, ev, up = run(BODY, [[chat_ev({"content": "Done."}), chat_ev({"tool_calls": [TOOL_CALL]}),
                                chat_ev(finish="tool_calls")]])
        self.assertEqual(t.interventions, [])
        self.assertIn(("content", "Done."), ev)
        self.assertIn(("tool_calls", [TOOL_CALL]), ev)
        self.assertEqual(ev[-1], ("finish", "tool_calls"))
        self.assertEqual(len(up.calls), 1)

    def test_content_loop_nudge_recovers(self):
        t, ev, up = run(BODY, [LOOP, [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")]])
        self.assertEqual(actions(t), ["nudge"])
        sent = "".join(v for k, v in ev if k == "content")
        self.assertNotIn("Executing.\n\nLet me run it.\n\nRun.\n\nNow.\n\nExecuting.", sent)
        self.assertEqual(up.calls[1][1]["messages"][-1], {"role": "system", "content": CFG["nudge_text"]})
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_loop_twice_then_forced_dsml(self):
        t, ev, up = run(BODY, [LOOP, LOOP, [comp_ev(FORCED), comp_ev(finish="stop")]])
        self.assertEqual(actions(t), ["nudge", "forced_dsml"])
        path, cbody = up.calls[2]
        self.assertEqual(path, "/v1/completions")
        # thinking off: the engine's chat prompt already ends with </think>
        self.assertEqual(cbody["prompt"], CHAT_IDS + text_ids(CALLS_OPEN + "\n"))
        # the forced step builds on the nudged request (D-18)
        self.assertEqual(up.tokenized[0]["messages"][-1]["content"], CFG["nudge_text"])
        calls = [v for k, v in ev if k == "tool_calls"]
        self.assertEqual(calls[0][0]["function"]["name"], "bash")
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_forced_dsml_failure_aborts(self):
        t, ev, up = run(BODY, [LOOP, LOOP, [comp_ev("not a call at all"), comp_ev(finish="stop")]])
        self.assertEqual(actions(t), ["nudge", "forced_dsml", "abort"])
        self.assertIn(("content", policy.R3_MESSAGE), ev)
        self.assertEqual(ev[-1], ("finish", "stop"))

    def test_forced_dsml_parameter_loop_hits_backstop(self):
        looping = (f"<{DSML} invoke name=\"bash\">\n<{DSML} parameter name=\"command\" string=\"true\">"
                   + "echo again; " * 2000)
        t, ev, up = run(BODY, [LOOP, LOOP, [comp_ev(looping[i:i + 50]) for i in range(0, len(looping), 50)]
                               + [comp_ev(finish="length")]])
        self.assertEqual(actions(t), ["nudge", "forced_dsml", "abort"])
        leaked = "".join(v for k, v in ev if k == "content")
        self.assertNotIn(DSML, leaked)  # the looping block never reaches the client
        self.assertNotIn("echo again", leaked)
        self.assertFalse(any(k == "tool_calls" for k, _ in ev))

    def test_loop_without_engine_check_aborts_gracefully(self):
        t, ev, up = run(BODY, [LOOP, LOOP], engine=False)
        self.assertEqual(actions(t), ["nudge", "abort"])
        self.assertEqual(ev[-1], ("finish", "stop"))
        self.assertIn(("content", policy.R3_MESSAGE), ev)

    def test_no_tools_request_gets_neutral_nudge_and_no_forced_call(self):
        body = {k: v for k, v in BODY.items() if k != "tools"}
        t, ev, up = run(body, [LOOP, LOOP])
        self.assertEqual(actions(t), ["nudge", "abort"])
        self.assertEqual(up.calls[1][1]["messages"][-1]["content"], CFG["nudge_text_no_tools"])
        t, ev, up = run(dict(BODY, tool_choice="none"), [LOOP, LOOP])
        self.assertEqual(actions(t), ["nudge", "abort"])

    def test_max_retries(self):
        cfg = dict(CFG, max_retries=0)
        t, ev, up = run(BODY, [LOOP], cfg=cfg)
        self.assertEqual(actions(t), ["abort"])
        cfg = dict(CFG, max_retries=1)
        t, ev, up = run(BODY, [LOOP, LOOP], cfg=cfg)
        self.assertEqual(actions(t), ["nudge", "abort"])

    def test_budget_cut_continues_to_answer(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Verdict: all good."), comp_ev(DSML_CALL), comp_ev(finish="stop"),
                                     usage_ev(9000, 120, cached=4)]])
        b = [i for i in t.interventions if i["mode"] == "B"][0]
        self.assertEqual((b["trigger"], b["path"]), ("budget", "continuation"))
        self.assertLessEqual(b["est_tokens"], 1536 + 20)
        path, cbody = up.calls[1]
        self.assertEqual(path, "/v1/completions")
        reasoning = "".join(v for k, v in ev if k == "reasoning")
        self.assertEqual(cbody["prompt"], CHAT_IDS + text_ids(reasoning + "\n\n" + END_THINK))
        # /tokenize gets the chat request without generation fields
        self.assertNotIn("stream", up.tokenized[0])
        content = "".join(v for k, v in ev if k == "content")
        self.assertEqual(content, "Verdict: all good.")
        self.assertNotIn(DSML, content)
        self.assertEqual(ev[-1], ("finish", "tool_calls"))
        # usage reports the client's prompt, not the continuation's
        self.assertEqual(t.usage["prompt_tokens"], len(CHAT_IDS))
        self.assertGreater(t.usage["completion_tokens"], 120)

    def test_budget_cut_without_tokens_retries_thinking_off(self):
        for kw in ({"engine": False}, {"tokenize_fails": True}):
            t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                        [chat_ev({"content": "Answer."}), chat_ev(finish="stop")]], **kw)
            self.assertEqual(t.interventions[0]["path"], "nothink", kw)
            self.assertFalse(up.calls[1][1]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(ev[-1], ("finish", "stop"))

    def test_special_text_in_reasoning_uses_nothink(self):
        spiral = "".join(f"{i}. the template emits <｜Assistant｜> here; fine.\n" for i in range(500))
        t, ev, up = run(THINK_LOW, [chars(spiral, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["path"], "nothink")

    def test_special_text_in_messages_still_continues(self):
        # the engine renders and tokenizes the messages itself: special-token text in a
        # tool result (e.g. the template file) no longer forces the costly nothink path
        body = dict(THINK_LOW, messages=THINK_LOW["messages"] + [
            {"role": "user", "content": 'The template has {%- set IMG = "<｜deepseek_image｜>" -%} in it.'}])
        t, ev, up = run(body, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                               [comp_ev("Answer."), comp_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["path"], "continuation")

    def test_nothink_then_loop_nudges_with_thinking_off(self):
        # review F1: the nudge retry must keep the nothink attempt's thinking mode
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    LOOP,
                                    [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")]],
                        engine=False)
        self.assertEqual(actions(t), ["nothink", "nudge"])
        nudged = up.calls[2][1]
        self.assertFalse(nudged["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(nudged["messages"][-1]["content"], CFG["nudge_text"])
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_reasoning_always_has_a_budget(self):
        # review F1: even if an attempt streams reasoning it was not expected to, the
        # budget applies (no unbounded thinking on any path)
        t, ev, up = run(BODY, [chars(SPIRAL * 2, "reasoning_content", 40) + [chat_ev(finish="length")],
                               [comp_ev("Answer."), comp_ev(finish="stop")]])
        b = t.interventions[0]
        self.assertEqual((b["mode"], b["trigger"], b["budget"]), ("B", "budget", CFG["budget_default"]))
        self.assertLess(sum(len(v) for k, v in ev if k == "reasoning"),
                        (CFG["budget_default"] + 50) * CFG["chars_per_token"])

    def test_continuation_loop_then_nudge_then_forced(self):
        cont_loop = [comp_ev(LOOP_TEXT[i:i + 9]) for i in range(0, len(LOOP_TEXT), 9)] + [comp_ev(finish="length")]
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    cont_loop,
                                    chars("short thought", "reasoning_content") + LOOP,
                                    [comp_ev(FORCED), comp_ev(finish="stop")]])
        self.assertEqual(actions(t), ["continuation", "nudge", "forced_dsml"])
        self.assertGreater(t.interventions[1]["discarded_chars"], 0)  # D-17: the continuation's held text
        cbody = up.calls[3][1]
        self.assertEqual(cbody["prompt"], CHAT_IDS + text_ids("short thought\n\n" + END_THINK + CALLS_OPEN + "\n"))
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_top_level_thinking_gets_its_budget(self):
        body = dict(BODY, enable_thinking=True, reasoning_effort="low")
        t, ev, up = run(body, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                               [comp_ev("Answer."), comp_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["budget"], CFG["budget_by_effort"]["low"])

    def test_circular_reasoning_cut(self):
        circ = "Let me check the log.\nActually, I'll check the journal.\n" * 80
        t, ev, up = run(THINK_LOW, [chars(circ, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Answer."), comp_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["trigger"], "circular")

    def test_thinking_off_sentence_loop_hits_backstop(self):
        text = "I will now run the full test suite to verify that the fix works.\n" * 300
        t, ev, up = run(BODY, [chars(text, "content", 30) + [chat_ev(finish="length")],
                               [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")]])
        self.assertEqual(actions(t), ["nudge"])
        self.assertLess(sum(len(v) for k, v in ev if k == "content"), 9000)

    def test_engine_error_event_raises(self):
        err = {"error": {"message": "constraint selection failed", "type": "server_error"}}
        with self.assertRaises(UpstreamError):
            run(BODY, [[chat_ev({"content": "partial"}), err, chat_ev(finish="stop")]])

    def test_stream_without_finish_raises(self):
        with self.assertRaises(UpstreamError):
            run(BODY, [[chat_ev({"content": "partial"})]])

    def test_completions_length_with_calls_stays_length(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev(DSML_CALL), comp_ev(finish="length")]])
        self.assertEqual(ev[-1], ("finish", "length"))

    def test_long_single_line_is_released(self):
        line = "word " * 1000  # 5000 chars, no newline
        t, ev, up = run(BODY, [chars(line, "content", 50)[:60] + [chat_ev(finish="stop")]])
        firsts = [i for i, (k, _) in enumerate(ev) if k == "content"]
        self.assertTrue(firsts and firsts[0] < len(ev) - 2)  # released before the finish

    def test_thinking_budget_field(self):
        done = [chat_ev({"content": "Done."}), chat_ev(finish="stop")]
        t, ev, up = run(dict(BODY, thinking_budget=100), [done])
        self.assertNotIn("thinking_budget", up.calls[0][1])
        self.assertEqual(t.budget, 100)
        t, ev, up = run(dict(BODY, thinking_budget=True), [list(done)])
        self.assertEqual(t.budget, CFG["budget_default"])  # a bool is not a budget

    def test_max_tokens_precedence(self):
        t = policy.Turn(dict(BODY, max_tokens=100, max_completion_tokens=5000), CFG, None, lambda: True)
        self.assertEqual(t._max_tokens(), 5000)
        t = policy.Turn({k: v for k, v in BODY.items() if k != "max_tokens"}, CFG, None, lambda: True)
        self.assertEqual(t._max_tokens(), CFG["default_max_tokens"])

    # ---- think-tag leak recovery (DS41 quotes `</think>` while thinking) ----
    def test_leak_reclassified_until_genuine_close(self):
        reasoning = 'Reading dsml.py. The docstring says "Parse raw text (after'
        leaked = ') into calls". So the guard passes post-think text. Good.\n\nI have enough.'
        answer = "§5§ The parser expects the text after the thinking block."
        stream = (chars(reasoning, "reasoning_content", 7) + chars(leaked + END_THINK + answer, "content", 5)
                  + [chat_ev(finish="stop")])
        t, ev, up = run(THINK_LOW, [stream])
        r = "".join(v for k, v in ev if k == "reasoning")
        c = "".join(v for k, v in ev if k == "content")
        self.assertEqual(c, answer)
        self.assertIn('(after </ think>) into calls"', r)  # the quoted tag, defused
        self.assertTrue(r.endswith("I have enough."))
        self.assertNotIn(END_THINK, r)
        self.assertEqual((t.interventions[0]["mode"], t.interventions[0]["quotes"]), ("leak", 1))
        self.assertEqual(ev[-1], ("finish", "stop"))
        self.assertEqual(len(up.calls), 1)

    def test_leak_open_at_finish_continues(self):
        reasoning = "The engine splits at `"
        leaked = END_THINK + "`, so a quote ends the thinking. And `" + END_THINK + "` again later."
        stream = chars(reasoning, "reasoning_content") + chars(leaked, "content", 6) + [chat_ev(finish="stop")]
        t, ev, up = run(THINK_LOW, [stream, [comp_ev("Answer."), comp_ev(finish="stop")]])
        self.assertEqual([i["mode"] for i in t.interventions], ["leak", "B"])
        self.assertEqual((t.interventions[1]["trigger"], t.interventions[1]["path"]), ("leak_open", "continuation"))
        r = "".join(v for k, v in ev if k == "reasoning")
        path, cbody = up.calls[1]
        self.assertEqual(path, "/v1/completions")
        # quoted tags never re-enter the prompt as real end-of-thinking tokens
        self.assertEqual(cbody["prompt"], CHAT_IDS + text_ids(escape_think_tags(r) + "\n\n" + END_THINK))
        self.assertEqual("".join(v for k, v in ev if k == "content"), "Answer.")

    def test_leak_then_tool_call(self):
        stream = (chars("Check the handling of `", "reasoning_content") +
                  chars(END_THINK + "` in the parser, then read it.", "content", 4) +
                  [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")])
        t, ev, up = run(THINK_LOW, [stream])
        self.assertIn(("tool_calls", [TOOL_CALL]), ev)
        self.assertEqual("".join(v for k, v in ev if k == "content"), "")
        self.assertEqual(t.interventions[0]["mode"], "leak")
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_leaked_thinking_counts_toward_budget(self):
        stream = (chars("The tag `", "reasoning_content") +
                  chars(END_THINK + "` matters. " + SPIRAL, "content", 40) + [chat_ev(finish="length")])
        t, ev, up = run(THINK_LOW, [stream, [comp_ev("Answer."), comp_ev(finish="stop")]])
        self.assertEqual([i["mode"] for i in t.interventions], ["leak", "B"])
        self.assertEqual(t.interventions[1]["trigger"], "budget")
        self.assertLess(sum(len(v) for k, v in ev if k == "reasoning"),
                        (CFG["budget_by_effort"]["low"] + 50) * CFG["chars_per_token"])

    def test_normal_answers_after_thinking_untouched(self):
        for reasoning, content in (("Let me answer.", "§5§ The answer is 42."), ("Reply ok.", "ok"),
                                   ("Done thinking.", "- item one\n- item two")):
            t, ev, up = run(THINK_LOW, [chars(reasoning, "reasoning_content") + chars(content, "content", 3)
                                        + [chat_ev(finish="stop")]])
            self.assertEqual(t.interventions, [], content)
            self.assertEqual("".join(v for k, v in ev if k == "content"), content)

    def test_continues_quote_rule(self):
        cq = detect.continues_quote
        self.assertTrue(cq('says "after', ") into content"))
        self.assertTrue(cq("in parallel.", '§63§ "` (no leading space)'))
        self.assertTrue(cq("raw output text after", "presumably the caller strips it"))
        # live misses under 0.3.0: openers "(" and "?" after a mid-sentence break
        self.assertTrue(cq("Python's parse takes text after", "(per docstring) so no reasoning handling."))
        self.assertTrue(cq("the raw completion text — does it include", "? In policy.py, the completions path"))
        self.assertFalse(cq("Let me check.", "(Note: answer follows.)"))  # after a sentence end: normal
        self.assertFalse(cq("Reply ok.", "ok"))
        self.assertFalse(cq("Let me look.", "§5§ The answer"))
        self.assertIsNone(cq("x", "§1"))
        self.assertIsNone(cq("x", "  "))
        # 0.4.11: a reply that opens with an inline-code span is not a cut quote (7 false reroutes, 2026-12-19)
        for r, c in (("Let me look.", "§477§ `egl-wayland` is installed (`libnvidia`)."),
                     ("Let me edit.", "§521§ `eglChooseConfig` returned **0**."),
                     ("latform, const EGLExtPlatform ", "§530§ `extensions=` includes **x**"),
                     ("Done.", '§2§ "quoted" word first')):
            self.assertFalse(cq(r, c), c)
        self.assertIsNone(cq("Let me look.", "§5§ `"))
        self.assertTrue(cq("he said `after", "`, then more"))  # a closing run is still a cut quote
        self.assertTrue(cq("```\ncode", "``` and the rest"))  # a fence closing an open block
        self.assertFalse(cq("Let me look.", "```python\nx = 1\n```"))  # a fence opening a fresh answer
        f = os.path.join(REPRO, "guard-exp/fixtures/transitions-20261124.json")
        if os.path.exists(f):  # 212 real transitions, 22 hand-checked leaks
            T = _load(f)
            hits = sum(1 for x in T if cq(x["reasoning_tail"], x["content_head"]))
            self.assertEqual(hits, 22)

    # ---- cross-turn thinking runaway (streak of capped turns in the history) ----
    def _history(self, reasoning_lens):
        msgs = [{"role": "user", "content": "go"}]
        for i, n in enumerate(reasoning_lens):
            msgs += [{"role": "assistant", "content": "", "reasoning_content": "r" * n, "tool_calls": [
                         {"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": json.dumps({"p": i})}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": f"out {i}"}]
        return msgs

    def test_streak_runs_turn_thinking_off(self):
        cap = int(CFG["budget_by_effort"]["low"] * CFG["chars_per_token"])
        body = dict(THINK_LOW, messages=self._history([800, cap, cap]))
        t, ev, up = run(body, [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["trigger"], "streak")
        self.assertFalse(up.calls[0][1]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(len(up.calls), 1)  # no capped thinking first

    def test_streak_probes_after_thinking_off_turns(self):
        cap = int(CFG["budget_by_effort"]["low"] * CFG["chars_per_token"])
        body = dict(THINK_LOW, messages=self._history([cap, cap, 0, 0, 0]))
        t, ev, up = run(body, [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions, [])
        self.assertTrue(up.calls[0][1]["chat_template_kwargs"]["enable_thinking"])
        body = dict(THINK_LOW, messages=self._history([cap, cap, 0, 0]))  # not yet: still off
        t, ev, up = run(body, [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["trigger"], "streak")

    def test_no_streak_for_normal_thinking(self):
        cap = int(CFG["budget_by_effort"]["low"] * CFG["chars_per_token"])
        for lens in ([800, 1200, 900], [cap, 800, 900], [cap]):
            body = dict(THINK_LOW, messages=self._history(lens))
            t, ev, up = run(body, [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
            self.assertEqual(t.interventions, [], lens)
        # a thinking-off request never gets the intervention
        body = dict(BODY, messages=self._history([cap, cap, cap]))
        t, ev, up = run(body, [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions, [])

    def test_mode_c_note(self):
        msgs = [{"role": "user", "content": "go"}]
        for i in range(3):
            msgs += tool_turn(i, [("shell", {"command": "ls"})], ["same"])
        t, ev, up = run(dict(BODY, messages=msgs), [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["mode"], "C")
        self.assertIn("in a row", up.calls[0][1]["messages"][-1]["content"])


class TestReview0251125(unittest.TestCase):
    """Fixes from the 2026-11-25 test-plan review (guard 0.4.0)."""
    CALL = [("shell", {"command": "ls"})]

    def _repeats(self, n):
        msgs = [{"role": "user", "content": "go"}]
        for i in range(n):
            msgs += tool_turn(i, self.CALL, ["same"])
        return msgs

    def test_mode_c_run_ends_at_answer_or_user_message(self):
        msgs = self._repeats(3)
        self.assertIsNotNone(detect.repeated_tool_turns(msgs, CFG))
        after_answer = msgs + [{"role": "assistant", "content": "Done: the listing is unchanged."}]
        self.assertIsNone(detect.repeated_tool_turns(after_answer, CFG))
        after_user = msgs + [{"role": "user", "content": "Your last response hit the output token limit."}]
        self.assertIsNone(detect.repeated_tool_turns(after_user, CFG))
        # a new run after the user message counts on its own
        again = after_user + tool_turn(9, self.CALL, ["same"])
        self.assertIsNone(detect.repeated_tool_turns(again, CFG))

    def test_mode_c_escalates_to_no_tools(self):
        t, ev, up = run(dict(BODY, messages=self._repeats(4)), [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0].get("action"), None)  # 4 repeats: still the note
        self.assertNotIn("tool_choice", up.calls[0][1])
        t, ev, up = run(dict(BODY, messages=self._repeats(5)), [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["action"], "no_tools")
        sent = up.calls[0][1]
        self.assertEqual(sent["tool_choice"], "none")
        self.assertIn("disabled for this turn", sent["messages"][-1]["content"])

    def test_nothink_retry_gets_only_the_remaining_tokens(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [chat_ev({"content": "Answer."}), chat_ev(finish="stop")]], engine=False)
        retry = up.calls[1][1]
        spent = sum(len(v) for k, v in ev if k == "reasoning")
        self.assertNotIn("max_tokens", retry)
        self.assertAlmostEqual(retry["max_completion_tokens"], 32768 - spent / 3.5, delta=20)

    def test_nudge_retry_gets_only_the_remaining_tokens(self):
        t, ev, up = run(BODY, [LOOP, [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")]])
        self.assertLess(up.calls[1][1]["max_completion_tokens"], 32768)

    def test_cut_calls_block_in_continuation_is_dropped_not_shown(self):
        half = DSML_CALL[: len(DSML_CALL) // 2]
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Writing the report now."), comp_ev(half), comp_ev(finish="length")]])
        content = "".join(v for k, v in ev if k == "content")
        self.assertEqual(content, "Writing the report now.")
        self.assertNotIn(DSML, content)
        self.assertIn("dropped_block", actions(t))
        self.assertEqual(ev[-1], ("finish", "length"))

    def test_attempt_log_has_timing_per_call(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Verdict."), comp_ev(finish="stop")]])
        self.assertEqual([(a["call"], a["outcome"]) for a in t.attempt_log],
                         [("chat", "budget"), ("completions", "done")])
        for a in t.attempt_log:
            self.assertIsNotNone(a["ttft_s"])
            self.assertGreater(a["est_tokens"], 0)

    def test_guard_keepalive_while_holding_a_calls_block(self):
        cfg = json.loads(json.dumps(CFG))
        cfg["guard_keepalive_s"] = 1e-9
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Ok."), comp_ev(DSML_CALL[:30]), comp_ev(DSML_CALL[30:]),
                                     comp_ev(finish="stop")]], cfg=cfg)
        self.assertIn(("comment", ": keepalive"), ev)
        self.assertEqual(ev[-1], ("finish", "tool_calls"))


class TestSampling(unittest.TestCase):
    def test_continuation_samples_like_the_request(self):
        body = dict(THINK_LOW, temperature=1.0, top_p=1.0, seed=7)
        t, ev, up = run(body, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                               [comp_ev("Verdict."), comp_ev(finish="stop")]])
        comp = up.calls[1][1]
        self.assertEqual((comp["temperature"], comp["top_p"], comp["seed"]), (1.0, 1.0, 7))
        self.assertEqual(up.calls[0][1]["temperature"], 1.0)  # the chat request is forwarded unchanged

    def test_default_sampling_fills_only_requests_without_settings(self):
        cfg = json.loads(json.dumps(CFG))
        cfg["default_sampling"] = {"temperature": 1.0, "top_p": 1.0}
        t, ev, up = run(BODY, [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]], cfg=cfg)
        self.assertEqual((up.calls[0][1]["temperature"], up.calls[0][1]["top_p"]), (1.0, 1.0))
        explicit = dict(BODY, temperature=0)  # an explicit greedy request stays greedy
        t, ev, up = run(explicit, [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]], cfg=cfg)
        self.assertEqual(up.calls[0][1]["temperature"], 0)
        self.assertNotIn("top_p", up.calls[0][1])

    def test_tokenize_body_drops_every_sampling_key(self):
        # 0.4.5: /tokenize sees the chat request without generation fields; min_p was missing
        body = dict(BODY, **{k: 1 for k in policy.SAMPLING_KEYS})
        tok = chat_body_for_tokenize(body)
        self.assertFalse([k for k in policy.SAMPLING_KEYS if k in tok])
        self.assertEqual(tok["messages"], BODY["messages"])

    def test_greedy_request_continues_greedy(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("Verdict."), comp_ev(finish="stop")]])
        self.assertFalse(any(k in up.calls[1][1] for k in policy.SAMPLING_KEYS))


class TestReceipts(unittest.TestCase):
    def test_one_receipt_per_engine_call(self):
        st = {"prefill_ms": 5.0, "decode_ms": 9.0, "decode_tokens_per_second": 50.0}
        fin = dict(chat_ev(finish="stop"), strix=st)
        use = dict(usage_ev(10, 2), strix=st)
        t, ev, up = run(BODY, [[chat_ev({"content": "ok"}), fin, use]])
        self.assertEqual(len(t.receipts), 1)
        self.assertEqual(t.usage["completion_tokens"], 2)


class TestSeedAndFields(unittest.TestCase):
    def test_seed_is_the_retry_index_for_sampled_requests(self):
        cfg = json.loads(json.dumps(CFG))
        cfg["default_sampling"] = {"temperature": 1.0, "top_p": 1.0}
        for idx in (0, 2):
            up = FakeUpstream([[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
            t = policy.Turn(BODY, cfg, up, lambda: True, retry_index=idx)
            list(t.run())
            sent = up.calls[0][1]
            self.assertEqual((sent["temperature"], sent["seed"]), (1.0, idx))
        # greedy requests get no seed; a client seed is kept
        t, ev, up = run(BODY, [[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
        self.assertNotIn("seed", up.calls[0][1])
        up = FakeUpstream([[chat_ev({"content": "ok"}), chat_ev(finish="stop")]])
        list(policy.Turn(dict(BODY, temperature=0.7, seed=42), cfg, up, lambda: True, retry_index=3).run())
        self.assertEqual(up.calls[0][1]["seed"], 42)

    def test_repeat_counter(self):
        from ds41_guard.server import RepeatCounter
        rc = RepeatCounter(600)
        self.assertEqual([rc.seen("a"), rc.seen("a"), rc.seen("b"), rc.seen("a")], [0, 1, 0, 2])
        rc.window = 0
        self.assertEqual(rc.seen("a"), 0)

    def test_receipt_carries_draft_acceptance_and_call_usage(self):
        st = {"prefill_ms": 5.0, "decode_ms": 9.0, "decode_tokens_per_second": 50.0,
              "sampling_receipt": {"accepted": 15, "rejected": 7, "drafts": 0, "seed": 0}}
        t, ev, up = run(BODY, [[chat_ev({"tool_calls": [TOOL_CALL]}), dict(chat_ev(finish="tool_calls"), strix=st),
                                dict(usage_ev(100, 20, cached=60), strix=st)]])
        r = t.receipts[0]
        self.assertEqual((r["draft_accepted"], r["draft_rejected"]), (15, 7))
        self.assertEqual(r["usage"], {"prompt": 100, "completion": 20, "cached": 60})
        self.assertEqual(t.tool_args_chars, len(TOOL_CALL["function"]["arguments"]))


class TestMediaRequests(unittest.TestCase):
    """Image parts: the engine's chat prompt then holds virtual ids that /v1/completions cannot take."""

    IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

    def test_has_media(self):
        from ds41_guard.prompt import has_media
        self.assertTrue(has_media({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, self.IMG]}]}))
        self.assertFalse(has_media({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}))
        self.assertFalse(has_media({"messages": [{"role": "user", "content": "hi"}]}))
        self.assertFalse(has_media({}))


if __name__ == "__main__":
    unittest.main()


class TestThoughtsAreKept(unittest.TestCase):
    """0.4.13: with thinking off the engine drops all earlier thinking, so the guard sends the latest along as text."""
    IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    PICTURE = dict(THINK_LOW, messages=[{"role": "user", "content": [{"type": "text", "text": "look"}, IMG]}])
    CUT = chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")]
    ANSWER = [chat_ev({"content": "Answer."}), chat_ev(finish="stop")]

    def streak(self, last=""):
        cap = CFG["budget_by_effort"]["low"] * CFG["chars_per_token"]
        old = ("so the next step is to patch the file. " * 5000)[:int(cap)]
        msgs = [{"role": "user", "content": "go"}]
        for r in [old, old] + ([last] if last else []):
            msgs += [{"role": "assistant", "content": "step", "reasoning_content": r}, {"role": "user", "content": "on"}]
        return dict(THINK_LOW, messages=msgs)

    def test_cut_with_a_picture_sends_the_cut_thinking(self):
        body = json.loads(json.dumps(self.PICTURE))
        t, ev, up = run(body, [self.CUT, self.ANSWER])
        self.assertEqual(t.interventions[0]["path"], "nothink")
        again = up.calls[1][1]
        self.assertFalse(again["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(again["messages"][:-1], self.PICTURE["messages"])
        self.assertEqual(again["messages"][-1]["role"], "system")
        self.assertIn("<unfinished_thinking>\n" + SPIRAL[:60], again["messages"][-1]["content"])
        self.assertIn(("content", "Answer."), ev)

    def test_think_tags_in_the_thinking_are_defused(self):
        t, ev, up = run(self.PICTURE, [chars("The file has </think> in it. " + SPIRAL, "reasoning_content", 40)
                                       + [chat_ev(finish="length")], self.ANSWER])
        self.assertNotIn("</think>", up.calls[1][1]["messages"][-1]["content"])

    def test_breaker_sends_the_latest_thinking_with_its_own_text(self):
        t, ev, up = run(self.streak("short last thought"), [self.ANSWER])
        self.assertEqual(t.interventions[0]["trigger"], "streak")
        note = up.calls[0][1]["messages"][-1]
        self.assertEqual(note["role"], "system")
        self.assertIn("<latest_thinking>\nshort last thought\n</latest_thinking>", note["content"])
        self.assertIn("do not do it again", note["content"])

    def test_an_empty_text_sends_nothing(self):
        cfg = dict(CFG, cut_thoughts_text="", off_thoughts_text="")
        t, ev, up = run(self.PICTURE, [self.CUT, self.ANSWER], cfg=cfg)
        self.assertEqual(up.calls[1][1]["messages"], self.PICTURE["messages"])
        body = self.streak()
        t, ev, up = run(body, [self.ANSWER], cfg=cfg)
        self.assertEqual(len(up.calls[0][1]["messages"]), len(body["messages"]))


class TestGuard044(unittest.TestCase):
    """0.4.4 (2026-11-26): empty-answer recovery, streak bound, cut transition."""
    THINK = chars("Let me verify with the real code by calling parse on a sample. Let's run.", "reasoning_content")

    def test_empty_answer_nudges_then_recovers(self):
        t, ev, up = run(THINK_LOW, [self.THINK + [chat_ev(finish="stop"), usage_ev(100, 30)],
                                    [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="tool_calls")]])
        self.assertEqual([(i["mode"], i.get("trigger"), i["action"]) for i in t.interventions],
                         [("A", "empty", "nudge")])
        nudge = up.calls[1][1]["messages"][-1]
        self.assertEqual((nudge["role"], nudge["content"]), ("system", CFG["empty_nudge_text"]))
        self.assertEqual(ev[-1], ("finish", "tool_calls"))
        self.assertNotIn(("finish", "stop"), ev)  # the empty stop never reaches the client
        self.assertEqual(t.attempt_log[0]["outcome"], "empty")

    def test_empty_twice_then_forced_dsml(self):
        t, ev, up = run(THINK_LOW, [self.THINK + [chat_ev(finish="stop")], [chat_ev(finish="stop")],
                                    [comp_ev(FORCED), comp_ev(finish="stop")]])
        self.assertEqual(actions(t), ["nudge", "forced_dsml"])
        self.assertTrue(all(i.get("trigger") == "empty" for i in t.interventions))
        self.assertEqual(ev[-1], ("finish", "tool_calls"))

    def test_empty_without_tools_ends_with_a_clear_note(self):
        body = dict(THINK_LOW, tools=None)
        t, ev, up = run(body, [[chat_ev(finish="stop")], [chat_ev(finish="stop")]])
        self.assertEqual(actions(t), ["nudge", "abort"])
        self.assertEqual(up.calls[1][1]["messages"][-1]["content"], CFG["empty_nudge_text_no_tools"])
        self.assertIn(("content", policy.R3_EMPTY), ev)
        self.assertEqual(ev[-1], ("finish", "stop"))

    def test_empty_continuation_after_a_cut_is_retried(self):
        t, ev, up = run(THINK_LOW, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                                    [comp_ev("\n"), comp_ev(finish="stop")],
                                    [chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(actions(t), ["continuation", "nudge"])
        self.assertEqual(t.interventions[1]["trigger"], "empty")
        self.assertIn(("content", "Answer."), ev)

    def test_empty_answer_retry_can_be_turned_off(self):
        cfg = dict(CFG, empty_answer_retry=False)
        t, ev, up = run(THINK_LOW, [self.THINK + [chat_ev(finish="stop")]], cfg=cfg)
        self.assertEqual(t.interventions, [])
        self.assertEqual(ev[-1], ("finish", "stop"))

    def test_answers_and_tool_calls_are_not_empty(self):
        for script in ([chat_ev({"content": "Answer."}), chat_ev(finish="stop")],
                       [chat_ev({"tool_calls": [TOOL_CALL]}), chat_ev(finish="stop")]):
            t, ev, up = run(THINK_LOW, [self.THINK + script])
            self.assertEqual(t.interventions, [])
            self.assertEqual(len(up.calls), 1)

    def test_streak_ignores_reasoning_cut_under_a_larger_budget(self):
        hist = TestPolicy._history.__get__(TestPolicy())
        low = int(CFG["budget_by_effort"]["low"] * CFG["chars_per_token"])
        big = int(CFG["budget_by_effort"]["max"] * CFG["chars_per_token"])  # cut at 8192
        t, ev, up = run(dict(THINK_LOW, messages=hist([big, big, big])),
                        [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions, [])
        self.assertTrue(up.calls[0][1]["chat_template_kwargs"]["enable_thinking"])
        # turns cut at the current budget still count (the cut lands at 1.000-1.001x)
        t, ev, up = run(dict(THINK_LOW, messages=hist([800, low + 3, low + 1])),
                        [[chat_ev({"content": "Answer."}), chat_ev(finish="stop")]])
        self.assertEqual(t.interventions[0]["trigger"], "streak")

    def _cut(self, body, cfg=None):
        return run(body, [chars(SPIRAL, "reasoning_content", 40) + [chat_ev(finish="length")],
                          [comp_ev("Answer: B"), comp_ev(finish="stop")]], cfg=cfg)

    def test_cut_transition_off_by_default(self):
        t, ev, up = self._cut(THINK_LOW)
        reasoning = "".join(v for k, v in ev if k == "reasoning")
        self.assertEqual(up.calls[1][1]["prompt"], CHAT_IDS + text_ids(reasoning + "\n\n" + END_THINK))
        self.assertNotIn("transition", t.interventions[0])

    def test_cut_transition_request_field(self):
        t, ev, up = self._cut(dict(THINK_LOW, cut_transition="always"))
        reasoning = "".join(v for k, v in ev if k == "reasoning")
        want = reasoning + "\n\n" + CFG["cut_transition_text"] + "\n\n" + END_THINK
        self.assertEqual(up.calls[1][1]["prompt"], CHAT_IDS + text_ids(want))
        self.assertTrue(t.interventions[0]["transition"])
        self.assertNotIn("cut_transition", up.calls[0][1])  # never forwarded to the engine
        self.assertNotIn(CFG["cut_transition_text"], reasoning + "".join(v for k, v in ev if k == "content"))

    def test_cut_transition_no_tools_mode(self):
        cfg = dict(CFG, cut_transition="no_tools")
        t, ev, up = self._cut(THINK_LOW, cfg=cfg)  # a tool request: no transition
        self.assertNotIn("transition", t.interventions[0])
        t, ev, up = self._cut(dict(THINK_LOW, tools=None), cfg=cfg)
        self.assertTrue(t.interventions[0]["transition"])
