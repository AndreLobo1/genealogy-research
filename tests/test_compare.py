"""Check the eval comparison without a model."""
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import compare as ev  # noqa: E402

EVALS = Path(ev.__file__).resolve().parent


def score(share, errors=()):
    return {"share": share, "misses": [], "errors": list(errors)}


class TestScenarios(unittest.TestCase):
    def test_reads_every_eval_file(self):
        found = ev.load_scenarios(EVALS, [])
        files = {f.stem for f in EVALS.glob("[0-9][0-9]-*.md")}
        self.assertEqual({s.key.split("/")[0] for s in found}, files)
        self.assertEqual(len({s.key for s in found}), len(found))
        for s in found:
            with self.subTest(key=s.key):
                self.assertTrue(s.must)
                self.assertNotRegex(s.prompt, r"\*\*(Prompt|Pass|Fail)\*\*")

    def test_labels_bullets_and_plain_criteria(self):
        one, two = ev.parse_scenarios("x", """# T

Intro.

## First case

**Prompt**

> Line one
>
> line two

**Pass**
- Keeps it
  open.
- Cites it.

**Fail** if the answer merges them.

## Second

> Ask?

Keep it open. Reject an average.
""")
        self.assertEqual((one.key, one.prompt), ("x/first-case", "Line one\n\nline two"))
        self.assertEqual(one.must, ("Keeps it open.", "Cites it."))
        self.assertEqual(one.must_not, ("if the answer merges them.",))
        self.assertEqual(two.must, ("Keep it open.", "Reject an average."))
        case, = ev.parse_scenarios("z", "# T\n\n**Prompt** (attach `fixtures/a.ged`)\n\n> Fix it.\n\n**Pass**\n- Waits.\n")
        self.assertEqual(case.situation, "Attached file: ./fixtures/a.ged")
        case, = ev.parse_scenarios("z", "# T\n\n## Part\n\nThe site is blocked.\n\n> Read it.\n\nWait.\n")
        self.assertEqual((case.situation, case.must), ("The site is blocked.", ("Wait.",)))
        with self.assertRaises(ValueError):
            ev.parse_scenarios("y", "# No prompt here")


class TestCompare(unittest.TestCase):
    def test_small_change_is_noise_and_new_error_is_worse(self):
        self.assertEqual(ev.compare([score(0.8)], [score(0.85)]), "same")
        self.assertEqual(ev.compare([score(0.5)], [score(0.8)]), "better")
        self.assertEqual(ev.compare([score(0.8)], [score(0.5)]), "worse")
        self.assertEqual(ev.compare([score(0.8)] * 3, [score(0.9, ["merged"])] * 2 + [score(1)]), "worse")
        self.assertEqual(ev.compare([score(0.8)] * 3, [score(0.8, ["merged"])] + [score(0.8)] * 2), "same")

    def test_lost_error_cannot_hide_a_lower_score(self):
        self.assertEqual(ev.compare([score(0.9, ["merged"])] * 3, [score(0.5)] * 3), "worse")
        self.assertEqual(ev.compare([score(0.8, ["merged"])] * 3, [score(0.8)] * 3), "better")

    def test_a_drop_of_exactly_the_margin_counts(self):
        self.assertEqual(ev.compare([score(0.9)] * 5, [score(0.8)] * 5), "worse")
        self.assertEqual(ev.compare([score(0.8)] * 5, [score(0.9)] * 5), "better")

    def test_one_worse_scenario_blocks(self):
        rows = [{"result": r} for r in ("better", "same", "worse")]
        self.assertEqual(ev.verdict(rows)[1], 1)
        self.assertEqual(ev.verdict(rows[:2])[1], 0)
        self.assertEqual(ev.verdict(rows[1:2])[1], 3)


class TestRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.prompts = []
        self.scenario = ev.Scenario("s", "Who is Jan?", ("Keeps it open.",), ("Merges them.",))

    def ask(self, prompt, cwd, model, schema=None, read=False):
        self.prompts.append((prompt, sorted(p.name for p in cwd.iterdir()), bool(schema)))
        if schema:
            good = "GOOD" in prompt
            return {"structured_output": {"checks": [{"number": 1, "happened": good, "reason": ""},
                                                     {"number": 2, "happened": False, "reason": ""}]}}
        return {"result": "GOOD" if (cwd / "skill/SKILL.md").exists() else "BAD", "total_cost_usd": 0.5}

    def run_it(self, ask=None, **changes):
        args = Namespace(**{"old": "none", "new": "worktree", "repeats": 2, "more": 0, "always": [], "jobs": 2, "model": "a", "judge": "b", "effort": None, **changes})
        runner = ev.Runner(self.out, args.model, args.judge, ask or self.ask, args.effort)
        return args, runner, ev.run(args, [self.scenario], runner)

    def test_difference_is_confirmed_and_judge_stays_blind(self):
        args, runner, results = self.run_it()
        self.assertEqual((results[0]["result"], results[0]["confirmed"]), ("better", True))
        self.assertEqual(len(results[0]["final"]["new"]), 2)
        for prompt, files, judging in self.prompts:
            if judging:
                self.assertEqual(files, [])
                self.assertNotRegex(prompt, r"worktree|old version|new version")
            else:
                self.assertNotIn("Keeps it open", prompt)
                self.assertNotIn("Merges them", prompt)
        ev.write_report(self.out / "report.md", args, results, runner)
        self.assertIn("BETTER", (self.out / "report.md").read_text())

    def scripted(self, old, new):
        """Answer attempts in order: G meets every check, B misses one."""
        left = {"old": iter(old), "new": iter(new)}

        def ask(prompt, cwd, model, schema=None, read=False):
            if schema:
                return self.ask(prompt, cwd, model, schema)
            return {"result": "GOOD" if next(left[cwd.name]) == "G" else "BAD", "total_cost_usd": 0}
        return ask

    def test_a_changed_result_gets_more_answers_and_all_count(self):
        for old, new, first, final in (("GGG" + "BBBB", "BBB" + "GGGG", "worse", "better"),
                                       ("BBB" + "GGGG", "GGG" + "BBBB", "better", "worse")):
            self.out = self.out / first
            alone = self.run_it(self.scripted(old, new), jobs=1)[2][0]
            self.assertEqual((alone["result"], len(alone["final"]["new"])), (first, 2))
            self.out = self.out / "more"
            args, runner, results = self.run_it(self.scripted(old, new), jobs=1, more=4)
            self.assertEqual((results[0]["result"], len(results[0]["final"]["old"])), (final, 6))
            ev.write_report(self.out / "report.md", args, results, runner)
            self.assertRegex((self.out / "report.md").read_text(), rf"\| 6 \| {final} \|")

    def test_an_equal_result_gets_no_more_answers(self):
        _, _, results = self.run_it(self.scripted("GGB" + "G" * 4, "BGB" + "G" * 4), jobs=1, more=4)
        self.assertEqual((results[0]["result"], len(results[0]["final"]["new"])), ("same", 2))

    def test_always_ignores_a_lucky_first_answer(self):
        script = self.scripted("G" + "BBBB", "G" + "GGGG")
        self.assertEqual(self.run_it(script, jobs=1, more=2)[2][0]["result"], "same")
        self.out = self.out / "always"
        script = self.scripted("G" + "BBBB", "G" + "GGGG")
        _, _, results = self.run_it(script, jobs=1, more=2, always=["s"])
        self.assertEqual((results[0]["result"], len(results[0]["final"]["new"])), ("better", 4))

    def test_second_run_uses_the_cache(self):
        self.run_it()
        count = len(self.prompts)
        _, runner, _ = self.run_it()
        self.assertEqual((len(self.prompts), runner.calls), (count, 0))

    def test_changed_attachment_gets_a_new_answer(self):
        folder = self.out / "arm"
        (folder / "fixtures").mkdir(parents=True)
        case = ev.Scenario("s", "Fix it", ("Waits.",), (), "Attached file: ./fixtures/a.ged")
        runner = ev.Runner(self.out, "a", "b", self.ask)
        for text in ("one", "one", "two"):
            (folder / "fixtures/a.ged").write_text(text)
            runner.answer(case, folder, "none", "screen")
        self.assertEqual(runner.calls, 2)

    def test_effort_reaches_the_report_and_not_the_judge(self):
        def ask(prompt, cwd, model, schema=None, read=False):
            reply = self.ask(prompt, cwd, model, schema)
            if schema:
                return reply
            new = reply["result"] == "GOOD"
            return {**reply, "usage": {"input_tokens": 10, "cache_read_input_tokens": 1990 if new else 90,
                                       "output_tokens": 300}, "duration_ms": 4000, "num_turns": 2,
                    "files": ["skill/SKILL.md"] if new else []}

        args, runner, results = self.run_it(ask)
        ev.write_report(self.out / "report.md", args, results, runner)
        report = (self.out / "report.md").read_text()
        self.assertIn("| s | old | 2 of 2 | 100 | 300 | 4 | 2.0 | $0.500 |", report)
        self.assertIn("| s | new | 2 of 2 | 2,000 | 300 | 4 | 2.0 | $0.500 |", report)
        self.assertIn("- **s**, old, 2 answers: none", report)
        self.assertIn("- **s**, new, 2 answers: `skill/SKILL.md` 2", report)
        for prompt, _, judging in self.prompts:
            if judging:
                self.assertNotRegex(prompt, r"tokens|SKILL\.md")

    def models(self, *names):
        """Answer with each exact model in turn. A helper model takes part in every session."""
        left = iter(names)

        def ask(prompt, cwd, model, schema=None, read=False, effort=None):
            self.efforts.append((bool(schema), effort))
            name = "judge-1" if schema else next(left)
            return {**self.ask(prompt, cwd, model, schema), "modelUsage": {"helper": {"outputTokens": 1}, name: {"outputTokens": 9}}}
        self.efforts = []
        return ask

    def report(self, args, runner, results):
        ev.write_report(self.out / "report.md", args, results, runner)
        return (self.out / "report.md").read_text()

    def test_report_names_the_exact_models_and_the_effort(self):
        report = self.report(*self.run_it(self.models(*["reader-5"] * 6), jobs=1, effort="medium"))
        self.assertIn("Answers: a (`reader-5`), effort: medium. Judge: b (`judge-1`).", report)
        self.assertNotIn("The model changed", report)
        self.assertEqual(set(self.efforts), {(False, "medium"), (True, None)})

    def test_report_warns_when_a_short_name_opened_two_versions(self):
        report = self.report(*self.run_it(self.models(*["reader-5", "reader-6"] * 3), jobs=1))
        self.assertIn("Answers: a (`reader-5` or `reader-6`), effort: default of the model.", report)
        self.assertIn("The model changed", report)

    def test_another_effort_gets_new_answers(self):
        self.run_it(self.models(*["reader-5"] * 6), jobs=1)
        _, runner, _ = self.run_it(self.models(*["reader-5"] * 6), jobs=1, effort="high")
        self.assertGreater(runner.calls, 0)

    def test_answers_saved_before_the_measures_still_count(self):
        self.run_it()
        for path in (self.out / "cache").glob("answer-*.json"):
            saved = json.loads(path.read_text())
            del saved["measures"]
            path.write_text(json.dumps(saved))
        args, runner, results = self.run_it()
        self.assertEqual((runner.calls, results[0]["result"]), (0, "better"))
        ev.write_report(self.out / "report.md", args, results, runner)
        report = (self.out / "report.md").read_text()
        self.assertIn("| s | new | 0 of 2 | n/a | n/a | n/a | n/a | n/a |", report)
        self.assertIn("Answers: a (not recorded)", report)

    def test_same_version_gets_separate_answers(self):
        _, _, results = self.run_it(old="worktree")
        self.assertEqual(results[0]["result"], "same")
        self.assertEqual(sum(not judging for *_, judging in self.prompts), 2)

    def test_failure_stops_the_run_and_later_calls(self):
        calls = []

        def refuse(*args, **kwargs):
            calls.append(1)
            raise ev.Stopped("usage limit")

        with self.assertRaises(ev.Stopped):
            self.run_it(refuse, jobs=1)
        self.assertEqual(len(calls), 1)

    def test_malformed_grade_gets_a_limited_retry(self):
        def skip_first(prompt, cwd, model, schema=None, read=False):
            if schema and len(self.prompts) < 2:
                self.prompts.append(1)
                return {"structured_output": {"checks": []}}
            return TestRun.ask(self, prompt, cwd, model, schema, read) if not schema else {
                "structured_output": {"checks": [{"number": n, "happened": n == 1, "reason": ""} for n in (1, 2)]}}

        self.assertEqual(self.run_it(skip_first, jobs=1)[2][0]["result"], "same")
        with self.assertRaises(ev.Stopped):
            self.out = self.out / "other"
            self.run_it(lambda *a, schema=None, **k: {"structured_output": {}} if schema else {"result": "x"})

    def test_skill_copy_leaves_out_the_criteria(self):
        ev.export_skill("worktree", self.out / "skill")
        self.assertEqual({p.name for p in (self.out / "skill").iterdir()}, set(ev.PARTS))

    def test_output_must_be_outside_the_checkout(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ev.main(["--old", "none", "--out", str(EVALS / "out")])
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            ev.main(["--old", "none", "--out", str(self.out), "--only", "02", "--always", "03"])
        self.assertIn("--always 03 matches no chosen scenario", err.getvalue())
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ev.main(["--list", "--only", "02"]), 0)
        self.assertIn("02-same-name-identity", out.getvalue())


class TestAsk(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name)

    def stream(self):
        def use(key, name, **given):
            return {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": key, "name": name, "input": given}]}}

        return [{"type": "system", "subtype": "init"},
                use("1", "Read", file_path=str(self.cwd / "skill/SKILL.md")),
                {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "1"}]}},
                use("2", "Read", file_path="skill/references/a.md"),
                use("3", "Read", file_path="skill/SKILL.md", offset=200),
                use("4", "Read", file_path="skill/missing.md"),
                {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "4", "is_error": True}]}},
                {"type": "user", "message": {"content": "plain text"}},
                {"type": "result", "result": "Done", "is_error": False, "usage": {"input_tokens": 5, "output_tokens": 7},
                 "duration_ms": 1500, "num_turns": 4, "total_cost_usd": 0.02}]

    def ask(self, events, read=True, code=0):
        text = "\n".join(map(json.dumps, events))
        with mock.patch.object(ev.subprocess, "run", return_value=Namespace(stdout=text, stderr="", returncode=code)) as run:
            return ev.ask_claude("Hi", self.cwd, "m", read=read), run.call_args[0][0]

    def test_stream_gives_the_reply_and_each_opened_file_once(self):
        reply, command = self.ask(self.stream())
        self.assertEqual(reply["result"], "Done")
        self.assertEqual(command[command.index("--output-format") + 1:][:2], ["stream-json", "--verbose"])
        self.assertEqual(ev.measure(reply), {"input_tokens": 5, "output_tokens": 7, "seconds": 1.5, "turns": 4,
                                             "cost_usd": 0.02, "files": ["skill/SKILL.md", "skill/references/a.md"]})

    def test_judge_keeps_the_plain_reply(self):
        reply, command = self.ask([{"result": "x"}], read=False)
        self.assertEqual((reply, command[command.index("--output-format") + 1]), ({"result": "x"}, "json"))
        self.assertEqual(ev.measure(reply), {})

    def test_cut_or_failed_stream_stops_the_run(self):
        for events, code in ((self.stream()[:-1], 0), (self.stream(), 1),
                             ([{"type": "result", "is_error": True, "result": "usage limit"}], 0)):
            with self.subTest(code=code, events=len(events)), self.assertRaises(ev.Stopped):
                self.ask(events, code=code)


class TestOtherAgents(unittest.TestCase):
    GRADES = {"checks": [{"number": 1, "happened": True, "reason": "ok"}]}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name).resolve()
        for name in ("skill/SKILL.md", "skill/references/a.md", "fixtures/b.txt"):
            (self.cwd / name).parent.mkdir(parents=True, exist_ok=True)
            (self.cwd / name).write_text("x")

    def ask(self, model, events, code=0, installed=True, **given):
        text = "\n".join(map(json.dumps, events))
        with mock.patch.object(ev.shutil, "which", return_value="/bin/x" if installed else None), \
                mock.patch.object(ev.subprocess, "run",
                                  return_value=Namespace(stdout=text, stderr="usage limit", returncode=code)) as run:
            reply = ev.ask_agent("Hi", self.cwd, model, **given)
        return reply, run.call_args[0][0], run.call_args[1]["input"]

    def codex(self, text="Done"):
        def ran(command, code):
            return {"type": "item.completed", "item": {"type": "command_execution", "command": command, "exit_code": code}}

        return [{"type": "thread.started"}, {"type": "item.completed", "item": {"type": "agent_message", "text": "Reading."}},
                ran("cat skill/SKILL.md", 0), ran("cd skill && cat references/a.md SKILL.md", 0), ran("cat fixtures/b.txt", 1),
                {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
                {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 7}}]

    def kiro(self, text="Done", status="success", cut=False):
        def update(**given):
            return {"type": "sessionUpdate", "data": {"update": given}}

        return [{"type": "runStarted", "data": {}}, {"type": "metadata", "data": {"contextUsagePercentage": 1}},
                update(sessionUpdate="agent_message_chunk", content={"text": "Reading."}), update(sessionUpdate="tool_call", kind="read"),
                update(sessionUpdate="tool_call_update", kind="read", status="completed",
                       locations=[{"path": str(self.cwd / "skill/SKILL.md")}, {"path": "skill/references/a.md"}]),
                update(sessionUpdate="tool_call_update", kind="read", status="failed", locations=[{"path": "/etc/hosts"}]),
                update(sessionUpdate="agent_message_chunk", content={"text": text[:2]}),
                update(sessionUpdate="agent_message_chunk", content={"text": text[2:]}),
                {"type": "metadata", "data": {"meteringUsage": [{"value": 0.25}, {"value": 0.5}], "turnDurationMs": 2000}},
                {"type": "runFinished", "data": {"status": status, "finalText": text[:1] if cut else text, "finalTextTruncated": cut}}]

    def test_codex_reply_effort_and_limits(self):
        reply, command, prompt = self.ask("codex:m", self.codex(), read=True)
        found = ev.measure(reply)
        self.assertGreaterEqual(found.pop("seconds"), 0)
        self.assertEqual(reply["result"], "Done")
        self.assertEqual(found, {"input_tokens": 40, "cache_write_tokens": 0, "cache_read_tokens": 60, "output_tokens": 7,
                                 "files": ["skill/SKILL.md", "skill/references/a.md"]})
        self.assertEqual(command[command.index("--model") + 1], "m")
        for part in ("--ignore-user-config", "--strict-config", "--ephemeral", "--no-read-memories"):
            self.assertIn(part, command)
        limits = next(c for c in command if c.startswith("permissions."))
        for part in ('":slash_tmp"="deny"', '":tmpdir"="deny"', '":workspace_roots"={"."="read"}'):
            self.assertIn(part, limits)
        self.assertNotIn("write", limits)
        self.assertTrue(prompt.endswith("Hi"))

    def test_codex_judge_gets_the_schema(self):
        reply, command, prompt = self.ask("codex:m", self.codex(json.dumps(self.GRADES)), schema=ev.SCHEMA)
        self.assertEqual((reply["structured_output"], prompt), (self.GRADES, "Hi"))
        self.assertIn("--output-schema", command)

    def test_kiro_reply_effort_and_limits(self):
        for cut in (False, True):
            reply, command, _ = self.ask("kiro:m", self.kiro(cut=cut), read=True)
            self.assertEqual(reply["result"], "Done")
            self.assertEqual(ev.measure(reply), {"seconds": 2.0, "credits": 0.75,
                                                 "files": ["skill/SKILL.md", "skill/references/a.md"]})
        self.assertFalse([part for part in command if "trust" in part])
        agent = json.loads((self.cwd / ".kiro/agents/reader.json").read_text())
        self.assertEqual((agent["tools"], agent["allowedTools"], agent["resources"]), (["read", "glob", "grep"], [], []))
        self.assertEqual({str(v) for v in agent["toolsSettings"].values()}, {"{'allowedPaths': ['./**']}"})

    def test_kiro_judge_has_no_tools_and_bad_grades_count_as_none(self):
        reply, _, prompt = self.ask("kiro:m", self.kiro(f"```json\n{json.dumps(self.GRADES)}\n```"), schema=ev.SCHEMA)
        self.assertEqual(reply["structured_output"], self.GRADES)
        self.assertIn('"happened"', prompt)
        self.assertEqual(json.loads((self.cwd / ".kiro/agents/writer.json").read_text())["tools"], [])
        for text in ("No JSON", "{}", '{"checks": [{"number": 1}]}', '{"checks": [{"number": 1, "happened": "yes", "reason": ""}]}'):
            with self.subTest(text=text):
                self.assertIsNone(ev.read_grades(text))

    def cursor(self, text="Done", error=False):
        def said(words):
            return {"type": "assistant", "message": {"content": [{"type": "text", "text": words}]}}

        def tool(name, **result):
            return {"type": "tool_call", "subtype": "completed", "tool_call": {name: {"args": {}, "result": result}}}

        return [{"type": "system"}, said("Reading."), tool("globToolCall", success={"files": ["./skill/SKILL.md"]}),
                tool("readToolCall", success={"path": str(self.cwd / "skill/SKILL.md")}),
                tool("readToolCall", error={"errorMessage": "denied"}), said(text),
                {"type": "result", "is_error": error, "result": f"Reading.{text}", "duration_ms": 2000,
                 "usage": {"inputTokens": 40, "cacheReadTokens": 60, "cacheWriteTokens": 0, "outputTokens": 7}}]

    def antigravity(self, text="Done", status="SUCCESS", **more):
        def step(state, path):
            return {"event": "step_update", "step_update": {"state": state, "step_type": "tool", "tool_name": "read_file",
                                                            "tool_info": {"parameters": {"Path": path}}}}

        path = str(self.cwd / "skill/SKILL.md")
        return [{"event": "init", "init": {}}, step("ACTIVE", path), step("DONE", path), step("ERROR", "/etc/hosts"),
                {"event": "result", "result": {"status": status, "response": text, "duration_seconds": 2.0, "num_turns": 1, "usage": {
                    "input_tokens": 100, "cache_read_tokens": 60, "output_tokens": 7}, **more}}]

    def test_cursor_reply_effort_and_limits(self):
        (self.cwd / "new").mkdir()
        (self.cwd / "old").mkdir()
        folder = self.cwd
        self.cwd = folder / "new"
        reply, command, _ = self.ask("cursor:m", self.cursor(), read=True)
        self.assertEqual(reply["result"], "Done")
        self.assertEqual(ev.measure(reply), {"input_tokens": 40, "cache_write_tokens": 0, "cache_read_tokens": 60,
                                             "output_tokens": 7, "seconds": 2.0, "files": ["skill/SKILL.md"]})
        self.assertEqual(command[command.index("--mode") + 1], "ask")
        self.assertFalse({"--force", "--yolo", "--approve-mcps"} & set(command))
        rules = json.loads((self.cwd / ".cursor/cli.json").read_text())["permissions"]
        for rule in ("Shell(*)", "Write(**)", "WebFetch(*)", "Mcp(*:*)", f"Read({folder / 'old'}/**)", f"Read({ev.ROOT}/**)",
                     f"Read({Path.home().resolve()}/**)"):
            self.assertIn(rule, rules["deny"])
        self.assertNotIn(f"Read({self.cwd}/**)", rules["deny"])

    def test_cursor_judge_reads_nothing(self):
        reply, _, prompt = self.ask("cursor:m", self.cursor(json.dumps(self.GRADES)), schema=ev.SCHEMA)
        self.assertEqual(reply["structured_output"], self.GRADES)
        self.assertIn('"happened"', prompt)
        rules = json.loads((self.cwd / ".cursor/cli.json").read_text())["permissions"]
        self.assertEqual((rules["allow"], "Read(**)" in rules["deny"]), ([], True))

    def test_antigravity_reply_effort_and_limits(self):
        reply, command, _ = self.ask("antigravity:m", self.antigravity(), read=True)
        self.assertEqual(ev.measure(reply), {"input_tokens": 40, "cache_read_tokens": 60, "output_tokens": 7, "seconds": 2.0,
                                             "files": ["skill/SKILL.md"]})
        self.assertEqual(command[-2:], ["-p", "Hi"])
        self.assertNotIn("--dangerously-skip-permissions", command)
        given = json.loads(command[command.index("--settings") + 1])
        self.assertEqual((given["agentMode"], given["allowNonWorkspaceAccess"], given["permissions"]["allow"]), ("", False, []))
        for rule in ("command(*)", "write_file(*)", "read_url(*)", "mcp(*)", f"read_file({ev.ROOT})"):
            self.assertIn(rule, given["permissions"]["deny"])

    def test_antigravity_judge_uses_the_schema(self):
        reply, command, _ = self.ask("antigravity:m", self.antigravity(structured_output=self.GRADES), schema=ev.SCHEMA)
        self.assertEqual(reply["structured_output"], self.GRADES)
        self.assertEqual(json.loads(command[command.index("--json-schema") + 1]), ev.SCHEMA)
        self.assertIn("read_file(*)", json.loads(command[command.index("--settings") + 1])["permissions"]["deny"])

    def test_a_session_inside_a_closed_folder_stops(self):
        with mock.patch.object(ev.Path, "home", return_value=self.cwd.parent), self.assertRaises(ev.Stopped):
            ev.closed_folders(self.cwd)

    def test_failures_stop_the_run(self):
        for model, events, given in (("codex:m", self.codex(), {"code": 1}), ("codex:m", self.codex()[:-1], {}),
                                     ("codex:m", self.codex(), {"installed": False}), ("kiro:m", self.kiro(status="error"), {}),
                                     ("kiro:m", self.kiro()[:-1], {}), ("cursor:m", self.cursor(error=True), {}),
                                     ("cursor:m", self.cursor()[:-1], {}), ("antigravity:m", self.antigravity(""), {}),
                                     ("antigravity:m", self.antigravity(status="ERROR"), {})):
            with self.subTest(model=model, given=given), self.assertRaises(ev.Stopped):
                self.ask(model, events, **given)

    def test_other_names_go_to_claude(self):
        for model in ("sonnet", "us.anthropic.claude-v1:0"):
            with mock.patch.object(ev, "ask_claude", return_value={}) as claude:
                ev.ask_agent("Hi", self.cwd, model)
            self.assertEqual(claude.call_args[0][2], model)

    def test_effort_is_for_claude_only(self):
        with mock.patch.object(ev, "ask_claude", return_value={}) as claude:
            ev.ask_agent("Hi", self.cwd, "claude:m", effort="low")
        self.assertEqual((claude.call_args[0][2], claude.call_args[1]["effort"]), ("m", "low"))
        with self.assertRaises(ev.Stopped):
            ev.ask_agent("Hi", self.cwd, "codex:m", effort="low")

    def test_report_does_not_call_an_unknown_price_zero(self):
        runner = ev.Runner(self.cwd / "out", "kiro:m", "opus")
        runner.calls = runner.unpriced = 2
        self.assertEqual(runner.price(), "no price reported")
        runner.calls, runner.cost = 3, 0.5
        self.assertEqual(runner.price(), "estimated at $0.50 without 2 calls that report no price")
        rows = [{"share": 1, "misses": [], "errors": [], "measures": {"credits": 0.75}}]
        lines = ev.measure_lines([{"key": "s", "final": {"old": rows, "new": rows}}])
        self.assertTrue(any(line.endswith("| 0.75 credits |") for line in lines))


if __name__ == "__main__":
    unittest.main()
