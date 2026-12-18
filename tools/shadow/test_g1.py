#!/usr/bin/env python3
"""Tests for the SH1 G1 helpers (tools/shadow/g1.py): the coverage table,
recorded kind tags, synthetic requests and fill, and the scripted rows against
the two stub routers. Deterministic and bounded; no real router, GPU or
network beyond loopback. Scratch under logs/tmp/sh1-driver (git-ignored)."""
import json
import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import compare  # noqa: E402
import driver  # noqa: E402
import g1  # noqa: E402
import test_driver as td  # noqa: E402


class G1Test(unittest.TestCase):
    def setUp(self):
        td.SCRATCH.mkdir(parents=True, exist_ok=True)
        self._scratch = td.SCRATCH / ("g%d" % id(self))
        shutil.rmtree(self._scratch, ignore_errors=True)
        self._scratch.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self._scratch, ignore_errors=True)


class TestCoverage(G1Test):
    def test_config_models_alias_and_default(self):
        cfg = {"version": 2, "models": [
            {"model": "/m/a.basalt", "alias": "A"},
            {"model": "/m/b.basalt"},
        ]}
        models = g1.config_models(cfg)
        self.assertEqual(models[0]["alias"], "A")
        self.assertEqual(models[1]["alias"], "b")
        self.assertEqual(len(models), 2)

    def test_spec_has_model_error_security_and_admin_cells(self):
        models = [{"alias": "A", "path": "/m/a.basalt"}]
        spec = g1.coverage_spec(models)
        self.assertEqual(spec[("openai-chat", "A")]["min"], 200)
        self.assertIn("client-cancel", spec[("openai-chat", "A")]["kinds"])
        self.assertTrue(spec[("errors", "-")]["allow_all_synthetic"])
        self.assertEqual(spec[("errors", "-")]["min"],
                         5 * len(g1.ERROR_KINDS))
        self.assertIn(("security", "-"), spec)
        self.assertIn(("/health", "-"), spec)
        self.assertNotIn(("openai-chat", "-"), spec)

    def test_record_kinds_request_and_response(self):
        recs = [
            {"v": 1, "id": "a", "start": "2026-12-17T10:00:01.000Z",
             "method": "POST", "path": "/v1/chat/completions",
             "req_headers": [], "req_body": json.dumps({
                 "model": td.MODEL, "stream": True,
                 "messages": [{"role": "user", "content": "hi"}]}),
             "status": 200, "resp_headers": [], "chunks": [],
             "end_ms": 1, "error": None, "truncated": False},
            {"v": 1, "id": "b", "start": "2026-12-17T10:00:02.000Z",
             "method": "POST", "path": "/v1/messages",
             "req_headers": [], "req_body": json.dumps({
                 "model": td.MODEL,
                 "thinking": {"type": "enabled", "budget_tokens": 10},
                 "stop_sequences": ["x"],
                 "messages": [{"role": "user", "content": "hi"}]}),
             "status": 200, "resp_headers": [],
             "chunks": ['{"type":"message","stop_reason":"stop_sequence",'
                        '"content":[{"type":"thinking","thinking":"x"}]}'],
             "end_ms": 1, "error": None, "truncated": False},
        ]
        path = td.write_recording(self._scratch / "r.jsonl", recs)
        loaded = driver.load_records([path])
        kinds_a = g1.record_kinds(loaded[0])
        self.assertIn("streamed", kinds_a)
        kinds_b = g1.record_kinds(loaded[1])
        self.assertIn("unstreamed", kinds_b)
        self.assertIn("thinking", kinds_b)
        self.assertIn("stop-sequence", kinds_b)

    def test_synthetic_asks_build_shapes(self):
        cell = ("openai-chat", "A")
        for kind in ("streamed", "unstreamed", "tool-call-one",
                     "tool-call-two", "tool-call-grammar", "reasoning",
                     "max-tokens", "stop-string"):
            ask = g1.synthetic_ask(cell, kind, "A", 0)
            self.assertIsNotNone(ask, kind)
            self.assertEqual(ask.method, "POST")
            self.assertEqual(ask.path, "/v1/chat/completions")
        ask = g1.synthetic_ask(("errors", "-"), "unknown-model", "A", 0)
        self.assertIn(b"shadow-no-such-model", ask.body)
        ask = g1.synthetic_ask(("security", "-"), "wrong-key-openai-chat", "A", 0)
        self.assertFalse(ask.include_key)
        self.assertTrue(any(k.lower() == "authorization" for k, _ in ask.headers))
        self.assertIsNotNone(g1.synthetic_ask(("/health", "-"), "admin", "A", 0))
        chunked = g1.synthetic_ask(("security", "-"), "chunked-body", "A", 0)
        self.assertTrue(chunked.chunked)
        self.assertIsNone(g1.synthetic_ask(cell, "client-cancel", "A", 0))

    def test_fill_coverage_respects_half_synthetic_and_errors(self):
        harness = td.DriverHarness(self)
        try:
            # One recorded chat request gives room for one synthetic in that
            # cell; an error cell may be all synthetic.
            harness.report.add_request(("openai-chat", td.MODEL),
                                       kind="unstreamed", request_id="r1",
                                       matched=True)
            spec = {
                ("openai-chat", td.MODEL): {
                    "min": 3, "kinds": ["unstreamed", "streamed"],
                    "allow_all_synthetic": False},
                ("errors", "-"): {
                    "min": 5, "kinds": ["unknown-model", "bad-json"],
                    "allow_all_synthetic": True},
            }
            before = harness.report.to_dict()
            self.assertFalse(before["complete_g1"])
            attempted = g1.fill_coverage(harness.session, spec,
                                         harness.report, [{"alias": td.MODEL}])
            self.assertEqual(attempted, 6)  # 1 in chat + 5 errors
            counts = harness.report.report.cell_counts(("openai-chat", td.MODEL))
            self.assertTrue(counts["synthetic"] <= counts["matched"] // 2)
            errors = harness.report.report.cell_counts(("errors", "-"))
            self.assertEqual(errors["matched"], 5)
            self.assertEqual(errors["synthetic"], 5)
            data = harness.report.to_dict()
            self.assertNotIn("PROMPT-SECRET", json.dumps(data))
        finally:
            harness.close()

    def test_complete_g1_only_with_coverage_scripted_and_clean_verdict(self):
        report = driver.ShadowReport(
            reference_commit="a", flowtilla_commit="b",
            recording={"start": "s", "end": "e"},
            coverage={("openai-chat", td.MODEL): {
                "min": 1, "kinds": ["streamed"], "allow_all_synthetic": False}},
            required_scripted=("load-makes-room",), g1=True)
        report.add_request(("openai-chat", td.MODEL), kind="streamed",
                           request_id="r1", matched=True)
        report.add_scripted_row("load-makes-room", matched=5, runs=5)
        report.refresh_g1()
        self.assertTrue(report.complete_g1)
        # five matched runs are required; four leave G1 incomplete
        report2 = driver.ShadowReport(
            reference_commit="a", flowtilla_commit="b",
            recording={"start": "s", "end": "e"},
            coverage={("openai-chat", td.MODEL): {
                "min": 1, "kinds": ["streamed"], "allow_all_synthetic": False}},
            required_scripted=("load-makes-room",), g1=True)
        report2.add_request(("openai-chat", td.MODEL), kind="streamed",
                            request_id="r1", matched=True)
        report2.add_scripted_row("load-makes-room", matched=4, runs=5)
        report2.refresh_g1()
        self.assertFalse(report2.complete_g1)


class TestScripted(G1Test):
    def _models(self):
        return [{"alias": td.MODEL, "path": td.MODEL_PATH},
                {"alias": "other-model", "path": "/fake-models/other-model.basalt"}]

    def _runner(self, harness, rows, runs=1):
        meminfo = harness.scratch / "meminfo"
        driver.runtime.write_meminfo(meminfo, driver.default_hw_state()["ram"])
        runner = g1.ScriptedRunner(
            harness.session, models=self._models(),
            hw_states={"python": harness.py_state,
                       "flowtilla": harness.ft_state},
            meminfo=meminfo, base_state=driver.default_hw_state(),
            idle_unload=0.05, runs=runs)
        return runner, meminfo

    def test_load_wake_and_cache_rows_run_and_count(self):
        harness = td.DriverHarness(self)
        try:
            runner, _ = self._runner(harness, [])
            rows = ["load-makes-room", "wake-from-sleep",
                    "conversation-cache-sleep-wake",
                    "conversation-cache-restart"]
            counts = runner.run(rows)
            self.assertEqual(counts["load-makes-room"]["matched"], 1)
            self.assertEqual(counts["wake-from-sleep"]["matched"], 1)
            self.assertEqual(counts["conversation-cache-sleep-wake"]["matched"], 1)
            self.assertEqual(counts["conversation-cache-restart"]["matched"], 1)
            data = harness.report.to_dict()
            self.assertEqual(data["scripted_rows"]["load-makes-room"]["runs"], 1)
            self.assertEqual(data["mismatches"], [])
        finally:
            harness.close()

    def test_row_without_two_models_is_reported_unmatched(self):
        harness = td.DriverHarness(self)
        try:
            meminfo = harness.scratch / "meminfo"
            driver.runtime.write_meminfo(meminfo, driver.default_hw_state()["ram"])
            runner = g1.ScriptedRunner(
                harness.session, models=[{"alias": td.MODEL, "path": td.MODEL_PATH}],
                hw_states={"python": harness.py_state,
                           "flowtilla": harness.ft_state},
                meminfo=meminfo, base_state=driver.default_hw_state(),
                idle_unload=0.05, runs=1)
            counts = runner.run(["load-makes-room"])
            self.assertEqual(counts["load-makes-room"]["matched"], 0)
            mismatches = harness.report.to_dict()["mismatches"]
            self.assertTrue(mismatches)
            self.assertEqual(mismatches[0]["kind"], "scripted-setup")
        finally:
            harness.close()

    def test_card_hold_wait_row_runs(self):
        harness = td.DriverHarness(self)
        try:
            runner, _ = self._runner(harness, [])
            counts = runner.run(["card-hold-wait"])
            self.assertEqual(counts["card-hold-wait"]["matched"], 1)
            self.assertEqual(harness.report.to_dict()["mismatches"], [])
        finally:
            harness.close()

    def test_engine_death_midstream_row_runs(self):
        harness = td.DriverHarness(self)
        try:
            runner, _ = self._runner(harness, [])
            counts = runner.run(["engine-death-midstream"])
            self.assertEqual(counts["engine-death-midstream"]["matched"], 1)
            self.assertEqual(harness.report.to_dict()["mismatches"], [])
        finally:
            harness.close()

    def test_idle_unload_row_checks_the_engine_is_gone(self):
        harness = td.DriverHarness(self)
        try:
            runner, _ = self._runner(harness, [])
            counts = runner.run(["idle-unload"])
            # The stub keeps its engine registered: the row honestly stays
            # unmatched instead of counting a no-op as a matched run.
            self.assertEqual(counts["idle-unload"]["matched"], 0)
            kinds = [m["kind"] for m in harness.report.to_dict()["mismatches"]]
            self.assertIn("scripted-expect", kinds)
        finally:
            harness.close()


if __name__ == "__main__":
    unittest.main()
