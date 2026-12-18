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
import unittest.mock as mock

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


class TestCoverageObserved(G1Test):
    def _rec(self, path="/v1/chat/completions", body=None, method="POST",
             headers=None, status=200, error=None, chunks=None):
        rec = {"v": 1, "id": "r1", "start": "2026-12-17T10:00:01.000Z",
               "method": method, "path": path,
               "req_headers": headers or [],
               "req_body": body if isinstance(body, str) else json.dumps(body or {}),
               "status": status, "resp_headers": [],
               "chunks": chunks or [], "end_ms": 1,
               "error": error, "truncated": False}
        return driver.build_record("test", 1, rec, None)

    def test_spec_has_per_kind_minima(self):
        spec = g1.coverage_spec([{"alias": "A", "path": "/m/a.basalt"}])
        self.assertEqual(spec[("errors", "-")]["kind_min"], 5)
        self.assertEqual(spec[("security", "-")]["kind_min"], 5)
        self.assertEqual(spec[("errors", "-")]["min"],
                         5 * len(g1.ERROR_KINDS))

    def test_observed_kinds_use_response_not_request_shape(self):
        anth = {"model": "A", "max_tokens": 8, "stop_sequences": ["STOP"],
                "thinking": {"type": "enabled", "budget_tokens": 4},
                "tools": [{"name": "t", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "hi"}]}
        rec = self._rec(path="/v1/messages", body=anth,
                        chunks=['{"type":"message","stop_reason":"end_turn",'
                                '"content":[{"type":"text","text":"plain"}]}'])
        plain = g1.observed_kinds(rec)
        for kind in ("max-tokens", "stop-sequence", "thinking", "tool-use"):
            self.assertNotIn(kind, plain, kind)
        rec2 = self._rec(path="/v1/messages", body=anth,
                         chunks=['{"type":"message","stop_reason":"max_tokens",'
                                 '"content":[{"type":"thinking","thinking":"x"},'
                                 '{"type":"tool_use","id":"t1"}]}'])
        rich = g1.observed_kinds(rec2)
        for kind in ("max-tokens", "thinking", "tool-use"):
            self.assertIn(kind, rich, kind)
        rec3 = self._rec(path="/v1/messages", body=anth,
                         chunks=['{"type":"message","stop_reason":"stop_sequence",'
                                 '"content":[{"type":"text","text":"x"}]}'])
        self.assertIn("stop-sequence", g1.observed_kinds(rec3))
        # a plain 400 on /v1/messages is not one of scenario 059's shapes
        bad_plain = self._rec(path="/v1/messages", body={"model": "A",
                             "messages": [{"role": "user", "content": "hi"}]},
                             status=400, chunks=['{"type":"error"}'])
        self.assertNotIn("scenario-059-error",
                         g1.observed_kinds(bad_plain, known_models={"A"}))
        bad_059 = self._rec(path="/v1/messages", body="{not json", status=400)
        self.assertIn("scenario-059-error",
                      g1.observed_kinds(bad_059, known_models={"A"}))

    def test_error_security_admin_cells_come_from_observed_behavior(self):
        known = {"A"}
        chat = {"model": "A", "messages": [{"role": "user", "content": "hi"}]}
        cases = [
            (self._rec(body={"model": "nope", "messages": []}), driver.Response(404, (), "{}"), "unknown-model"),
            (self._rec(body="{not json"), driver.Response(400, (), "{}"), "bad-json"),
            (self._rec(body={"model": "A"}), driver.Response(400, (), "{}"), "missing-messages"),
            (self._rec(method="GET", body=""), driver.Response(405, (), "{}"), "get-on-post-only"),
            (self._rec(path="/v1/unknown", body={}), driver.Response(404, (), "{}"), "unknown-v1"),
        ]
        for rec, resp, kind in cases:
            self.assertEqual(g1.error_kind(rec, resp, known), kind)
        auth = self._rec(body=chat, headers=[["Authorization", "<redacted>"]])
        self.assertEqual(g1.security_kind(auth, driver.Response(401, (), "{}")),
                         "wrong-key-openai-chat")
        missing = self._rec(body=chat)
        self.assertEqual(g1.security_kind(missing, driver.Response(401, (), "{}")),
                         "missing-key-openai-chat")
        host = self._rec(body=chat, headers=[["Host", "shadow.invalid"]])
        self.assertEqual(g1.security_kind(host, driver.Response(403, (), "host not allowed")),
                         "host-not-allowed")
        opt = self._rec(method="OPTIONS", body="", headers=[["Origin", "http://ok"]])
        self.assertEqual(g1.security_kind(opt, driver.Response(
            204, (("Access-Control-Allow-Origin", "http://ok"),), "")),
            "cors-allowed")
        self.assertEqual(g1.security_kind(opt, driver.Response(403, (), "origin refused")),
                         "cors-refused")
        self.assertEqual(g1.security_kind(missing, driver.Response(413, (), "body too large")),
                         "body-over-cap")
        chunked = self._rec(body=chat)
        chunked.chunked = True
        self.assertEqual(g1.security_kind(chunked, driver.Response(200, (), "{}")),
                         "chunked-body")
        admin = self._rec(path="/v1/load", body={"model": "A"})
        self.assertTrue(admin.admin)
        self.assertEqual(admin.report_cell(), ("/v1/load", "-"))
        tags = g1.coverage_tags(admin, driver.Response(200, (), "{}"), known)
        self.assertEqual(tags["cell"], ("/v1/load", "-"))
        self.assertEqual(tags["kinds"], {"admin"})
        model_err = self._rec(body={"model": "nope",
                                    "messages": [{"role": "user", "content": "hi"}]})
        tags = g1.coverage_tags(model_err, driver.Response(404, (), "{}"), known)
        self.assertIn((("errors", "-"), "unknown-model"), tags["extras"])
        self.assertEqual(tags["cell"], ("openai-chat", "nope"))

    def test_admin_post_tokenize_and_responses_observed_kinds(self):
        tokenize = self._rec(path="/tokenize", body={"model": "A", "text": "hi"})
        self.assertEqual(tokenize.report_cell(), ("/tokenize", "-"))
        tags = g1.coverage_tags(tokenize, driver.Response(200, (), "{}"),{"A"})
        self.assertEqual(tags["cell"], ("/tokenize", "-"))
        self.assertEqual(tags["kinds"], {"admin"})
        failed = g1.coverage_tags(tokenize, driver.Response(500, (), "{}"), {"A"})
        self.assertNotIn("admin", failed["kinds"])
        prev = {"model": "A", "previous_response_id": "resp_1", "input": "hi"}
        prev_rec = self._rec(path="/v1/responses", body=prev)
        self.assertNotIn("previous-response-id",
                         g1.observed_kinds(prev_rec, driver.Response(404, (), "{}")))
        self.assertIn("previous-response-id",
                      g1.observed_kinds(prev_rec, driver.Response(
                          400, (), '{"error":{"code":"unsupported_parameter",'
                                   '"param":"previous_response_id"}}')))
        self.assertIn("previous-response-id",
                      g1.observed_kinds(prev_rec, driver.Response(200, (), "{}")))
        fn = {"model": "A", "input": [
                  {"type": "function_call_output", "call_id": "c1", "output": "ok"}],
              "tools": [{"type": "function", "name": "t",
                         "parameters": {"type": "object"}}]}
        fn_rec = self._rec(path="/v1/responses", body=fn)
        self.assertIn("function-tool-round-trip",
                      g1.observed_kinds(fn_rec, driver.Response(200, (), "{}")))
        no_out = dict(fn, input="hi")
        self.assertNotIn("function-tool-round-trip",
                         g1.observed_kinds(self._rec(path="/v1/responses", body=no_out),
                                           driver.Response(200, (), "{}")))

    def test_synthetic_kinds_credit_only_observed_answers(self):
        rec, _ = g1.synthetic_record(("openai-chat", "A"), "tool-call-one",
                                     "A", 0, None, context={})
        tags = g1.coverage_tags(rec, driver.Response(
            200, (("Content-Type", "application/json"),), td.default_chat_body("A")),
            known_models={"A"})
        self.assertNotIn("tool-call-one", tags["kinds"])
        body = json.dumps({"choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "shadow_tool_1", "arguments": "{}"}}]}}]})
        tags = g1.coverage_tags(rec, driver.Response(200, (), body), known_models={"A"})
        self.assertIn("tool-call-one", tags["kinds"])
        self.assertFalse(g1._has_grammar({"response_format": {"type": "text"}}))
        grammar_rec = g1.synthetic_ask(("openai-chat", "A"),
                                       "tool-call-grammar", "A", 0, context={})
        self.assertIn(b'"type":"json_schema"', grammar_rec.body)

    def test_synthetic_security_and_admin_shapes(self):
        cors = g1.synthetic_ask(("security", "-"), "cors-allowed", "A", 0,
                                context={"cors_origins": ["https://allowed.example"]})
        self.assertEqual(cors.method, "OPTIONS")
        self.assertFalse(cors.include_key)
        self.assertIn(("Origin", "https://allowed.example"), cors.headers)
        cap = g1.synthetic_ask(("security", "-"), "body-over-cap", "A", 0,
                               context={"max_payload_mib": 1})
        self.assertGreater(len(cap.body), 1 << 20)
        cards = [g1.synthetic_ask(("/v1/cards", "-"), "admin", "A", i, context={})
                 for i in range(6)]
        self.assertTrue(any(a.method == "GET" for a in cards))
        self.assertTrue(any(b'"reserve"' in a.body for a in cards))
        self.assertTrue(any(b'"release"' in a.body for a in cards))
        slots = [g1.synthetic_ask(("/slots", "-"), "admin", "A", i, context={}).path
                 for i in range(3)]
        self.assertTrue(any("model=" in x for x in slots))
        self.assertTrue(all("X-Shadow-Request" not in dict(a.headers)
                            for a in cards))
        tok = g1.synthetic_ask(("/tokenize", "-"), "admin", "A", 0, context={})
        self.assertIn(b'"content"', tok.body)
        detok = g1.synthetic_ask(("/detokenize", "-"), "admin", "A", 3, context={})
        self.assertIn(b'"tokens":[0,0,0,0]', detok.body)
        templ = g1.synthetic_ask(("/apply-template", "-"), "admin", "A", 0, context={})
        self.assertIn(b'"messages"', templ.body)

    def test_fill_error_cell_reaches_five_of_each_kind(self):
        harness = td.DriverHarness(self)
        try:
            spec = {("errors", "-"): {
                "min": 5 * len(g1.ERROR_KINDS),
                "kinds": list(g1.ERROR_KINDS), "kind_min": 5,
                "allow_all_synthetic": True}}
            g1.fill_coverage(harness.session, spec, harness.report,
                             [{"alias": td.MODEL, "path": td.MODEL_PATH}],
                             context={"max_payload_mib": 1})
            counts = harness.report.report.cell_counts(("errors", "-"))
            self.assertGreaterEqual(counts["matched"], 25)
            for kind in g1.ERROR_KINDS:
                self.assertEqual(counts["kind_counts"].get(kind, 0), 5, kind)
        finally:
            harness.close()

    def test_two_security_profiles_reserve_and_release_host_allowance(self):
        harness = td.DriverHarness(self, api_key="shadow-api-key")
        try:
            for i in range(6):
                harness.report.add_request(("security", "-"), kind="cors-refused",
                                           request_id="rec-sec-%d" % i, matched=True)
            spec = {("security", "-"): {
                "min": 0, "kinds": ["missing-key-openai-chat", "host-not-allowed"],
                "kind_min": 5, "allow_all_synthetic": False}}
            # Profile A: keyed, Host skipped, 5-slot reserve left for B.
            g1.fill_coverage(
                harness.session, spec, harness.report,
                [{"alias": td.MODEL, "path": td.MODEL_PATH}],
                context={"skip_kinds": {"host-not-allowed"},
                         "reserve_synthetic": {"security": 5}})
            a_counts = harness.report.report.cell_counts(("security", "-"))
            self.assertEqual(a_counts["kind_counts"].get("missing-key-openai-chat"), 1)
            # Profile B: keyless, only Host; reserve must not be inherited.
            harness.session.api_key = None
            harness.python_stub.api_key = None
            harness.flowtilla_stub.api_key = None
            g1.fill_coverage(
                harness.session, spec, harness.report,
                [{"alias": td.MODEL, "path": td.MODEL_PATH}],
                context={"skip_kinds": set(g1.SECURITY_KINDS) - {"host-not-allowed"},
                         "reserve_synthetic": {}})
            b_counts = harness.report.report.cell_counts(("security", "-"))
            self.assertEqual(b_counts["kind_counts"].get("host-not-allowed"), 5)
            self.assertLessEqual(b_counts["synthetic"], b_counts["matched"] // 2)
        finally:
            harness.close()

    def test_fill_security_cell_uses_recorded_allowance_and_observed_auth(self):
        harness = td.DriverHarness(self, api_key="shadow-api-key")
        try:
            # The recording must provide half the cell (security is not an
            # all-synthetic cell): four recorded security requests stand in.
            for i in range(4):
                harness.report.add_request(("security", "-"), kind="cors-refused",
                                           request_id="rec-sec-%d" % i, matched=True)
            spec = {("security", "-"): {
                "min": 4, "kinds": ["missing-key-openai-chat",
                                    "wrong-key-openai-chat"],
                "kind_min": 2, "allow_all_synthetic": False}}
            g1.fill_coverage(harness.session, spec, harness.report,
                             [{"alias": td.MODEL, "path": td.MODEL_PATH}],
                             context={})
            counts = harness.report.report.cell_counts(("security", "-"))
            self.assertEqual(counts["kind_counts"].get("missing-key-openai-chat"), 2)
            self.assertEqual(counts["kind_counts"].get("wrong-key-openai-chat"), 2)
            self.assertLessEqual(counts["synthetic"], counts["matched"] // 2)
        finally:
            harness.close()

    def test_fill_skips_unsynthesizable_kind_without_abandoning_the_cell(self):
        harness = td.DriverHarness(self)
        try:
            for i in range(2):
                harness.report.add_request(("openai-chat", td.MODEL),
                                           kind="other", request_id="rec-half-%d" % i,
                                           matched=True)
            spec = {("openai-chat", td.MODEL): {
                "min": 2, "kinds": ["client-cancel", "streamed"],
                "allow_all_synthetic": False}}
            g1.fill_coverage(harness.session, spec, harness.report,
                             [{"alias": td.MODEL}], context={})
            counts = harness.report.report.cell_counts(("openai-chat", td.MODEL))
            self.assertIn("streamed", counts["kinds"])
            self.assertGreaterEqual(counts["matched"], 2)
        finally:
            harness.close()

    def test_fill_admin_cell_uses_route_cell_and_synthetic_allowance(self):
        harness = td.DriverHarness(self)
        try:
            harness.report.add_request(("/v1/models", "-"), kind="admin",
                                       request_id="recorded-admin", matched=True)
            spec = {("/v1/models", "-"): {
                "min": 2, "kinds": ["admin"], "allow_all_synthetic": False}}
            g1.fill_coverage(harness.session, spec, harness.report,
                             [{"alias": td.MODEL}], context={})
            counts = harness.report.report.cell_counts(("/v1/models", "-"))
            self.assertEqual(counts["matched"], 2)
            self.assertEqual(counts["synthetic"], 1)
            self.assertEqual(counts["kinds"], {"admin"})
        finally:
            harness.close()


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
            idle_unload=0.05, runs=runs, settle=0.0)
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
            counts = runner.run(["engine-death-mid-stream"])
            self.assertEqual(counts["engine-death-mid-stream"]["matched"], 1)
            self.assertEqual(harness.report.to_dict()["mismatches"], [])
        finally:
            harness.close()

    def test_default_rows_have_handlers_and_run_without_scripted_error(self):
        harness = td.DriverHarness(self)
        try:
            runner, _ = self._runner(harness, [])
            for row in g1.SCRIPTED_ROWS:
                self.assertTrue(hasattr(runner, "_row_" + row.replace("-", "_")), row)
            counts = runner.run()
            self.assertEqual(set(counts), set(g1.SCRIPTED_ROWS))
            kinds = [m["kind"] for m in harness.report.to_dict()["mismatches"]]
            self.assertNotIn("scripted-error", kinds)
            self.assertEqual(counts["load-makes-room"]["matched"], 1)
            self.assertEqual(counts["card-hold-wait"]["matched"], 1)
            self.assertEqual(counts["wake-from-sleep"]["matched"], 1)
            self.assertEqual(counts["ram-guard-refusal"]["matched"], 1)
            self.assertEqual(counts["conversation-cache-restart"]["matched"], 1)
        finally:
            harness.close()

    def test_load_makes_room_requires_two_cards(self):
        harness = td.DriverHarness(self)
        try:
            meminfo = harness.scratch / "meminfo"
            base = driver.default_hw_state()
            base["cards"] = base["cards"][:1]
            driver.runtime.write_meminfo(meminfo, base["ram"])
            runner = g1.ScriptedRunner(
                harness.session, models=self._models(),
                hw_states={"python": harness.py_state,
                           "flowtilla": harness.ft_state},
                meminfo=meminfo, base_state=base, idle_unload=0.05,
                runs=1, settle=0.0)
            counts = runner.run(["load-makes-room"])
            self.assertEqual(counts["load-makes-room"]["matched"], 0)
            kinds = [m["kind"] for m in harness.report.to_dict()["mismatches"]]
            self.assertIn("scripted-setup", kinds)
        finally:
            harness.close()

    def test_load_makes_room_restores_hardware_and_settles_after_change(self):
        harness = td.DriverHarness(self)
        try:
            meminfo = harness.scratch / "meminfo"
            base = driver.default_hw_state()
            driver.runtime.write_meminfo(meminfo, base["ram"])
            runner = g1.ScriptedRunner(
                harness.session, models=self._models(),
                hw_states={"python": harness.py_state,
                           "flowtilla": harness.ft_state},
                meminfo=meminfo, base_state=base, idle_unload=0.05,
                runs=1, settle=0.25)
            with mock.patch.object(g1.time, "sleep") as sleep:
                counts = runner.run(["load-makes-room"])
            self.assertEqual(counts["load-makes-room"]["matched"], 1)
            self.assertTrue(sleep.called)
            restored = driver.read_state_doc(harness.py_state)["cards"]
            self.assertEqual([c["total_mib"] for c in restored],
                             [c["total_mib"] for c in base["cards"]])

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
