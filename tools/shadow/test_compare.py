#!/usr/bin/env python3
"""The unit tests of tools/shadow/compare.py (SH1).

Deterministic and standard library only, per the shadow design (shadow.md
§4: a planted difference is reported; a clean replay passes). The scratch
rules files go under logs/tmp/sh1-compare/ (logs/ is out of git).

    python3 -m unittest -v tools/shadow/test_compare.py
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import compare

SCRATCH = os.path.join(str(compare.REPO_ROOT), "logs", "tmp", "sh1-compare")


def setUpModule():
    os.makedirs(SCRATCH, exist_ok=True)


def make_normalizer():
    return compare.Normalizer.load_rules()


def answer(status=200, headers=(), body=""):
    return compare.Answer(status=status, headers=tuple(headers), body=body)


CHAT_BODY = json.dumps({
    "id": "chatcmpl-aaa",
    "object": "chat.completion",
    "created": 1700000000,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                 "finish_reason": "stop"}],
})

SSE_BODY = (
    ": keep-alive\n"
    "\n"
    "event: message\n"
    'data: {"id": "chatcmpl-aaa", "created": 1, "choices": [{"delta": {"content": "he"}}]}\n'
    "\n"
    "event: message\n"
    'data: {"id": "chatcmpl-aaa", "created": 2, "choices": [{"delta": {"content": "y"}}]}\n'
    "\n"
    "data: [DONE]\n"
    "\n"
)


def kinds(mismatches):
    return [(m.kind, m.path) for m in mismatches]


class NormalizerTests(unittest.TestCase):

    def test_ids_numbered_by_first_appearance_and_reuse_renumbers(self):
        norm = compare.Normalizer(["^chatcmpl-[0-9a-f]+$", "^msg_[0-9A-Za-z]+$"],
                                  ["created", "timings"])
        out = norm.normalize({
            "first": "chatcmpl-aaa",
            "second": "chatcmpl-bbb",
            "third": "chatcmpl-aaa",
            "nested": {"id": "chatcmpl-bbb"},
        })
        self.assertEqual(out["first"], "<id:1>")
        self.assertEqual(out["second"], "<id:2>")
        self.assertEqual(out["third"], "<id:1>")
        self.assertEqual(out["nested"]["id"], "<id:2>")

    def test_mask_keys_mask_nested_keys_and_keep_the_key(self):
        norm = compare.Normalizer(["^chatcmpl-[0-9a-f]+$"], ["created", "timings"])
        out = norm.normalize({
            "created": 1700000000,
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"timings": {"prompt_n": 3}, "total": 9},
        })
        self.assertEqual(out["created"], "<masked:number>")
        self.assertEqual(out["usage"]["timings"], "<masked:object>")
        self.assertEqual(out["usage"]["total"], 9)
        self.assertEqual(out["choices"][0]["message"]["content"], "hi")

    def test_masking_keeps_the_json_kind_of_the_masked_value(self):
        norm = compare.Normalizer([], ["n", "b", "num", "s", "arr", "obj"])
        out = norm.normalize({"n": None, "b": True, "num": 3, "s": "x",
                              "arr": [1, 2], "obj": {"k": 1}})
        self.assertEqual(out["n"], "<masked:null>")
        self.assertEqual(out["b"], "<masked:bool>")
        self.assertEqual(out["num"], "<masked:number>")
        self.assertEqual(out["s"], "<masked:string>")
        self.assertEqual(out["arr"], "<masked:array>")
        self.assertEqual(out["obj"], "<masked:object>")
        self.assertNotEqual(compare.Normalizer([], ["timings"]).normalize({"timings": None}),
                            compare.Normalizer([], ["timings"]).normalize({"timings": {"a": 1}}))

    def test_a_string_that_only_contains_an_id_is_unchanged(self):
        norm = compare.Normalizer(["^chatcmpl-[0-9a-f]+$", "^msg_[0-9A-Za-z]+$"], [])
        out = norm.normalize({"text": "id is chatcmpl-abc123 done", "other": "msg_abc"})
        self.assertEqual(out["text"], "id is chatcmpl-abc123 done")
        self.assertEqual(out["other"], "<id:1>")

    def test_id_pattern_anchor_does_not_match_before_a_trailing_newline(self):
        # Python's `$` also matches before a trailing newline; the Rust
        # harness's `$` does not, so an id carrying a trailing newline is
        # kept, not replaced (regression: the `$` hardening).
        norm = compare.Normalizer(["^chatcmpl-[0-9a-f]+$"], [])
        out = norm.normalize({"a": "chatcmpl-abc\n", "b": "chatcmpl-abc"})
        self.assertEqual(out["a"], "chatcmpl-abc\n")
        self.assertEqual(out["b"], "<id:1>")
        # An unanchored pattern keeps the harness's search semantics.
        loose = compare.Normalizer(["chatcmpl-[0-9a-f]+"], [])
        self.assertEqual(loose.normalize({"x": "is chatcmpl-abc here"})["x"], "<id:1>")

    def test_the_repo_rules_load_and_are_used(self):
        norm = make_normalizer()
        self.assertTrue(norm.id_patterns)
        self.assertTrue(norm.mask_keys)
        out = norm.normalize({"id": "chatcmpl-abc123", "created": 1,
                              "keep": "plain text", "msg": "msg_x1"})
        self.assertEqual(out["id"], "<id:1>")
        self.assertEqual(out["created"], "<masked:number>")
        self.assertEqual(out["keep"], "plain text")
        self.assertEqual(out["msg"], "<id:2>")

    def test_rules_from_a_file_under_the_scratch_dir(self):
        path = os.path.join(SCRATCH, "test-compare-rules.json")
        with open(path, "w", encoding="utf-8") as sink:
            json.dump({"id_patterns": ["^file-[0-9]+$"], "mask_keys": ["k"]}, sink)
        try:
            norm = compare.Normalizer.load_rules(path)
            out = norm.normalize({"a": "file-1", "b": "chatcmpl-x", "k": 1})
            self.assertEqual(out["a"], "<id:1>")
            self.assertEqual(out["b"], "chatcmpl-x")
            self.assertEqual(out["k"], "<masked:number>")
        finally:
            os.remove(path)

    def test_load_rules_errors_mirror_the_harness(self):
        with self.assertRaises(ValueError) as caught:
            compare.Normalizer.load_rules(os.path.join(SCRATCH, "no-such-rules.json"))
        self.assertIn("cannot read", str(caught.exception))
        path = os.path.join(SCRATCH, "test-compare-bad.json")
        with open(path, "w", encoding="utf-8") as sink:
            sink.write("{not json")
        try:
            with self.assertRaises(ValueError) as caught:
                compare.Normalizer.load_rules(path)
            self.assertIn("bad json in", str(caught.exception))
        finally:
            os.remove(path)

    def test_diff_json_uses_json_scalar_semantics(self):
        self.assertEqual(compare.diff_json({"a": 1}, {"a": 1}), [])
        self.assertEqual(compare.diff_json({"a": 1.5}, {"a": 1.5}), [])
        self.assertEqual(compare.diff_json({"a": None}, {"a": None}), [])
        # Representation-strict, as serde_json's Number equality is:
        self.assertEqual(len(compare.diff_json({"a": 1}, {"a": 1.0})), 1)
        self.assertEqual(len(compare.diff_json({"a": 1.0}, {"a": 1})), 1)
        self.assertEqual(len(compare.diff_json({"a": 1}, {"a": True})), 1)
        self.assertEqual(len(compare.diff_json({"a": True}, {"a": False})), 1)
        diffs = compare.diff_json({"a": [1, 2]}, {"a": [1, 3]})
        self.assertEqual(diffs[0][0], "$.a[1]")


class JsonAnswerTests(unittest.TestCase):

    def setUp(self):
        self.norm = make_normalizer()

    def test_clean_json_answers_with_different_ids_and_clocks_match(self):
        ref = answer(headers=[("Content-Type", "application/json")], body=CHAT_BODY)
        flow = answer(headers=[("content-type", "application/json")], body=CHAT_BODY.replace(
            "chatcmpl-aaa", "chatcmpl-abc").replace("1700000000", "1700009999"))
        self.assertEqual(compare.compare_answers(ref, flow, self.norm), [])

    def test_an_id_reused_in_two_places_vs_two_distinct_ids_mismatch(self):
        reused = json.dumps({"first": "chatcmpl-aaa", "second": "chatcmpl-aaa"})
        distinct = json.dumps({"first": "chatcmpl-aaa", "second": "chatcmpl-bbb"})
        mismatches = compare.compare_answers(
            answer(body=reused), answer(body=distinct), self.norm, body_kind="json")
        self.assertEqual(kinds(mismatches), [("json-body", "$.second")])

    def test_planted_json_path_mismatch(self):
        flow_body = CHAT_BODY.replace('"content": "hi"', '"content": "ho"')
        mismatches = compare.compare_answers(answer(body=CHAT_BODY), answer(body=flow_body),
                                             self.norm, body_kind="json",
                                             cell=("openai", "m1"), event="ev1")
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0].kind, "json-body")
        self.assertEqual(mismatches[0].path, "$.choices[0].message.content")
        self.assertEqual(mismatches[0].cell, ("openai", "m1"))
        self.assertEqual(mismatches[0].event, "ev1")
        self.assertNotIn("hi", mismatches[0].detail)

    def test_missing_and_extra_keys_and_array_length(self):
        one = json.dumps({"a": 1, "list": [1, 2, 3]})
        two = json.dumps({"a": 1, "list": [1, 2]})
        mismatches = compare.compare_answers(answer(body=one), answer(body=two),
                                             self.norm, body_kind="json")
        paths = [path for _, path in kinds(mismatches)]
        self.assertIn("$.list", paths)
        three = json.dumps({"a": 1, "b": 2, "list": [1, 2, 3]})
        mismatches = compare.compare_answers(answer(body=one), answer(body=three),
                                             self.norm, body_kind="json")
        self.assertEqual(kinds(mismatches), [("json-body", "$.b")])

    def test_invalid_json_on_one_side_is_a_mismatch_without_body_text(self):
        mismatches = compare.compare_answers(answer(body=CHAT_BODY),
                                             answer(body="not json at all"),
                                             self.norm, body_kind="json")
        self.assertEqual(kinds(mismatches), [("json-body", "$")])
        self.assertNotIn("not json", mismatches[0].detail)

    def test_auto_mode_compares_json_and_falls_back_to_text(self):
        self.assertEqual(compare.compare_answers(answer(body=CHAT_BODY),
                                                 answer(body=CHAT_BODY), self.norm), [])
        text_ref = answer(body="plain text")
        text_flow = answer(body="plain text")
        self.assertEqual(compare.compare_answers(text_ref, text_flow, self.norm), [])
        self.assertEqual(kinds(compare.compare_answers(
            text_ref, answer(body="other text"), self.norm)), [("body", "$")])
        self.assertEqual(kinds(compare.compare_answers(
            answer(body=CHAT_BODY), text_flow, self.norm)), [("json-body", "$")])

    def test_max_json_diffs_caps_and_notes(self):
        big_ref = json.dumps({"k%d" % i: i for i in range(30)})
        big_flow = json.dumps({"k%d" % i: i + 1 for i in range(30)})
        mismatches = compare.compare_answers(answer(body=big_ref), answer(body=big_flow),
                                             self.norm, body_kind="json", max_json_diffs=5)
        self.assertEqual(len(mismatches), 6)
        self.assertIn("capped", mismatches[-1].detail)

    def test_int_and_float_and_bool_scalar_bodies_are_not_equal(self):
        # Representation-strict scalars, as serde_json compares them
        # (regression: the `_scalar_equal` fix).
        ref = json.dumps({"n": 1, "flag": True})
        flow = json.dumps({"n": 1.0, "flag": 1})
        mismatches = compare.compare_answers(answer(body=ref), answer(body=flow),
                                             self.norm, body_kind="json")
        paths = [path for _, path in kinds(mismatches)]
        self.assertIn("$.n", paths)
        self.assertIn("$.flag", paths)

    def test_auto_mode_invalid_json_detail_names_the_failing_side(self):
        mismatches = compare.compare_answers(answer(body=CHAT_BODY),
                                             answer(body="not json"), self.norm)
        self.assertEqual(kinds(mismatches), [("json-body", "$")])
        self.assertEqual(mismatches[0].detail, "the Flowtilla body is not valid JSON")
        mismatches = compare.compare_answers(answer(body="not json"),
                                             answer(body=CHAT_BODY), self.norm)
        self.assertEqual(mismatches[0].detail, "the reference body is not valid JSON")

    def test_auto_mode_detects_sse_from_content_type(self):
        # With the content-type saying event-stream, the auto kind applies
        # the SSE rules (comments ignored, frames compared) without the
        # driver naming the kind (regression: the `_is_event_stream` fix).
        stream = ": ping\n\nevent: message\ndata: {\"a\": 1}\n\n"
        comment_differs = ": pong\n\nevent: message\ndata: {\"a\": 1}\n\n"
        frame_differs = ": ping\n\nevent: message\ndata: {\"a\": 2}\n\n"
        headers = [("content-type", "text/event-stream")]
        self.assertEqual(compare.compare_answers(
            answer(headers=headers, body=stream),
            answer(headers=headers, body=comment_differs), self.norm), [])
        mismatches = compare.compare_answers(
            answer(headers=headers, body=stream),
            answer(headers=headers, body=frame_differs), self.norm)
        self.assertEqual(kinds(mismatches), [("sse-frame", "frames[0].data.a")])

    def test_answer_from_record_joins_chunks(self):
        record = {
            "status": 200,
            "resp_headers": [["Content-Type", "text/event-stream"]],
            "chunks": [[0, "data: {\"a\": 1}\n\n"], [5, "data: [DONE]\n\n"]],
        }
        built = compare.Answer.from_record(record)
        self.assertEqual(built.status, 200)
        self.assertEqual(built.headers, (("Content-Type", "text/event-stream"),))
        self.assertEqual(built.body, "data: {\"a\": 1}\n\ndata: [DONE]\n\n")


class HeaderAndStatusTests(unittest.TestCase):

    def setUp(self):
        self.norm = make_normalizer()

    def test_header_order_name_case_and_untracked_headers_may_differ(self):
        ref = answer(headers=[("Content-Type", "application/json"), ("Date", "x"),
                              ("Server", "a"), ("Content-Length", "10")], body=CHAT_BODY)
        flow = answer(headers=[("content-type", "application/json"), ("content-length", "10"),
                               ("server", "b"), ("date", "y")], body=CHAT_BODY)
        self.assertEqual(compare.compare_answers(ref, flow, self.norm), [])

    def test_planted_tracked_header_mismatch(self):
        ref = answer(headers=[("Content-Type", "application/json")], body=CHAT_BODY)
        flow = answer(headers=[("Content-Type", "text/html")], body=CHAT_BODY)
        mismatches = compare.compare_answers(ref, flow, self.norm)
        self.assertEqual(kinds(mismatches), [("header", "content-type")])
        self.assertIn("application/json", mismatches[0].detail)

    def test_tracked_header_present_on_one_side_only(self):
        ref = answer(headers=[("Retry-After", "30")], body=CHAT_BODY)
        flow = answer(body=CHAT_BODY)
        mismatches = compare.compare_answers(ref, flow, self.norm)
        self.assertEqual(kinds(mismatches), [("header", "retry-after")])
        self.assertIn("reference only", mismatches[0].detail)

    def test_repeated_header_values_join_like_the_harness(self):
        joined = [("Cache-Control", "no-cache"), ("Cache-Control", "no-store")]
        same_order = [("cache-control", "no-cache"), ("cache-control", "no-store")]
        other_order = [("cache-control", "no-store"), ("cache-control", "no-cache")]
        self.assertEqual(compare.compare_answers(
            answer(headers=joined), answer(headers=same_order), self.norm), [])
        self.assertEqual(len(compare.compare_answers(
            answer(headers=joined), answer(headers=other_order), self.norm)), 1)

    def test_planted_status_mismatch(self):
        mismatches = compare.compare_answers(answer(status=200), answer(status=500),
                                             self.norm, cell="c1", event="e1")
        self.assertEqual(kinds(mismatches), [("status", "status")])
        self.assertEqual(mismatches[0].detail, "200 != 500")
        self.assertEqual(mismatches[0].cell, "c1")
        self.assertEqual(mismatches[0].event, "e1")


class CorsTests(unittest.TestCase):

    def setUp(self):
        self.norm = make_normalizer()

    def test_cors_headers_compared_when_the_request_carries_origin(self):
        ref = answer(headers=[("Access-Control-Allow-Origin", "http://allowed")],
                     body=CHAT_BODY)
        flow = answer(headers=[("access-control-allow-origin", "http://other")],
                      body=CHAT_BODY)
        mismatches = compare.compare_answers(
            ref, flow, self.norm, request_headers=[("Origin", "http://allowed")])
        self.assertEqual(kinds(mismatches), [("cors-header", "access-control-allow-origin")])

    def test_cors_headers_not_compared_without_origin(self):
        ref = answer(headers=[("Access-Control-Allow-Origin", "http://allowed")],
                     body=CHAT_BODY)
        flow = answer(headers=[("access-control-allow-origin", "http://other")],
                      body=CHAT_BODY)
        self.assertEqual(compare.compare_answers(ref, flow, self.norm), [])
        self.assertEqual(compare.compare_answers(
            ref, flow, self.norm, request_headers=[("X-Other", "v")]), [])

    def test_cors_header_missing_on_one_side(self):
        ref = answer(headers=[("Access-Control-Allow-Origin", "http://allowed")],
                     body=CHAT_BODY)
        flow = answer(body=CHAT_BODY)
        mismatches = compare.compare_answers(
            ref, flow, self.norm, request_headers=[("Origin", "http://allowed")])
        self.assertEqual(kinds(mismatches), [("cors-header", "access-control-allow-origin")])


class SseAnswerTests(unittest.TestCase):

    def setUp(self):
        self.norm = make_normalizer()

    def test_clean_streams_match_with_comments_ids_and_line_endings_differing(self):
        flow_body = SSE_BODY.replace(": keep-alive\n", ": other ping\n").replace(
            "chatcmpl-aaa", "chatcmpl-abc").replace("\n", "\r\n")
        mismatches = compare.compare_answers(
            answer(headers=[("Content-Type", "text/event-stream"), ("Date", "one")],
                   body=SSE_BODY),
            answer(headers=[("content-type", "text/event-stream"), ("date", "two")],
                   body=flow_body),
            self.norm, body_kind="sse")
        self.assertEqual(mismatches, [])

    def test_planted_event_name_mismatch(self):
        flow_body = SSE_BODY.replace("event: message", "event: other", 1)
        mismatches = compare.compare_answers(answer(body=SSE_BODY), answer(body=flow_body),
                                             self.norm, body_kind="sse")
        self.assertEqual(kinds(mismatches), [("sse-frame", "frames[0].event")])

    def test_planted_data_mismatch_at_the_json_path(self):
        flow_body = SSE_BODY.replace('"content": "he"', '"content": "her"')
        mismatches = compare.compare_answers(answer(body=SSE_BODY), answer(body=flow_body),
                                             self.norm, body_kind="sse")
        self.assertEqual(kinds(mismatches), [("sse-frame", "frames[0].data.choices[0].delta.content")])

    def test_a_different_split_of_the_same_text_is_a_mismatch(self):
        one_frame = "data: {\"a\": 1}\ndata: {\"b\": 2}\n\n"
        two_frames = "data: {\"a\": 1}\n\ndata: {\"b\": 2}\n\n"
        mismatches = compare.compare_answers(answer(body=one_frame), answer(body=two_frames),
                                             self.norm, body_kind="sse")
        self.assertTrue(mismatches)
        self.assertEqual(kinds(mismatches)[0], ("sse-frame", "frames"))
        self.assertIn("array length 1 != 2", mismatches[0].detail)

    def test_frame_count_mismatch(self):
        mismatches = compare.compare_answers(answer(body=SSE_BODY),
                                             answer(body="data: [DONE]\n\n"),
                                             self.norm, body_kind="sse")
        self.assertTrue(any(kind == "sse-frame" for kind, _ in kinds(mismatches)))

    def test_ids_are_numbered_by_first_appearance_across_frames(self):
        stream_a = ("data: {\"id\": \"chatcmpl-a1\"}\n\ndata: {\"ref\": \"chatcmpl-b2\"}\n\n")
        stream_b = ("data: {\"id\": \"chatcmpl-c3\"}\n\ndata: {\"ref\": \"chatcmpl-d4\"}\n\n")
        stream_c = ("data: {\"id\": \"chatcmpl-c3\"}\n\ndata: {\"ref\": \"chatcmpl-c3\"}\n\n")
        self.assertEqual(compare.compare_answers(answer(body=stream_a), answer(body=stream_b),
                                                 self.norm, body_kind="sse"), [])
        self.assertNotEqual(compare.compare_answers(answer(body=stream_b), answer(body=stream_c),
                                                    self.norm, body_kind="sse"), [])

    def test_masked_keys_inside_sse_data(self):
        stream_a = "data: {\"created\": 1, \"keep\": \"v\"}\n\n"
        stream_b = "data: {\"created\": 99, \"keep\": \"v\"}\n\n"
        self.assertEqual(compare.compare_answers(answer(body=stream_a), answer(body=stream_b),
                                                 self.norm, body_kind="sse"), [])

    def test_id_retry_only_and_null_data_frames_follow_the_harness(self):
        # An id/retry-only frame is kept and compared by event/data only
        # (the pass bar §1.1 item 1 compares the event names and data);
        # `data: null` equals absent data (both parse to JSON null), while
        # an empty `data:` differs from absent data ("" vs null) - exactly
        # the way sse.rs parses them.
        self.assertEqual(compare.compare_answers(
            answer(body="id: 7\nretry: 5000\n\n"), answer(body="id: 8\n\n"),
            self.norm, body_kind="sse"), [])
        self.assertEqual(compare.compare_answers(
            answer(body="event: x\ndata: null\n\n"), answer(body="event: x\n\n"),
            self.norm, body_kind="sse"), [])
        # An empty `data:` differs from absent data ("" vs null) even with
        # the same event name - exactly the way sse.rs parses them.
        mismatches = compare.compare_answers(
            answer(body="event: x\ndata:\n\n"), answer(body="event: x\n\n"),
            self.norm, body_kind="sse")
        self.assertTrue(mismatches)
        self.assertTrue(all(mismatch.kind == "sse-frame" for mismatch in mismatches))


class EngineStreamTests(unittest.TestCase):

    def test_clean_streams_match(self):
        ref = {"e1": [b"GEN 8 1,2,3\n", b"STOP\n"]}
        flow = {"e1": [b"GEN 8 1,2,3\n", b"STOP\n"]}
        self.assertEqual(compare.compare_engine_streams(ref, flow), [])

    def test_per_run_session_numbers_and_cache_dirs_are_masked(self):
        ref = {"e1": [b"GEN 8 session=7 --conversation-cache-dir /run/a/conversations 1,2\n"]}
        flow = {"e1": [b"GEN 8 session=99 --conversation-cache-dir /run/b/conversations 1,2\n"]}
        self.assertEqual(compare.compare_engine_streams(ref, flow), [])
        ref2 = {"e1": [b"GEN 8 /other/place/conversations 1,2\n"]}
        flow2 = {"e1": [b"GEN 8 /another/place/conversations 1,2\n"]}
        self.assertEqual(compare.compare_engine_streams(ref2, flow2), [])

    def test_cross_engine_order_within_the_window_is_not_compared(self):
        ref = [("e1", b"GEN 8 1\n"), ("e2", b"SLEEP\n"), ("e1", b"STOP\n")]
        flow = [("e2", b"SLEEP\n"), ("e1", b"GEN 8 1\n"), ("e1", b"STOP\n")]
        self.assertEqual(compare.compare_engine_streams(ref, flow), [])

    def test_chunk_boundaries_do_not_matter(self):
        ref = {"e1": [b"GEN 8 1,2\nST", b"OP\n"]}
        flow = {"e1": [b"GEN 8 ", b"1,2\nSTOP\n"]}
        self.assertEqual(compare.compare_engine_streams(ref, flow), [])

    def test_planted_byte_mismatch_carries_engine_index_and_masked_excerpt(self):
        ref = {"e1": [b"GEN 8 1,2,3\n", b"STOP\n"]}
        flow = {"e1": [b"GEN 8 1,2,4\n", b"STOP\n"]}
        mismatches = compare.compare_engine_streams(ref, flow, cell="c", event="e")
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:e1[0]")])
        self.assertEqual(mismatches[0].cell, "c")
        self.assertEqual(mismatches[0].event, "e")
        self.assertIn("GEN 8 <ids>", mismatches[0].excerpt)
        self.assertNotIn("1,2,3", mismatches[0].excerpt)
        self.assertNotIn("1,2,4", mismatches[0].excerpt)

    def test_same_engine_command_order_matters(self):
        ref = {"e1": [b"GEN 8 1\n", b"STOP\n"]}
        flow = {"e1": [b"STOP\n", b"GEN 8 1\n"]}
        mismatches = compare.compare_engine_streams(ref, flow)
        self.assertEqual([path for _, path in kinds(mismatches)],
                         ["engine:e1[0]", "engine:e1[1]"])

    def test_engine_present_on_one_side_only(self):
        ref = {"e1": [b"STOP\n"], "e2": [b"SLEEP\n"]}
        flow = {"e1": [b"STOP\n"]}
        mismatches = compare.compare_engine_streams(ref, flow)
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:e2")])
        self.assertIn("reference window only", mismatches[0].detail)

    def test_command_count_differs(self):
        ref = {"e1": [b"STOP\n", b"GEN 8 1\n"]}
        flow = {"e1": [b"STOP\n"]}
        mismatches = compare.compare_engine_streams(ref, flow)
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:e1")])
        self.assertIn("command count differs: 2 != 1", mismatches[0].detail)

    def test_excerpt_never_holds_the_prompt(self):
        secret = "TOP-SECRET PROMPT TEXT"
        head = "GENT 8 temp=0.7 %d" % len(secret)
        ref = {"e1": [("%s\n%s\nSTOP\n" % (head, secret)).encode()]}
        flow = {"e1": [("%s\n%s\nSTOP\n" % (head, secret + "!")).encode()]}
        mismatches = compare.compare_engine_streams(ref, flow)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("<prompt-body>", mismatches[0].excerpt)
        self.assertNotIn("TOP-SECRET", mismatches[0].excerpt)
        ids_ref = {"e1": [b"GEN 8 99,88,77\n"]}
        ids_flow = {"e1": [b"GEN 8 99,88,66\n"]}
        mismatches = compare.compare_engine_streams(ids_ref, ids_flow)
        self.assertIn("<ids>", mismatches[0].excerpt)
        self.assertNotIn("99,88,77", mismatches[0].excerpt)

    def test_json_records_are_equal_as_json(self):
        norm = make_normalizer()
        ref = {"lb0": [b'{"model": "m1", "prompt": "chatcmpl-aaa"}\n']}
        flow = {"lb0": [b'{"model": "m1", "prompt": "chatcmpl-abc"}\n']}
        self.assertEqual(compare.compare_engine_streams(ref, flow, json_records=True,
                                                        normalizer=norm), [])
        flow2 = {"lb0": [b'{"model": "m1", "prompt": "chatcmpl-abc", "extra": 1}\n']}
        mismatches = compare.compare_engine_streams(ref, flow2, json_records=True,
                                                    normalizer=norm)
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:lb0[0].extra")])

    def test_multiline_json_record_is_one_unit(self):
        # A body with newlines of its own is one record: the window is no
        # longer concatenated and split on LF (regression: the record-unit
        # fix).
        norm = make_normalizer()
        body = b'{\n  "model": "m1",\n  "prompt": "chatcmpl-aaa"\n}\n'
        same = body.replace(b"chatcmpl-aaa", b"chatcmpl-abc")
        self.assertEqual(compare.compare_engine_streams(
            {"lb0": [body]}, {"lb0": [same]}, json_records=True, normalizer=norm), [])

    def test_adjacent_json_records_keep_their_boundaries_and_order(self):
        norm = make_normalizer()
        ref = {"lb0": [b'{"a": 1}', b'{"a": 2}']}
        flow = {"lb0": [b'{"a": 2}', b'{"a": 1}']}
        mismatches = compare.compare_engine_streams(ref, flow, json_records=True,
                                                    normalizer=norm)
        paths = [path for _, path in kinds(mismatches)]
        self.assertIn("engine:lb0[0].a", paths)
        self.assertIn("engine:lb0[1].a", paths)

    def test_unparsable_json_record_is_a_structured_mismatch(self):
        norm = make_normalizer()
        ref = {"lb0": [b'{"secret": "TOP-SECRET BODY"}']}
        flow = {"lb0": [b"not json at all"]}
        mismatches = compare.compare_engine_streams(ref, flow, json_records=True,
                                                    normalizer=norm)
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:lb0[0]")])
        self.assertIn("not valid JSON", mismatches[0].detail)
        self.assertNotIn("TOP-SECRET", mismatches[0].detail)

    def test_two_unparsable_records_compare_by_their_masked_text(self):
        norm = make_normalizer()
        self.assertEqual(compare.compare_engine_streams(
            {"lb0": [b"not json"]}, {"lb0": [b"not json"]},
            json_records=True, normalizer=norm), [])
        mismatches = compare.compare_engine_streams(
            {"lb0": [b"not json"]}, {"lb0": [b"other text"]},
            json_records=True, normalizer=norm)
        self.assertEqual(kinds(mismatches), [("engine-stream", "engine:lb0[0]")])

    def test_json_record_count_differs(self):
        norm = make_normalizer()
        mismatches = compare.compare_engine_streams(
            {"lb0": [b'{"a": 1}', b'{"a": 2}']}, {"lb0": [b'{"a": 1}']},
            json_records=True, normalizer=norm)
        self.assertTrue(any("record count differs" in mismatch.detail
                            for mismatch in mismatches))

    def test_excerpt_masks_multiline_prompt_bodies(self):
        # A GENT/PROMPT body may span several lines; every line of the body
        # up to the next command boundary stands for <prompt-body>
        # (regression: the multi-line body fix).
        secret = "TOP-SECRET LINE ONE\nTOP-SECRET LINE TWO"
        head = "GENT 8 temp=0.7 %d" % len(secret.encode())
        ref = {"e1": [("%s\n%s\nSTOP\n" % (head, secret)).encode()]}
        flow = {"e1": [("%s\n%sx\nSTOP\n" % (head, secret)).encode()]}
        mismatches = compare.compare_engine_streams(ref, flow)
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0].path, "engine:e1[2]")
        self.assertIn("<prompt-body>", mismatches[0].excerpt)
        self.assertNotIn("TOP-SECRET", mismatches[0].excerpt)
        self.assertNotIn("LINE", mismatches[0].excerpt)

    def test_custom_masks_replace_the_defaults(self):
        masks = [compare.MaskRule("handle", r"\bhandle=[0-9]+\b", "handle=<masked>")]
        ref = {"e1": [b"PMATCH handle=12\n"]}
        flow = {"e1": [b"PMATCH handle=99\n"]}
        self.assertEqual(compare.compare_engine_streams(ref, flow, masks), [])
        self.assertNotEqual(compare.compare_engine_streams(ref, flow), [])

    def test_max_per_engine_caps_the_reported_diffs(self):
        ref = {"e1": [b"GEN 8 %d\n" % i for i in range(10)]}
        flow = {"e1": [b"GEN 8 %d\n" % (i + 100) for i in range(10)]}
        mismatches = compare.compare_engine_streams(ref, flow, max_per_engine=3)
        self.assertEqual(len(mismatches), 4)
        self.assertIn("further command differences not shown", mismatches[-1].detail)

    def test_max_per_engine_caps_json_record_field_diffs(self):
        ref = {"e1": [json.dumps({"a": 1, "b": 1, "c": 1, "d": 1})]}
        flow = {"e1": [json.dumps({"a": 2, "b": 2, "c": 2, "d": 2})]}
        mismatches = compare.compare_engine_streams(
            ref, flow, json_records=True, max_per_engine=3)
        self.assertEqual(len(mismatches), 4)
        self.assertTrue(mismatches[0].path.startswith("engine:e1[0].a"))
        self.assertIn("further record differences not shown (capped)",
                      mismatches[-1].detail)


def cards_doc(residents, reserved_by=None, card=0):
    return {"cards": [{"card": card, "free_mib": 100, "reserved_by": reserved_by,
                       "residents": residents, "last_error": None}]}


class SnapshotTests(unittest.TestCase):

    def setUp(self):
        self.norm = make_normalizer()

    def test_clean_snapshots_ignore_fields_outside_residents_and_holds(self):
        ref = {
            "/slots": {"slots": [{"model": "m1", "replica": 0, "state": "ready", "tok_s": 12.5}]},
            "/v1/cards": cards_doc(["m1"]),
            "/v1/status": {"service": "basalt", "model": "m1", "loaded": True, "uptime_s": 99},
            "/v1/models": {"object": "list", "data": [
                {"id": "m1", "created": 1, "status": {"value": "loaded"}, "asleep": False}]},
        }
        flow = json.loads(json.dumps(ref))
        flow["/slots"]["slots"][0]["tok_s"] = 30.0
        flow["/slots"]["slots"][0]["waited_s"] = 1.0
        flow["/v1/status"]["uptime_s"] = 5
        flow["/v1/status"]["last_request_at"] = 12345
        flow["/v1/models"]["data"][0]["created"] = 42
        flow["/v1/models"]["data"][0]["meta"] = {"n_ctx": 4096}
        self.assertEqual(compare.compare_snapshots(ref, flow, self.norm), [])

    def test_resident_order_and_card_order_within_a_resident_are_not_compared(self):
        ref = {"/v1/cards": {"cards": [
            {"card": 0, "reserved_by": None, "residents": ["m1", "m2"], "gpu": [0, 1]},
            {"card": 1, "reserved_by": None, "residents": [], "gpu": [1]},
        ]}}
        flow = {"/v1/cards": {"cards": [
            {"card": 1, "reserved_by": None, "residents": [], "gpu": [1]},
            {"card": 0, "reserved_by": None, "residents": ["m2", "m1"], "gpu": [1, 0]},
        ]}}
        self.assertEqual(compare.compare_snapshots(ref, flow, self.norm), [])

    def test_planted_resident_mismatch_at_the_json_path(self):
        ref = {"/v1/cards": cards_doc(["m1"])}
        flow = {"/v1/cards": cards_doc(["m2"])}
        mismatches = compare.compare_snapshots(ref, flow, self.norm,
                                               cell=("openai", "m1"), event="ev1")
        self.assertTrue(mismatches)
        for mismatch in mismatches:
            self.assertEqual(mismatch.kind, "snapshot-resident")
            self.assertTrue(mismatch.path.startswith("/v1/cards:$.cards[0].residents"))
        self.assertEqual(mismatches[0].cell, ("openai", "m1"))
        self.assertEqual(mismatches[0].event, "ev1")

    def test_planted_resident_state_mismatch(self):
        ref = {"/slots": {"slots": [{"model": "m1", "state": "ready"}]}}
        flow = {"/slots": {"slots": [{"model": "m1", "state": "parked"}]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([m.kind for m in mismatches], ["snapshot-resident", "snapshot-resident"])
        self.assertIn("reference only", mismatches[0].detail)
        self.assertIn("Flowtilla only", mismatches[1].detail)

    def test_planted_hold_mismatch_from_a_card_row(self):
        ref = {"/v1/cards": cards_doc(["m1"], reserved_by=None)}
        flow = {"/v1/cards": cards_doc(["m1"], reserved_by="hold-work")}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual(kinds(mismatches), [("snapshot-hold", "/v1/cards:$.cards[0]")])
        self.assertIn("Flowtilla only", mismatches[0].detail)

    def test_hold_container_shape(self):
        ref = {"/v1/status": {"holds": [{"holder": "work-a", "cards": [0, 1], "state": "held"}]}}
        flow = {"/v1/status": {"holds": [{"holder": "work-a", "cards": [1, 0], "state": "held"}]}}
        self.assertEqual(compare.compare_snapshots(ref, flow, self.norm), [])
        flow["/v1/status"]["holds"][0]["holder"] = "work-b"
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([m.kind for m in mismatches], ["snapshot-hold", "snapshot-hold"])

    def test_state_derived_from_boolean_flags(self):
        ref = {"/v1/models": {"models": [{"id": "m1", "asleep": True}]}}
        flow = {"/v1/models": {"models": [{"id": "m1", "asleep": False}]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([m.kind for m in mismatches], ["snapshot-resident", "snapshot-resident"])

    def test_planted_resident_moved_between_cards_is_a_mismatch(self):
        # The owning card travels with the resident, so moving a resident
        # from card 0 to card 1 is reported, not a false pass (regression:
        # the parent-identity fix); the mismatch path names the card.
        ref = {"/v1/cards": {"cards": [
            {"card": 0, "reserved_by": None, "residents": ["m1"], "last_error": None},
            {"card": 1, "reserved_by": None, "residents": [], "last_error": None},
        ]}}
        flow = {"/v1/cards": {"cards": [
            {"card": 0, "reserved_by": None, "residents": [], "last_error": None},
            {"card": 1, "reserved_by": None, "residents": ["m1"], "last_error": None},
        ]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([mismatch.kind for mismatch in mismatches],
                         ["snapshot-resident", "snapshot-resident"])
        paths = [mismatch.path for mismatch in mismatches]
        self.assertTrue(any("card=0" in path for path in paths))
        self.assertTrue(any("card=1" in path for path in paths))

    def test_planted_model_state_difference_under_data(self):
        # The OpenAI `/v1/models` shape answers the list under `data`; a
        # state difference there is reported (regression: the `data`
        # container fix - it used to false-pass).
        ref = {"/v1/models": {"object": "list", "data": [
            {"id": "m1", "status": {"value": "loaded"}, "asleep": False}]}}
        flow = {"/v1/models": {"object": "list", "data": [
            {"id": "m1", "status": {"value": "unloaded"}, "asleep": False}]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([mismatch.kind for mismatch in mismatches],
                         ["snapshot-resident", "snapshot-resident"])
        for mismatch in mismatches:
            self.assertTrue(mismatch.path.startswith("/v1/models:$.data[0]"))

    def test_openai_list_shape_reports_each_resident_once(self):
        # `data` and `models` carry the same list; the identical tuple
        # counts once per document, so a planted difference is reported
        # once, not per key.
        entry = {"id": "m1", "status": {"value": "loaded"}}
        ref = {"/v1/models": {"object": "list", "data": [entry], "models": [entry]}}
        flow = json.loads(json.dumps(ref))
        self.assertEqual(compare.compare_snapshots(ref, flow, self.norm), [])
        flow["/v1/models"]["data"][0]["status"] = {"value": "unloaded"}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual(len(mismatches), 1)
        self.assertTrue(mismatches[0].path.startswith("/v1/models:$.data[0]"))

    def test_identical_residents_in_one_container_keep_their_count(self):
        # Dedup only folds the same list repeated across containers of one
        # parent (the OpenAI data/models alias). Two identical entries in
        # one list are two residents, so a count-only difference fails.
        entry = {"id": "m1", "status": {"value": "loaded"}}
        ref = {"/v1/models": {"data": [entry]}}
        flow = {"/v1/models": {"data": [entry, entry]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([m.kind for m in mismatches], ["snapshot-resident"])

    def test_identical_holds_in_one_container_keep_their_count(self):
        hold = {"holder": "work", "cards": [0], "state": "held"}
        ref = {"/v1/status": {"holds": [hold]}}
        flow = {"/v1/status": {"holds": [hold, hold]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual([m.kind for m in mismatches], ["snapshot-hold"])

    def test_dict_and_list_placements_compare_canonically(self):
        # Placement/shape figures are dicts or lists: they must not raise
        # in the multiset comparison and must compare canonically
        # (regression: the `_canonical` fix).
        ref = {"/slots": {"slots": [
            {"model": "m1", "state": "ready", "placement": {"kind": "pp", "gpus": [0, 1]}}]}}
        same = json.loads(json.dumps(ref))
        self.assertEqual(compare.compare_snapshots(ref, same, self.norm), [])
        other = {"/slots": {"slots": [
            {"model": "m1", "state": "ready", "placement": {"kind": "tp", "gpus": [0, 1]}}]}}
        mismatches = compare.compare_snapshots(ref, other, self.norm)
        self.assertEqual([mismatch.kind for mismatch in mismatches],
                         ["snapshot-resident", "snapshot-resident"])
        list_ref = {"/slots": {"slots": [{"model": "m1", "shape": [1, 2]}]}}
        list_same = {"/slots": {"slots": [{"model": "m1", "shape": [1, 2]}]}}
        self.assertEqual(compare.compare_snapshots(list_ref, list_same, self.norm), [])
        int_ref = {"/slots": {"slots": [{"model": "m1", "placement": {"mib": 1}}]}}
        float_ref = {"/slots": {"slots": [{"model": "m1", "placement": {"mib": 1.0}}]}}
        mismatches = compare.compare_snapshots(int_ref, float_ref, self.norm)
        self.assertEqual([mismatch.kind for mismatch in mismatches],
                         ["snapshot-resident", "snapshot-resident"])

    def test_invalid_json_body_is_a_snapshot_mismatch(self):
        ref = {"/slots": {"slots": []}}
        flow = {"/slots": "not json"}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual(kinds(mismatches), [("snapshot", "/slots")])
        self.assertIn("not valid JSON", mismatches[0].detail)

    def test_route_answered_by_one_side_only(self):
        ref = {"/slots": {"slots": []}}
        flow = {}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertEqual(kinds(mismatches), [("snapshot", "/slots")])
        self.assertIn("reference only", mismatches[0].detail)

    def test_extract_helpers_find_residents_and_holds_with_paths(self):
        doc = self.norm.normalize({
            "cards": [{"card": 0, "reserved_by": "work", "residents": ["m1"]}],
            "holds": [{"holder": "work", "cards": [2], "state": "held"}],
        })
        residents = compare.extract_residents(doc)
        holds = compare.extract_holds(doc)
        self.assertEqual(residents[0][0], "$.cards[0].residents[0]")
        self.assertEqual(residents[0][1][0], "m1")
        self.assertEqual(residents[0][2], ("card", 0))
        self.assertEqual([path for path, _, _ in holds][0], "$.holds[0]")
        self.assertIn("$.cards[0]", [path for path, _, _ in holds])


    def test_snapshot_parent_identity_that_is_a_dict_does_not_crash(self):
        ref = {"/v1/cards": {"cards": [{"card": {"slot": 0, "tags": [1, 2]},
                                             "residents": ["m1"]}]}}
        flow = {"/v1/cards": {"cards": [{"card": {"slot": 1, "tags": [1, 2]},
                                              "residents": ["m1"]}]}}
        mismatches = compare.compare_snapshots(ref, flow, self.norm)
        self.assertTrue(mismatches)

class ReportTests(unittest.TestCase):

    def make_report(self, **kwargs):
        base: dict = {"reference_commit": "refcommit", "flowtilla_commit": "flowcommit",
                      "recording": {"start": "2026-12-17T00:00:00Z",
                                    "end": "2026-12-17T04:00:00Z"}}
        base.update(kwargs)
        return compare.Report(**base)

    def test_request_counts_dedupe_by_id_and_track_kinds_and_synthetic(self):
        report = self.make_report()
        cell = ("/v1/chat/completions", "m1")
        report.add_request(cell, kind="streamed", request_id="r1")
        report.add_request(cell, kind="streamed", request_id="r1")
        report.add_request(cell, kind="tool-call", synthetic=True, request_id="r2")
        report.add_request(cell, request_id="r3", matched=False)
        data = report.to_dict()
        counts = data["cells"]["/v1/chat/completions / m1"]
        self.assertEqual(counts["matched"], 2)
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["synthetic"], 1)
        self.assertEqual(counts["kinds"], ["streamed", "tool-call"])

    def test_kind_minimum_requires_each_kind_count_and_multiple_kinds_per_request(self):
        spec = {("errors", "-"): {"min": 10, "kinds": ["a", "b"],
                                  "kind_min": 5, "allow_all_synthetic": True}}
        report = self.make_report(coverage=spec)
        for i in range(6):
            report.add_request(("errors", "-"), kind="a", request_id="a%d" % i)
        for i in range(4):
            report.add_request(("errors", "-"), kind="b", request_id="b%d" % i)
        verdict = report.verdict()
        self.assertFalse(verdict["pass"])
        self.assertIn("kind b: 4 matched requests, 5 required", " ".join(verdict["reasons"]))
        report.add_request(("errors", "-"), kind="b", request_id="b4")
        self.assertTrue(report.verdict()["pass"])
        # one request can exhibit several kinds and is counted once per kind
        report.add_request(("openai-chat", "m1"), kinds={"streamed", "tool-call-one"},
                           request_id="r1")
        counts = report.cell_counts(("openai-chat", "m1"))
        self.assertEqual(counts["kind_counts"],
                         {"streamed": 1, "tool-call-one": 1})

    def test_verdict_pass_when_everything_is_met(self):
        report = self.make_report(
            coverage={("/v1/chat/completions", "m1"): {"min": 2, "kinds": ["streamed"]}},
            register_rows=[compare.RegisterRow(id="R-001",
                                               reason="error message wording differs",
                                               acceptor="agent review")])
        report.add_request(("/v1/chat/completions", "m1"), kind="streamed", request_id="r1")
        report.add_request(("/v1/chat/completions", "m1"), kind="streamed", request_id="r2")
        report.add_scripted_row("wake-from-sleep", matched=5, runs=5)
        report.add_mismatch(compare.Mismatch("status", None, None, "status", "200 != 500"),
                            register_row="R-001")
        verdict = report.verdict()
        self.assertTrue(verdict["pass"])
        data = report.to_dict()
        self.assertEqual(data["register_rows_used"], ["R-001"])
        self.assertEqual(data["mismatches"][0]["register_row"], "R-001")
        self.assertTrue(data["mismatches"][0]["explained"])

    def test_verdict_fails_on_an_unexplained_mismatch(self):
        report = self.make_report()
        report.add_mismatch(compare.Mismatch("status", None, None, "status", "200 != 500"))
        verdict = report.verdict()
        self.assertFalse(verdict["pass"])
        self.assertIn("no register row cited", " ".join(verdict["reasons"]))

    def test_verdict_fails_on_short_cells_missing_kinds_and_synthetic_over_half(self):
        report = self.make_report(
            coverage={("/v1/chat/completions", "m1"): {"min": 10, "kinds": ["streamed"]},
                      ("/v1/messages", "m1"): {"min": 1, "kinds": ["tool_use"]}})
        report.add_request(("/v1/chat/completions", "m1"), kind="other", request_id="r1")
        for i in range(4):
            report.add_request(("/v1/messages", "m1"), kind="tool_use", synthetic=True,
                               request_id="s%d" % i)
        verdict = report.verdict()
        reasons = " ".join(verdict["reasons"])
        self.assertFalse(verdict["pass"])
        self.assertIn("1 matched requests, 10 required", reasons)
        self.assertIn("kinds missing: streamed", reasons)
        self.assertIn("more than half", reasons)

    def test_synthetic_cap_has_an_error_kind_exemption(self):
        report = self.make_report(
            coverage={("errors", None): {"min": 1, "allow_all_synthetic": True}})
        for i in range(5):
            report.add_request(("errors", None), synthetic=True, request_id="e%d" % i)
        self.assertTrue(report.verdict()["pass"])

    def test_verdict_fails_without_commits_or_recording(self):
        report = compare.Report(reference_commit=None, flowtilla_commit="flowcommit")
        verdict = report.verdict()
        reasons = " ".join(verdict["reasons"])
        self.assertFalse(verdict["pass"])
        self.assertIn("recording set is not named", reasons)
        self.assertIn("commits must both be named", reasons)

    def test_scripted_rows_need_their_matched_runs(self):
        report = self.make_report(scripted_min=5)
        report.add_scripted_row("wake", matched=2, runs=3)
        report.add_scripted_row("wake", matched=2, runs=2)
        verdict = report.verdict()
        self.assertFalse(verdict["pass"])
        self.assertIn("scripted row wake: 4 matched runs, 5 required", " ".join(verdict["reasons"]))
        self.assertEqual(report.to_dict()["scripted_rows"]["wake"], {"matched": 4, "runs": 5})

    def test_required_scripted_rows_must_have_been_added(self):
        # A required scripted row that was never added fails the verdict:
        # an omitted row cannot slip through (regression: required_scripted).
        report = self.make_report(required_scripted=["wake", "hold-wait"])
        report.add_scripted_row("wake", matched=5, runs=5)
        verdict = report.verdict()
        self.assertFalse(verdict["pass"])
        self.assertIn("scripted row hold-wait: required but never added",
                      " ".join(verdict["reasons"]))

    def test_all_required_scripted_rows_added_passes(self):
        report = self.make_report(
            required_scripted=["wake"],
            coverage={("errors", None): {"min": 0, "allow_all_synthetic": True}})
        report.add_scripted_row("wake", matched=5, runs=5)
        self.assertTrue(report.verdict()["pass"])

    def test_unknown_register_row_id_does_not_suppress(self):
        report = self.make_report()
        report.add_mismatch(compare.Mismatch("status", None, None, "status", "200 != 500"),
                            register_row="R-NOPE")
        verdict = report.verdict()
        self.assertFalse(verdict["pass"])
        self.assertIn("register row R-NOPE is not defined", " ".join(verdict["reasons"]))
        self.assertEqual(report.to_dict()["register_rows_used"], [])
        self.assertFalse(report.to_dict()["mismatches"][0]["explained"])

    def test_register_row_scope_kinds_cells_and_paths(self):
        row = compare.RegisterRow(id="R-1", reason="error message wording",
                                  acceptor="agent review",
                                  kinds=("json-body",),
                                  cells=(("/v1/chat/completions", "m1"),),
                                  paths=("$.choices",))
        report = self.make_report(register_rows=[row])
        covered = compare.Mismatch("json-body", ("/v1/chat/completions", "m1"), None,
                                   "$.choices[0].message.content", "value differs")
        report.add_mismatch(covered, register_row="R-1")
        other_kind = compare.Mismatch("status", ("/v1/chat/completions", "m1"), None,
                                      "status", "200 != 500")
        report.add_mismatch(other_kind, register_row="R-1")
        other_cell = compare.Mismatch("json-body", ("/v1/messages", "m2"), None,
                                      "$.choices[0]", "value differs")
        report.add_mismatch(other_cell, register_row="R-1")
        check = [c for c in report.verdict()["checks"] if c["name"] == "mismatches"][0]
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["unexplained"]), 2)

    def test_register_row_path_prefix_respects_boundaries(self):
        row = compare.RegisterRow(id="R-1", reason="wording", acceptor="agent review",
                                  paths=("$.choices",))
        report = self.make_report(register_rows=[row])
        inside = compare.Mismatch("json-body", None, None, "$.choices[0].x", "value differs")
        outside = compare.Mismatch("json-body", None, None, "$.choice_x", "value differs")
        report.add_mismatch(inside, register_row="R-1")
        report.add_mismatch(outside, register_row="R-1")
        check = [c for c in report.verdict()["checks"] if c["name"] == "mismatches"][0]
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["unexplained"]), 1)
        self.assertIn("$.choice_x", check["unexplained"][0]["path"])

    def test_scripted_row_scoped_register_row(self):
        row = compare.RegisterRow(id="R-1", reason="wording", acceptor="agent review",
                                  scripted_rows=("wake",))
        report = self.make_report(register_rows=[row])
        scoped = compare.Mismatch("snapshot-resident", None, None, "/slots:$.slots[0]", "differs")
        report.add_mismatch(scoped, register_row="R-1", scripted_row="wake")
        unscoped = compare.Mismatch("snapshot-resident", None, None, "/slots:$.slots[1]", "differs")
        report.add_mismatch(unscoped, register_row="R-1")
        check = [c for c in report.verdict()["checks"] if c["name"] == "mismatches"][0]
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["unexplained"]), 1)
        self.assertEqual(report.to_dict()["register_rows_used"], ["R-1"])

    def test_register_row_definitions_are_validated(self):
        report = self.make_report()
        with self.assertRaises(ValueError):
            report.add_register_row(compare.RegisterRow(id="", reason="r", acceptor="a"))
        with self.assertRaises(ValueError):
            report.add_register_row(compare.RegisterRow(id="R-1", reason="", acceptor="a"))
        with self.assertRaises(ValueError):
            report.add_register_row("R-1")
        report.add_register_row(compare.RegisterRow(id="R-1", reason="r", acceptor="a"))
        with self.assertRaises(ValueError):
            report.add_register_row(compare.RegisterRow(id="R-1", reason="r2", acceptor="a"))

    def test_synthetic_half_denominator_is_the_matched_requests(self):
        # 6 synthetic of 10 matched (10 more unmatched): over half of the
        # matched requests although under half of all added ones
        # (regression: the denominator fix).
        report = self.make_report(
            coverage={("/v1/chat/completions", "m1"): {"min": 10, "kinds": []}})
        for i in range(6):
            report.add_request(("/v1/chat/completions", "m1"), synthetic=True,
                               request_id="s%d" % i)
        for i in range(4):
            report.add_request(("/v1/chat/completions", "m1"), request_id="r%d" % i)
        for i in range(10):
            report.add_request(("/v1/chat/completions", "m1"), request_id="u%d" % i,
                               matched=False)
        reasons = " ".join(report.verdict()["reasons"])
        self.assertIn("6 synthetic of 10 matched requests (more than half)", reasons)

    def test_no_body_or_excerpt_text_reaches_the_report(self):
        secret = "TOP-SECRET PROMPT TEXT"
        norm = make_normalizer()
        ref = compare.Answer(status=200, body=json.dumps({"text": secret}))
        flow = compare.Answer(status=200, body=json.dumps({"text": secret + "!"}))
        mismatches = compare.compare_answers(ref, flow, norm, body_kind="json")
        self.assertTrue(mismatches)
        report = self.make_report()
        for mismatch in mismatches:
            report.add_mismatch(mismatch, register_row="R-001")
        engine_ref = {"e1": [("GENT 8 10\n%s\n" % secret).encode()]}
        engine_flow = {"e1": [("GENT 8 10\n%sx\n" % secret).encode()]}
        for mismatch in compare.compare_engine_streams(engine_ref, engine_flow):
            report.add_mismatch(mismatch)
        rendered = json.dumps(report.to_dict())
        markdown = report.render_markdown()
        self.assertNotIn(secret, rendered)
        self.assertNotIn(secret, markdown)
        self.assertNotIn("TOP-SECRET", rendered + markdown)

    def test_markdown_renders_counts_paths_and_register_rows_only(self):
        report = self.make_report(
            coverage={("/v1/chat/completions", "m1"): {"min": 1, "kinds": ["streamed"]}},
            register_rows=[compare.RegisterRow(id="R-002", reason="error message wording",
                                               acceptor="agent review",
                                               paths=("$.choices",))])
        report.add_request(("/v1/chat/completions", "m1"), kind="streamed", request_id="r1")
        report.add_scripted_row("hold-wait", matched=5)
        report.add_mismatch(compare.Mismatch("json-body", ("/v1/chat/completions", "m1"),
                                             "ev1", "$.choices[0].message.content",
                                             "value differs"), register_row="R-002")
        markdown = report.render_markdown()
        self.assertIn("**PASS**", markdown)
        self.assertIn("/v1/chat/completions / m1", markdown)
        self.assertIn("$.choices[0].message.content", markdown)
        self.assertIn("R-002", markdown)
        self.assertIn("refcommit", markdown)
        self.assertIn("flowcommit", markdown)
        self.assertIn("2026-12-17T00:00:00Z", markdown)
        data = report.to_dict()
        self.assertEqual(data["mismatches"][0]["kind"], "json-body")
        self.assertNotIn("detail", data["mismatches"][0])
        self.assertNotIn("excerpt", data["mismatches"][0])


if __name__ == "__main__":
    unittest.main()