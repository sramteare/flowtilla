import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPLAY = os.path.join(HERE, "replay.py")
RESP_BODY = b'{"ok": true}'
TRICKLE_CHUNKS = 12
TRICKLE_INTERVAL = 0.15
TRICKLE_BYTES = 10
HEADER_TRICKLE_INTERVAL = 0.15
HEADER_TRICKLE_BYTES = (b"HTTP/1.1 200 OK\r\n"
                        b"Content-Length: 2\r\n"
                        b"\r\n"
                        b"ok")


def make_record(id_, method="GET", path="/", req_headers=None, req_body="",
                req_body_b64=False, start="2025-01-01T00:00:00.000Z"):
    return {
        "v": 1,
        "id": id_,
        "start": start,
        "method": method,
        "path": path,
        "req_headers": list(req_headers) if req_headers else [],
        "req_body": req_body,
        "req_body_b64": req_body_b64,
        "status": 200,
        "resp_headers": [],
        "chunks": [],
        "end_ms": 1.0,
        "error": None,
    }


def write_records(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_results(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TargetHandler(BaseHTTPRequestHandler):
    requests = []
    lock = threading.Lock()

    def log_message(self, format, *args):
        pass

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        with TargetHandler.lock:
            TargetHandler.requests.append({
                "method": self.command,
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "header_list": list(self.headers.items()),
                "body": body,
                "t": time.monotonic(),
            })
        if self.path == "/sse":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in (1, 2, 3):
                self.wfile.write(('data: {"n": %d}\n\n' % i).encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.05)
            return
        if self.path == "/trickle":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length",
                             str(TRICKLE_CHUNKS * TRICKLE_BYTES))
            self.end_headers()
            for i in range(TRICKLE_CHUNKS):
                if i:
                    time.sleep(TRICKLE_INTERVAL)
                try:
                    self.wfile.write(b"x" * TRICKLE_BYTES)
                    self.wfile.flush()
                except OSError:
                    return
            return
        if self.path == "/big":
            payload = b"x" * 1000
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/slow":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"AAA")
            self.wfile.flush()
            time.sleep(1.0)
            self.wfile.write(b"BBB")
            self.wfile.flush()
            return
        if self.path == "/delay":
            time.sleep(0.5)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(RESP_BODY)))
            self.end_headers()
            self.wfile.write(RESP_BODY)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(RESP_BODY)))
        self.end_headers()
        self.wfile.write(RESP_BODY)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_PATCH = _handle
    do_DELETE = _handle


class TestReplay(unittest.TestCase):
    def setUp(self):
        TargetHandler.requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.target = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_replay(self, *extra, env=None, target=None):
        cmd = [sys.executable, REPLAY, "--target",
               target or self.target] + list(extra)
        e = dict(os.environ)
        if env:
            e.update(env)
        return subprocess.run(cmd, capture_output=True, text=True, env=e)

    def test_a_two_records_arrive_byte_equal(self):
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        recs = [
            make_record("aa", method="POST", path="/v1/chat/completions",
                        req_headers=[["content-type", "application/json"]],
                        req_body=body),
            make_record("bb", method="GET", path="/v1/models?limit=5"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        results = read_results(outfile)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertEqual(r["status"], 200)
            self.assertEqual(r["body"], '{"ok": true}')
            self.assertIsNone(r["error"])
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0]["method"], "POST")
        self.assertEqual(reqs[0]["path"], "/v1/chat/completions")
        self.assertEqual(reqs[0]["body"], body.encode("utf-8"))
        self.assertEqual(reqs[1]["method"], "GET")
        self.assertEqual(reqs[1]["path"], "/v1/models?limit=5")
        self.assertEqual(reqs[1]["body"], b"")

    def test_b_headers_filtered_and_env_key(self):
        recs = [
            make_record("cc", method="POST", path="/v1/thing",
                        req_headers=[["x-custom", "abc123"],
                                     ["authorization", "<redacted>"],
                                     ["cookie", "<redacted>"],
                                     ["content-type", "application/json"]],
                        req_body="{}"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            env={"FLOWTILLA_REPLAY_KEY": "K-SECRET"})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        req = reqs[0]
        self.assertEqual(req["headers"].get("x-custom"), "abc123")
        self.assertNotIn("cookie", req["headers"])
        self.assertEqual(req["headers"].get("authorization"), "Bearer K-SECRET")
        results = read_results(outfile)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], 200)
        with open(outfile, "r", encoding="utf-8") as f:
            self.assertNotIn("K-SECRET", f.read())
        self.assertNotIn("K-SECRET", p.stdout + p.stderr)

    def test_c_pace_recorded_and_asap(self):
        recs = [
            make_record("r1", method="POST", path="/v1/chat/completions",
                        req_body='{"a": 1}',
                        start="2025-01-01T00:00:00.000Z"),
            make_record("r2", method="POST", path="/v1/chat/completions",
                        req_body='{"a": 2}',
                        start="2025-01-01T00:00:00.600Z"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        write_records(infile, recs)
        out1 = os.path.join(self.dir, "out1.jsonl")
        p = self.run_replay("--file", infile, "--out", out1)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = sorted(TargetHandler.requests, key=lambda r: r["t"])
        self.assertEqual(len(reqs), 2)
        self.assertGreaterEqual(reqs[1]["t"] - reqs[0]["t"], 0.5)

        TargetHandler.requests = []
        out2 = os.path.join(self.dir, "out2.jsonl")
        p = self.run_replay("--file", infile, "--out", out2,
                            "--pace", "asap", "--concurrency", "2")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = sorted(TargetHandler.requests, key=lambda r: r["t"])
        self.assertEqual(len(reqs), 2)
        self.assertLess(reqs[1]["t"] - reqs[0]["t"], 0.3)

    def test_d_skip_admin(self):
        recs = [
            make_record("adm1", method="POST", path="/v1/load"),
            make_record("adm2", method="POST", path="/v1/cards", req_body="{}"),
            make_record("adm3", method="GET", path="/sleep"),
            make_record("ok1", method="GET", path="/v1/cards"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile, "--skip-admin")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        results = read_results(outfile)
        self.assertEqual(len(results), 4)
        by_id = {r["id"]: r for r in results}
        for rid in ("adm1", "adm2", "adm3"):
            self.assertEqual(by_id[rid]["skipped"], "admin")
            self.assertIsNone(by_id[rid]["status"])
        self.assertIsNone(by_id["ok1"]["skipped"])
        self.assertEqual(by_id["ok1"]["status"], 200)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["method"], "GET")
        self.assertEqual(reqs[0]["path"], "/v1/cards")

    def test_e_nonce(self):
        openai_with = json.dumps({"model": "m", "messages": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "hi"}]})
        openai_without = json.dumps({"model": "m", "messages": [
            {"role": "user", "content": "hi"}]})
        anthropic = json.dumps({"model": "m", "system": "sys prompt",
                                "messages": [{"role": "user", "content": "hi"}]})
        responses = json.dumps({"model": "m", "instructions": "inst",
                                "input": "hi"})
        recs = [
            make_record("n1", method="POST", path="/v1/chat/completions",
                        req_body=openai_with),
            make_record("n2", method="POST", path="/v1/chat/completions",
                        req_body=openai_without),
            make_record("n3", method="POST", path="/v1/messages",
                        req_body=anthropic),
            make_record("n4", method="POST", path="/v1/responses",
                        req_body=responses),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        out1 = os.path.join(self.dir, "out1.jsonl")
        out2 = os.path.join(self.dir, "out2.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", out1, "--nonce")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        results = read_results(out1)
        self.assertEqual(len(results), 4)
        run_id = results[0]["run"]
        for r in results:
            self.assertEqual(r["run"], run_id)
        self.assertEqual(len(run_id), 32)
        self.assertTrue(all(c in "0123456789abcdef" for c in run_id))

        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 4)
        prefix = "run " + run_id + "\n"

        b1 = json.loads(reqs[0]["body"])
        self.assertEqual(b1["messages"][0],
                         {"role": "system", "content": prefix + "sys prompt"})
        self.assertEqual(b1["messages"][1]["content"], "hi")

        b2 = json.loads(reqs[1]["body"])
        self.assertEqual(b2["messages"][0],
                         {"role": "system", "content": "run " + run_id})
        self.assertEqual(b2["messages"][1]["role"], "user")

        b3 = json.loads(reqs[2]["body"])
        self.assertEqual(b3["system"], prefix + "sys prompt")

        b4 = json.loads(reqs[3]["body"])
        self.assertEqual(b4["instructions"], prefix + "inst")

        p2 = self.run_replay("--file", infile, "--out", out2, "--nonce")
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        run_id2 = read_results(out2)[0]["run"]
        self.assertNotEqual(run_id2, run_id)

    def test_f_include_usage(self):
        streamed = json.dumps({"model": "m", "stream": True,
                               "stream_options": {"include_obfuscation": False},
                               "messages": []})
        plain = json.dumps({"model": "m", "messages": []})
        recs = [
            make_record("u1", method="POST", path="/v1/chat/completions",
                        req_body=streamed),
            make_record("u2", method="POST", path="/v1/chat/completions",
                        req_body=plain),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--include-usage")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 2)
        b1 = json.loads(reqs[0]["body"])
        self.assertTrue(b1["stream_options"]["include_usage"])
        self.assertFalse(b1["stream_options"]["include_obfuscation"])
        self.assertEqual(reqs[1]["body"], plain.encode("utf-8"))

    def test_g_sse_timing(self):
        recs = [make_record("s1", method="GET", path="/sse")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        results = read_results(outfile)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertEqual(r["status"], 200)
        self.assertIsNotNone(r["t_first_byte_ms"])
        self.assertLess(r["t_first_byte_ms"], r["t_end_ms"])
        self.assertEqual(r["body"].count("data:"), 3)
        for i in (1, 2, 3):
            self.assertIn('data: {"n": %d}' % i, r["body"])

    def test_h_bad_input_and_dead_target(self):
        good = make_record("h1", method="GET", path="/v1/models")
        infile = os.path.join(self.dir, "in.jsonl")
        with open(infile, "w", encoding="utf-8") as f:
            f.write(json.dumps(good) + "\n")
            f.write('{"v": 2, "id": "x"}\n')
        outfile = os.path.join(self.dir, "out.jsonl")
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(TargetHandler.requests, [])
        combined = p.stdout + p.stderr
        self.assertIn("in.jsonl", combined)
        self.assertIn("line 2", combined)

        self.server.shutdown()
        self.server.server_close()
        infile2 = os.path.join(self.dir, "in2.jsonl")
        write_records(infile2, [make_record("h2", method="GET",
                                            path="/v1/models")])
        outfile2 = os.path.join(self.dir, "out2.jsonl")
        p = self.run_replay("--file", infile2, "--out", outfile2)
        self.assertEqual(p.returncode, 1)
        results = read_results(outfile2)
        self.assertEqual(len(results), 1)
        self.assertIsNone(results[0]["status"])
        self.assertIsInstance(results[0]["error"], str)
        self.assertTrue(results[0]["error"])

    def test_key_trailing_newline_stripped(self):
        recs = [make_record("k1", method="POST", path="/v1/thing",
                            req_body="{}")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            env={"FLOWTILLA_REPLAY_KEY": "K-SECRET\n"})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["headers"].get("authorization"),
                         "Bearer K-SECRET")
        with open(outfile, "r", encoding="utf-8") as f:
            self.assertNotIn("K-SECRET", f.read())

    def test_key_with_control_char_exits_2(self):
        recs = [make_record("k2", method="GET", path="/v1/models")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            env={"FLOWTILLA_REPLAY_KEY": "K\rSECRET"})
        self.assertEqual(p.returncode, 2)
        combined = p.stdout + p.stderr
        self.assertNotIn("K\rSECRET", combined)
        self.assertNotIn("SECRET", combined)
        self.assertEqual(TargetHandler.requests, [])
        if os.path.exists(outfile):
            with open(outfile, "r", encoding="utf-8") as f:
                self.assertNotIn("SECRET", f.read())

    def test_pace_recorded_sorts_by_start(self):
        recs = [
            make_record("late", method="POST", path="/second", req_body="{}",
                        start="2025-01-01T00:00:00.600Z"),
            make_record("early", method="POST", path="/first", req_body="{}",
                        start="2025-01-01T00:00:00.000Z"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual([r["path"] for r in reqs], ["/first", "/second"])
        by_id = {r["id"]: r for r in read_results(outfile)}
        gap = by_id["late"]["t_send_ms"] - by_id["early"]["t_send_ms"]
        self.assertGreaterEqual(gap, 590)

    def test_pace_recorded_missing_start_exits_2(self):
        recs = [make_record("nostart", method="GET", path="/v1/models")]
        del recs[0]["start"]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 2)
        combined = p.stdout + p.stderr
        self.assertIn("in.jsonl", combined)
        self.assertIn("line 1", combined)
        self.assertEqual(TargetHandler.requests, [])

        recs = [make_record("bad", method="GET", path="/v1/models",
                            start="not-a-time")]
        infile2 = os.path.join(self.dir, "in2.jsonl")
        write_records(infile2, recs)
        p = self.run_replay("--file", infile2, "--out", outfile)
        self.assertEqual(p.returncode, 2)
        combined = p.stdout + p.stderr
        self.assertIn("in2.jsonl", combined)
        self.assertIn("line 1", combined)
        self.assertEqual(TargetHandler.requests, [])

    def test_empty_body_sends_no_content_length(self):
        recs = [make_record("e1", method="GET", path="/v1/models")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        self.assertNotIn("content-length", reqs[0]["headers"])
        self.assertEqual(reqs[0]["body"], b"")

    def test_sse_chunks_timed(self):
        recs = [make_record("s2", method="GET", path="/sse")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = read_results(outfile)[0]
        self.assertEqual(len(r["chunks"]), 3)
        self.assertFalse(r["chunks_b64"])
        self.assertLess(r["chunks"][0][0], r["chunks"][1][0])
        self.assertLess(r["chunks"][1][0], r["chunks"][2][0])
        self.assertGreaterEqual(r["t_end_ms"] - r["t_first_byte_ms"], 90)
        self.assertEqual(r["body"].count("data:"), 3)
        for i in (1, 2, 3):
            self.assertIn('data: {"n": %d}' % i, r["chunks"][i - 1][1])

    def test_cut_at_recorded_chunk_size(self):
        rec = make_record("cut1", method="GET", path="/big")
        rec["error"] = "client disconnected"
        rec["chunks"] = [[0, "0123456789"]]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, [rec])
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = read_results(outfile)[0]
        self.assertEqual(r["status"], 200)
        self.assertEqual(r["bytes"], 10)
        self.assertEqual(r["body"], "x" * 10)
        self.assertTrue(r["cut"])

    def test_nonce_flag(self):
        oai_bad = json.dumps({"model": "m", "messages": [
            {"role": "system",
             "content": [{"type": "image", "source": {"data": "x"}}]},
            {"role": "user", "content": "hi"}]})
        anth_bad = json.dumps({"model": "m", "system": None,
                               "messages": [{"role": "user", "content": "hi"}]})
        resp_bad = json.dumps({"model": "m", "instructions": 42,
                               "input": "hi"})
        oai_good = json.dumps({"model": "m", "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"}]})
        recs = [
            make_record("nb1", method="POST", path="/v1/chat/completions",
                        req_body=oai_bad),
            make_record("nb2", method="POST", path="/v1/messages",
                        req_body=anth_bad),
            make_record("nb3", method="POST", path="/v1/responses",
                        req_body=resp_bad),
            make_record("nb4", method="POST", path="/v1/chat/completions",
                        req_body=oai_good),
            make_record("nb5", method="GET", path="/v1/models"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile, "--nonce")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        by_id = {r["id"]: r for r in read_results(outfile)}
        self.assertFalse(by_id["nb1"]["nonce"])
        self.assertFalse(by_id["nb2"]["nonce"])
        self.assertFalse(by_id["nb3"]["nonce"])
        self.assertTrue(by_id["nb4"]["nonce"])
        self.assertFalse(by_id["nb5"]["nonce"])
        reqs = TargetHandler.requests
        self.assertEqual(json.loads(reqs[0]["body"]), json.loads(oai_bad))
        self.assertEqual(json.loads(reqs[1]["body"]), json.loads(anth_bad))
        self.assertEqual(json.loads(reqs[2]["body"]), json.loads(resp_bad))

        out2 = os.path.join(self.dir, "out2.jsonl")
        p = self.run_replay("--file", infile, "--out", out2)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for r in read_results(out2):
            self.assertIsNone(r["nonce"])

    def test_recorded_headers_sent_in_order_unfolded(self):
        recs = [make_record("hd1", method="POST", path="/v1/thing",
                            req_headers=[["x-b", "1"], ["x-a", "2"],
                                         ["x-dup", "one"], ["x-dup", "two"]],
                            req_body="{}")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        req = TargetHandler.requests[0]
        pairs = [(k, v) for k, v in req["header_list"]
                 if k.lower().startswith("x-")]
        self.assertEqual(pairs, [("x-b", "1"), ("x-a", "2"),
                                 ("x-dup", "one"), ("x-dup", "two")])

    def test_bad_base64_body_exits_2(self):
        rec = make_record("b64bad", method="POST", path="/v1/thing",
                          req_body="not base64!!", req_body_b64=True)
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, [rec])
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 2)
        combined = p.stdout + p.stderr
        self.assertIn("in.jsonl", combined)
        self.assertIn("line 1", combined)
        self.assertEqual(TargetHandler.requests, [])

    def test_timeout_bounds_whole_request(self):
        recs = [make_record("t1", method="GET", path="/slow")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--timeout", "0.4")
        self.assertEqual(p.returncode, 1)
        r = read_results(outfile)[0]
        self.assertEqual(r["error"], "timeout")
        self.assertEqual(r["status"], 200)
        self.assertEqual(r["bytes"], 3)
        self.assertEqual(r["body"], "AAA")
        self.assertEqual(len(r["chunks"]), 1)
        self.assertEqual(r["chunks"][0][1], "AAA")

    def test_body_byte_equal_odd_spacing(self):
        body = '{  "model" : "m",  "text" : "héllo wörld ✓", "n" : [ 1 , 2 ] }'
        recs = [make_record("be1", method="POST", path="/v1/thing",
                            req_body=body)]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["body"], body.encode("utf-8"))

    def test_asap_concurrency_two_overlap(self):
        recs = [
            make_record("d1", method="GET", path="/delay"),
            make_record("d2", method="GET", path="/delay"),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--pace", "asap", "--concurrency", "2")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = sorted(TargetHandler.requests, key=lambda r: r["t"])
        self.assertEqual(len(reqs), 2)
        self.assertLess(reqs[1]["t"] - reqs[0]["t"], 0.3)

    def test_model_option_sets_model(self):
        body = json.dumps({"model": "old", "messages": []})
        recs = [make_record("mo1", method="POST",
                            path="/v1/chat/completions", req_body=body)]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--model", "new")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 1)
        b = json.loads(reqs[0]["body"])
        self.assertEqual(b["model"], "new")

    def test_skip_admin_delete_cards(self):
        recs = [make_record("dc1", method="DELETE", path="/v1/cards")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--skip-admin")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = read_results(outfile)[0]
        self.assertEqual(r["skipped"], "admin")
        self.assertEqual(TargetHandler.requests, [])

    def test_nonce_more_shapes(self):
        anth_list = json.dumps({"model": "m", "system": [
            {"type": "text", "text": "sys"},
            {"type": "text", "text": "more"}],
            "messages": [{"role": "user", "content": "hi"}]})
        anth_no_sys = json.dumps({"model": "m",
                                  "messages": [{"role": "user",
                                                "content": "hi"}]})
        resp_no_inst = json.dumps({"model": "m", "input": "hi"})
        count = json.dumps({"model": "m", "system": "sys", "messages": []})
        recs = [
            make_record("x1", method="POST", path="/v1/messages",
                        req_body=anth_list),
            make_record("x2", method="POST", path="/v1/messages",
                        req_body=anth_no_sys),
            make_record("x3", method="POST", path="/v1/responses",
                        req_body=resp_no_inst),
            make_record("x4", method="POST", path="/v1/messages/count_tokens",
                        req_body=count),
        ]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile, "--nonce")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        results = read_results(outfile)
        run_id = results[0]["run"]
        prefix = "run " + run_id + "\n"
        reqs = TargetHandler.requests
        self.assertEqual(len(reqs), 4)
        b1 = json.loads(reqs[0]["body"])
        self.assertEqual(b1["system"][0]["text"], prefix + "sys")
        self.assertEqual(b1["system"][1]["text"], "more")
        b2 = json.loads(reqs[1]["body"])
        self.assertEqual(b2["system"], "run " + run_id)
        b3 = json.loads(reqs[2]["body"])
        self.assertEqual(b3["instructions"], "run " + run_id)
        b4 = json.loads(reqs[3]["body"])
        self.assertEqual(b4["system"], prefix + "sys")

    def test_recorded_accept_encoding_sent_once_with_host(self):
        recs = [make_record("ae1", method="GET", path="/v1/models",
                            req_headers=[["accept-encoding", "gzip"]])]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        req = TargetHandler.requests[0]
        ae = [v for k, v in req["header_list"]
              if k.lower() == "accept-encoding"]
        self.assertEqual(ae, ["gzip"])
        hosts = [v for k, v in req["header_list"] if k.lower() == "host"]
        self.assertEqual(len(hosts), 1)
        self.assertEqual(hosts[0], self.target.split("//", 1)[1])

    def test_empty_body_recorded_content_length_sends_zero(self):
        recs = [make_record("cl0", method="POST", path="/v1/thing",
                            req_headers=[["content-length", "0"]],
                            req_body="")]
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, recs)
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        req = TargetHandler.requests[0]
        cl = [v for k, v in req["header_list"]
              if k.lower() == "content-length"]
        self.assertEqual(cl, ["0"])
        self.assertEqual(req["body"], b"")

    def test_short_or_quote_key_exits_2_without_naming_key(self):
        infile = os.path.join(self.dir, "in.jsonl")
        outfile = os.path.join(self.dir, "out.jsonl")
        write_records(infile, [make_record("k3", method="GET",
                                           path="/v1/models")])
        for key in ("ABC12", 'AB"CD\\EF', "AB\\CD\\EF"):
            TargetHandler.requests = []
            p = self.run_replay("--file", infile, "--out", outfile,
                                env={"FLOWTILLA_REPLAY_KEY": key})
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            self.assertNotIn(key, p.stderr)
            self.assertEqual(TargetHandler.requests, [])

    def test_out_inside_git_checkout_exits_2_without_file(self):
        subprocess.run(["git", "init", self.dir], capture_output=True, check=True)
        infile = os.path.join(self.dir, "in.jsonl")
        write_records(infile, [make_record("g1", method="GET",
                                           path="/v1/models")])
        outfile = os.path.join(self.dir, "out.jsonl")
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(outfile))
        self.assertEqual(TargetHandler.requests, [])

    def test_out_results_file_is_mode_0600(self):
        recs = [make_record("m1", method="GET", path="/v1/models")]
        infile = os.path.join(self.dir, "in.jsonl")
        write_records(infile, recs)
        outfile = os.path.join(self.dir, "out.jsonl")
        p = self.run_replay("--file", infile, "--out", outfile)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(os.stat(outfile).st_mode & 0o777, 0o600)

    def test_trickle_response_is_bounded_by_the_absolute_deadline(self):
        recs = [make_record("tr1", method="GET", path="/trickle")]
        infile = os.path.join(self.dir, "in.jsonl")
        write_records(infile, recs)
        outfile = os.path.join(self.dir, "out.jsonl")
        p = self.run_replay("--file", infile, "--out", outfile,
                            "--timeout", "0.35")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        r = read_results(outfile)[0]
        self.assertEqual(r["error"], "timeout")
        self.assertEqual(r["status"], 200)
        self.assertGreaterEqual(r["t_end_ms"], 300)
        self.assertLess(r["t_end_ms"], 430)
        self.assertLess(r["bytes"], TRICKLE_CHUNKS * TRICKLE_BYTES)

    def test_header_trickle_is_bounded_by_the_absolute_deadline(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def serve():
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            try:
                for byte in HEADER_TRICKLE_BYTES:
                    conn.sendall(bytes([byte]))
                    time.sleep(HEADER_TRICKLE_INTERVAL)
            except OSError:
                pass
            finally:
                conn.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            recs = [make_record("ht1", method="GET", path="/")]
            infile = os.path.join(self.dir, "in.jsonl")
            write_records(infile, recs)
            outfile = os.path.join(self.dir, "out.jsonl")
            p = self.run_replay("--file", infile, "--out", outfile,
                                "--timeout", "0.35",
                                target="http://127.0.0.1:%d" % port)
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            r = read_results(outfile)[0]
            self.assertEqual(r["error"], "timeout")
            self.assertIsNone(r["status"])
            self.assertEqual(r["bytes"], 0)
            self.assertGreaterEqual(r["t_end_ms"], 300)
            self.assertLess(r["t_end_ms"], 600)
        finally:
            thread.join(timeout=5.0)
            srv.close()
