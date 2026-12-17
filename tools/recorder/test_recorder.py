"""Tests for the opt-in HTTP recording proxy (tools/recorder/recorder.py)."""

import base64
import contextlib
import datetime
import http.client
import http.server
import importlib.util
import io
import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import typing
import unittest

RECORDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recorder.py')
LISTENING_PREFIX = 'listening on '


def load_recorder_module():
    spec = importlib.util.spec_from_file_location('recorder_under_test', RECORDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UpstreamServer(http.server.ThreadingHTTPServer):
    gate: threading.Event
    gate_timed_out: bool
    last_request: typing.Optional[dict]


class UpstreamHandler(http.server.BaseHTTPRequestHandler):

    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        pass

    @property
    def _up(self):
        return typing.cast(UpstreamServer, self.server)

    def _remember(self, body):
        self._up.last_request = {
            'method': self.command,
            'path': self.path,
            'body': body,
            'headers': {k.lower(): v for k, v in self.headers.items()},
            'header_order': [k.lower() for k, _ in self.headers.items()],
            'cl_count': sum(1 for k, _ in self.headers.items()
                            if k.lower() == 'content-length'),
        }

    def _read_body(self):
        length = self.headers.get('Content-Length')
        if length is not None:
            return self.rfile.read(int(length))
        if (self.headers.get('Transfer-Encoding') or '').lower() == 'chunked':
            return self._read_chunked_body()
        return b''

    def _read_chunked_body(self):
        data = b''
        while True:
            line = self.rfile.readline().strip()
            size = int(line.split(b';')[0], 16)
            if size == 0:
                self.rfile.readline()
                break
            data += self.rfile.read(size)
            self.rfile.readline()
        return data

    def do_GET(self):
        if self.path.startswith('/events'):
            self._remember(b'')
            self._serve_sse()
            return
        if self.path.startswith('/204'):
            self._remember(b'')
            self.send_response(204)
            self.end_headers()
            return
        if self.path.startswith('/teapot'):
            self._remember(b'')
            out = b'{"ok": true}'
            self.send_response(418, "I'm A Teapot Custom")
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        if self.path.startswith('/cookies'):
            self._remember(b'')
            out = b'{"ok": true}'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Set-Cookie', 'session=SECRET-C; Path=/')
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        self._remember(b'')
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('X-Test', 'upstream-42')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self._read_body()
        self._remember(body)
        self.send_response(201)
        self.send_header('Content-Type', 'application/json')
        self.send_header('X-Test', 'upstream-42')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        for part in (b'{"ok": ', b'true}'):
            self.wfile.write(b'%x\r\n' % len(part) + part + b'\r\n')
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b'0\r\n\r\n')
        self.wfile.flush()

    def do_HEAD(self):
        self._remember(b'')
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain')
        self.end_headers()

    def _serve_sse(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

        def send_chunk(text):
            payload = text.encode('utf-8')
            self.wfile.write(b'%x\r\n' % len(payload) + payload + b'\r\n')
            self.wfile.flush()

        send_chunk('event: 1\ndata: one\n\n')
        if not self._up.gate.wait(timeout=10):
            self._up.gate_timed_out = True
        send_chunk('event: 2\ndata: two\n\n')
        send_chunk('event: 3\ndata: three\n\n')
        self.wfile.write(b'0\r\n\r\n')
        self.wfile.flush()


class RawUpstreamServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    on_conn: typing.Optional[typing.Callable] = None


class RawUpstreamHandler(socketserver.BaseRequestHandler):
    def handle(self):
        server = typing.cast(RawUpstreamServer, self.server)
        if server.on_conn is not None:
            server.on_conn(self.request)


class RecorderProxyTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = os.path.join(self.tmp, 'store')
        self.proxy = None
        self.proxy_port = None
        self.upstream = UpstreamServer(('127.0.0.1', 0), UpstreamHandler)
        self.upstream.gate = threading.Event()
        self.upstream.gate_timed_out = False
        self.upstream.last_request = None
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()
        self.upstream_url = 'http://127.0.0.1:%d' % self.upstream.server_address[1]

    def tearDown(self):
        self.stop_proxy()
        self.upstream.gate.set()
        self.upstream.shutdown()
        self.upstream.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def start_proxy(self, store=None, extra_args=(), upstream=None):
        store = self.store if store is None else store
        cmd = [sys.executable, RECORDER, 'proxy',
               '--listen', '127.0.0.1:0',
               '--upstream', self.upstream_url if upstream is None else upstream,
               '--store', store] + list(extra_args)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdout is not None, 'proxy stdout pipe missing'
        line = proc.stdout.readline()
        if not line:
            self.proxy = proc
            return None, proc
        if not line.startswith(LISTENING_PREFIX):
            proc.terminate()
            proc.wait(timeout=10)
            self._close_streams(proc)
            self.fail('proxy stdout was %r, expected a %r line' % (line, LISTENING_PREFIX.strip()))
        hostport = line.strip()[len(LISTENING_PREFIX):]
        self.proxy_port = int(hostport.rsplit(':', 1)[1])
        self.proxy = proc
        return self.proxy_port, proc

    def stop_proxy(self):
        proc = self.proxy
        self.proxy = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        self._close_streams(proc)

    @staticmethod
    def _close_streams(proc):
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def record_path(self, store=None):
        store = self.store if store is None else store
        day = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')
        return os.path.join(store, day + '.jsonl')

    def wait_records(self, store=None, timeout=10.0):
        path = self.record_path(store)
        deadline = time.monotonic() + timeout
        while True:
            lines = []
            if os.path.exists(path):
                with open(path, 'rb') as fh:
                    lines = [ln for ln in fh.read().split(b'\n') if ln.strip()]
            if lines:
                return [json.loads(ln.decode('utf-8')) for ln in lines]
            if time.monotonic() >= deadline:
                self.fail('no record written in %s within %s s' % (path, timeout))
            time.sleep(0.05)

    def test_a_json_post_passthrough_and_record(self):
        port, _ = self.start_proxy()
        self.assertIsNotNone(port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        body = json.dumps({'hello': 'world'}).encode('utf-8')
        conn.request('POST', '/echo?x=1&y=two', body=body,
                     headers={'Content-Type': 'application/json', 'X-Custom': 'abc'})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 201)
        self.assertEqual(resp.getheader('X-Test'), 'upstream-42')
        self.assertEqual(data, b'{"ok": true}')
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertIsNotNone(last)
        self.assertEqual(last['method'], 'POST')
        self.assertEqual(last['path'], '/echo?x=1&y=two')
        self.assertEqual(last['body'], body)
        self.assertEqual(last['headers'].get('x-custom'), 'abc')
        recs = self.wait_records()
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec['v'], 1)
        self.assertEqual(rec['method'], 'POST')
        self.assertEqual(rec['path'], '/echo?x=1&y=two')
        self.assertEqual(rec['req_body'], '{"hello": "world"}')
        self.assertFalse(rec['req_body_b64'])
        self.assertEqual(rec['status'], 201)
        self.assertEqual(''.join(c[1] for c in rec['chunks']), '{"ok": true}')
        self.assertEqual(len(rec['chunks']), 2)
        times = [c[0] for c in rec['chunks']]
        self.assertEqual(times, sorted(times))
        self.assertIsInstance(rec['end_ms'], float)
        self.assertIsNone(rec['error'])

    def test_b_sse_unbuffered(self):
        port, _ = self.start_proxy()
        self.assertIsNotNone(port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
        conn.request('GET', '/events')
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader('Content-Type'), 'text/event-stream')
        buf = b''
        deadline = time.monotonic() + 10
        try:
            while b'data: one' not in buf and time.monotonic() < deadline:
                piece = resp.read1(4096)
                if not piece:
                    break
                buf += piece
        except (OSError, http.client.HTTPException):
            pass
        self.assertIn(b'data: one', buf, 'event 1 did not arrive through the proxy in time')
        self.upstream.gate.set()
        rest = resp.read()
        conn.close()
        self.assertFalse(self.upstream.gate_timed_out, 'upstream gate timed out')
        full = buf + rest
        self.assertIn(b'data: two', full)
        self.assertIn(b'data: three', full)
        recs = self.wait_records()
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec['status'], 200)
        self.assertIsNone(rec['error'])
        times = [c[0] for c in rec['chunks']]
        self.assertEqual(times, sorted(times))
        text = ''.join(c[1] for c in rec['chunks'])
        for marker in ('event: 1', 'event: 2', 'event: 3'):
            self.assertIn(marker, text)


    def test_c_auth_headers_reach_upstream_and_are_redacted(self):
        port, _ = self.start_proxy()
        self.assertIsNotNone(port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('POST', '/echo', body=b'{"k": 1}',
                     headers={'Authorization': 'Bearer SECRET-A', 'x-api-key': 'SECRET-B'})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 201)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertEqual(last['headers'].get('authorization'), 'Bearer SECRET-A')
        self.assertEqual(last['headers'].get('x-api-key'), 'SECRET-B')
        rec = self.wait_records()[0]
        with open(self.record_path(), 'rb') as fh:
            raw = fh.read()
        self.assertNotIn(b'SECRET-A', raw)
        self.assertNotIn(b'SECRET-B', raw)
        hdrs = {name.lower(): value for name, value in rec['req_headers']}
        self.assertEqual(hdrs.get('authorization'), '<redacted>')
        self.assertEqual(hdrs.get('x-api-key'), '<redacted>')

    def _git_init(self, path):
        subprocess.run(['git', 'init', '-q', path], capture_output=True, check=True, timeout=30)

    def test_d_store_inside_git_repo_refused(self):
        repo = tempfile.mkdtemp()
        self._git_init(repo)
        for store in (repo, os.path.join(repo, 'store')):
            with self.subTest(store=store):
                port, proc = self.start_proxy(store=store)
                self.assertIsNone(port)
                assert proc.stderr is not None
                err = proc.stderr.read()
                code = proc.wait(timeout=10)
                self._close_streams(proc)
                self.assertEqual(code, 2)
                self.assertIn('git', err.lower())

    def run_expire(self, store, extra_args=()):
        cmd = [sys.executable, RECORDER, 'expire', '--store', store] + list(extra_args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

    def test_e_expire_deletes_only_old_jsonl(self):
        os.makedirs(self.store, exist_ok=True)
        today = datetime.datetime.now(datetime.timezone.utc).date()
        names = {}
        for label, day in (('today', today),
                           ('old', today - datetime.timedelta(days=15)),
                           ('near', today - datetime.timedelta(days=13))):
            name = day.strftime('%Y-%m-%d') + '.jsonl'
            names[label] = name
            with open(os.path.join(self.store, name), 'w', encoding='utf-8') as fh:
                fh.write('{"v": 1}\n')
        with open(os.path.join(self.store, 'notes.txt'), 'w', encoding='utf-8') as fh:
            fh.write('keep me\n')
        result = self.run_expire(self.store, ['--retain-days', '14'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(names['old'], result.stdout)
        self.assertTrue(os.path.exists(os.path.join(self.store, names['today'])))
        self.assertTrue(os.path.exists(os.path.join(self.store, names['near'])))
        self.assertTrue(os.path.exists(os.path.join(self.store, 'notes.txt')))
        self.assertFalse(os.path.exists(os.path.join(self.store, names['old'])))

    def test_f_expire_max_bytes(self):
        today = datetime.datetime.now(datetime.timezone.utc).date()
        names = [(today - datetime.timedelta(days=days)).strftime('%Y-%m-%d') + '.jsonl'
                 for days in (2, 1, 0)]
        store = os.path.join(self.tmp, 'store-f')
        os.makedirs(store)
        for name in names:
            with open(os.path.join(store, name), 'w', encoding='utf-8') as fh:
                fh.write('x' * 100)
        result = self.run_expire(store, ['--retain-days', '14', '--max-bytes', '250'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(os.path.exists(os.path.join(store, names[0])))
        self.assertTrue(os.path.exists(os.path.join(store, names[1])))
        self.assertTrue(os.path.exists(os.path.join(store, names[2])))
        store2 = os.path.join(self.tmp, 'store-f2')
        os.makedirs(store2)
        with open(os.path.join(store2, names[2]), 'w', encoding='utf-8') as fh:
            fh.write('x' * 100)
        result = self.run_expire(store2, ['--retain-days', '14', '--max-bytes', '50'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.path.exists(os.path.join(store2, names[2])))


    def test_g_store_and_record_file_modes(self):
        existing = os.path.join(self.tmp, 'store-pre')
        os.makedirs(existing)
        os.chmod(existing, 0o755)
        port, _ = self.start_proxy(store=existing)
        self.assertIsNotNone(port, 'proxy failed to start')
        self.assertEqual(os.stat(existing).st_mode & 0o777, 0o700)
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('GET', '/plain')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.wait_records(store=existing)
        self.assertEqual(os.stat(self.record_path(store=existing)).st_mode & 0o777, 0o600)
        self.stop_proxy()
        fresh = os.path.join(self.tmp, 'store-fresh')
        port, _ = self.start_proxy(store=fresh)
        self.assertIsNotNone(port, 'proxy failed to start')
        self.assertEqual(os.stat(fresh).st_mode & 0o777, 0o700)

    def test_h_upstream_down_gives_502(self):
        probe = socket.socket()
        probe.bind(('127.0.0.1', 0))
        dead_port = probe.getsockname()[1]
        probe.close()
        port, _ = self.start_proxy(upstream='http://127.0.0.1:%d' % dead_port)
        self.assertIsNotNone(port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('GET', '/anything')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 502)
        body = json.loads(data)
        self.assertTrue(body['error'].startswith('upstream:'))
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 502)
        self.assertIsNotNone(rec['error'])

    def test_i_chunked_request_body_forwarded(self):
        port, _ = self.start_proxy()
        self.assertIsNotNone(port, 'proxy failed to start')
        body = b'zero one two three four five'
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.putrequest('POST', '/chunked-in')
        conn.putheader('Transfer-Encoding', 'chunked')
        conn.putheader('Content-Type', 'application/octet-stream')
        conn.endheaders()
        for part in (body[:10], body[10:]):
            conn.send(b'%x\r\n' % len(part) + part + b'\r\n')
        conn.send(b'0\r\n\r\n')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 201)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertEqual(last['body'], body)
        self.assertEqual(last['headers'].get('content-length'), str(len(body)))

    def test_j_non_utf8_body_recorded_base64(self):
        port, _ = self.start_proxy()
        self.assertIsNotNone(port, 'proxy failed to start')
        body = b'\xff\xfe'
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request('POST', '/bin', body=body)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 201)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertEqual(last['body'], body)
        rec = self.wait_records()[0]
        self.assertTrue(rec['req_body_b64'])
        self.assertEqual(rec['req_body'], base64.b64encode(body).decode('ascii'))


    def start_raw_upstream(self, on_conn):
        server = RawUpstreamServer(('127.0.0.1', 0), RawUpstreamHandler)
        server.on_conn = on_conn
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def cleanup():
            server.shutdown()
            server.server_close()

        self.addCleanup(cleanup)
        return server.server_address[1]

    def test_upstream_closes_without_answer_gets_502(self):
        def close_only(conn):
            conn.close()

        port = self.start_raw_upstream(close_only)
        proxy_port, _ = self.start_proxy(upstream='http://127.0.0.1:%d' % port)
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/x')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 502)
        self.assertIn(b'upstream:', data)
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 502)
        self.assertTrue(rec['error'].startswith('upstream:'))

    def test_upstream_closes_during_large_body_gets_502(self):
        def close_only(conn):
            conn.close()

        port = self.start_raw_upstream(close_only)
        proxy_port, _ = self.start_proxy(upstream='http://127.0.0.1:%d' % port)
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=30)
        conn.request('POST', '/big', body=b'x' * (2 * 1024 * 1024))
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 502)
        self.assertIn(b'upstream:', data)
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 502)
        self.assertTrue(rec['error'].startswith('upstream:'))

    def test_client_disconnect_midstream_recorded(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=30)
        conn.request('GET', '/events')
        resp = conn.getresponse()
        buf = b''
        deadline = time.monotonic() + 10
        try:
            while b'data: one' not in buf and time.monotonic() < deadline:
                piece = resp.read1(4096)
                if not piece:
                    break
                buf += piece
        except (OSError, http.client.HTTPException):
            pass
        self.assertIn(b'data: one', buf, 'event 1 did not arrive through the proxy')
        conn.close()
        self.upstream.gate.set()
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 200)
        self.assertEqual(rec['error'], 'client disconnected')


    @staticmethod
    def _drain_request(conn):
        data = b''
        while b'\r\n\r\n' not in data:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk

    def test_upstream_short_body_recorded(self):
        def send_short(conn):
            self._drain_request(conn)
            conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n0123456789')
            conn.close()

        port = self.start_raw_upstream(send_short)
        proxy_port, _ = self.start_proxy(upstream='http://127.0.0.1:%d' % port)
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=5)
        conn.request('GET', '/x')
        resp = conn.getresponse()
        partial = None
        try:
            partial = resp.read()
        except http.client.IncompleteRead as exc:
            partial = exc.partial
        except OSError:
            partial = b''
        conn.close()
        self.assertEqual(partial, b'0123456789')
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 200)
        self.assertEqual(rec['error'], 'upstream: short body')

    def test_bad_chunk_size_gets_400(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.putrequest('POST', '/bad-chunks')
        conn.putheader('Transfer-Encoding', 'chunked')
        conn.endheaders()
        conn.send(b'zz\r\n')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 400)
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 400)
        self.assertIsNotNone(rec['error'])


    def test_chunked_with_content_length_uses_decoded_length(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        body = b'0123456789a'
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.putrequest('POST', '/both')
        conn.putheader('Transfer-Encoding', 'chunked')
        conn.putheader('Content-Length', '5')
        conn.endheaders()
        conn.send(b'%x\r\n' % len(body) + body + b'\r\n')
        conn.send(b'0\r\n\r\n')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 201)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertEqual(last['body'], body)
        self.assertEqual(last['headers'].get('content-length'), str(len(body)))
        self.assertEqual(last['cl_count'], 1)


    def test_upstream_timeout_is_504(self):
        def never_answer(conn):
            time.sleep(30)

        port = self.start_raw_upstream(never_answer)
        proxy_port, _ = self.start_proxy(
            upstream='http://127.0.0.1:%d' % port,
            extra_args=['--upstream-timeout', '1'])
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        t0 = time.monotonic()
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/x')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 5)
        self.assertEqual(resp.status, 504)
        body = json.loads(data)
        self.assertEqual(body['error'], 'upstream: timeout')
        rec = self.wait_records()[0]
        self.assertEqual(rec['status'], 504)
        self.assertEqual(rec['error'], 'upstream: timeout')


    def test_record_cap_truncates_record_not_forwarding(self):
        body = b'y' * 5000

        def send_big(conn):
            self._drain_request(conn)
            conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n' % len(body)
                         + body)
            conn.close()

        port = self.start_raw_upstream(send_big)
        proxy_port, _ = self.start_proxy(
            upstream='http://127.0.0.1:%d' % port,
            extra_args=['--record-cap', '1000'])
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/big')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(data, body)
        rec = self.wait_records()[0]
        self.assertTrue(rec['truncated'])
        self.assertEqual(sum(len(c[1]) for c in rec['chunks']), 1000)


    def test_split_utf8_piece_encodes_all_chunks_base64(self):
        def send_split(conn):
            self._drain_request(conn)
            conn.sendall(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
            conn.sendall(b'1\r\n\xc3\r\n')
            time.sleep(0.2)
            conn.sendall(b'1\r\n\xa9\r\n')
            time.sleep(0.2)
            conn.sendall(b'2\r\nok\r\n')
            time.sleep(0.2)
            conn.sendall(b'0\r\n\r\n')
            conn.close()

        port = self.start_raw_upstream(send_split)
        proxy_port, _ = self.start_proxy(upstream='http://127.0.0.1:%d' % port)
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/split')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(data, b'\xc3\xa9ok')
        rec = self.wait_records()[0]
        self.assertTrue(rec['chunks_b64'])
        joined = b''.join(base64.b64decode(c[1]) for c in rec['chunks'])
        self.assertEqual(joined, b'\xc3\xa9ok')

    def test_no_body_no_te_for_head_and_204(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('HEAD', '/head-only')
        resp = conn.getresponse()
        resp.read()
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.getheader('Transfer-Encoding'))
        conn.request('GET', '/204')
        resp = conn.getresponse()
        data = resp.read()
        self.assertEqual(resp.status, 204)
        self.assertEqual(data, b'')
        self.assertIsNone(resp.getheader('Transfer-Encoding'))
        conn.request('GET', '/plain-after')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(data, b'{"ok": true}')

    def test_record_stop_state_resets_on_new_date(self):
        store = os.path.join(self.tmp, 'store-cap-unit')
        os.makedirs(store)
        recorder_mod = load_recorder_module()
        rec = recorder_mod.Recorder(store, 10)
        today = datetime.datetime.now(datetime.timezone.utc)
        tomorrow = today + datetime.timedelta(days=1)
        big = os.path.join(store, today.strftime('%Y-%m-%d') + '.jsonl')
        with open(big, 'wb') as fh:
            fh.write(b'x' * 100)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rec.write({'v': 1}, start_dt=today)
        with open(big, 'rb') as fh:
            self.assertEqual(fh.read(), b'x' * 100)
        self.assertIn('max-bytes', err.getvalue())
        rec.write({'v': 1}, start_dt=tomorrow)
        nxt = os.path.join(store, tomorrow.strftime('%Y-%m-%d') + '.jsonl')
        self.assertTrue(os.path.exists(nxt))

    def test_over_cap_store_forwards_without_recording(self):
        store = os.path.join(self.tmp, 'store-overcap')
        os.makedirs(store)
        path = self.record_path(store)
        with open(path, 'wb') as fh:
            fh.write(b'x' * 100)
        proxy_port, proc = self.start_proxy(store=store,
                                            extra_args=['--max-bytes', '10'])
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/plain')
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(data, b'{"ok": true}')
        with open(path, 'rb') as fh:
            self.assertEqual(fh.read(), b'x' * 100)
        collected = []

        def read_one_line():
            assert proc.stderr is not None
            collected.append(proc.stderr.readline())

        reader = threading.Thread(target=read_one_line, daemon=True)
        reader.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not collected:
            time.sleep(0.05)
        proc.terminate()
        proc.wait(timeout=10)
        reader.join(timeout=5)
        err = collected[0] if collected else ''
        self.assertIn('max-bytes', err)
        self.proxy = None


    def test_cli_rejects_bad_retention_args(self):
        result = self.run_expire(self.store, ['--retain-days', '0'])
        self.assertEqual(result.returncode, 2)
        result = self.run_expire(self.store, ['--max-bytes', '0'])
        self.assertEqual(result.returncode, 2)

    def test_existing_record_file_is_chmodded_600(self):
        os.makedirs(self.store)
        path = self.record_path()
        with open(path, 'wb') as fh:
            fh.write(b'{}\n')
        os.chmod(path, 0o644)
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/plain')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with open(path, 'rb') as fh:
                if fh.read().count(b'\n') >= 2:
                    break
            time.sleep(0.05)
        with open(path, 'rb') as fh:
            self.assertGreaterEqual(fh.read().count(b'\n'), 2)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)


    def test_cookie_and_set_cookie_redacted_and_forwarded(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/cookies', headers={'Cookie': 'secret=SECRET-D'})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        self.assertEqual(last['headers'].get('cookie'), 'secret=SECRET-D')
        rec = self.wait_records()[0]
        with open(self.record_path(), 'rb') as fh:
            raw = fh.read()
        self.assertNotIn(b'SECRET-C', raw)
        self.assertNotIn(b'SECRET-D', raw)
        req_hdrs = {name.lower(): value for name, value in rec['req_headers']}
        self.assertEqual(req_hdrs.get('cookie'), '<redacted>')
        resp_hdrs = {name.lower(): value for name, value in rec['resp_headers']}
        self.assertEqual(resp_hdrs.get('set-cookie'), '<redacted>')


    def test_reason_phrase_reaches_client_unchanged(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/teapot')
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 418)
        self.assertEqual(resp.reason, "I'm A Teapot Custom")


    def test_forwarded_request_headers_keep_order(self):
        proxy_port, _ = self.start_proxy()
        self.assertIsNotNone(proxy_port, 'proxy failed to start')
        conn = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=10)
        conn.request('GET', '/order',
                     headers={'X-A': '1', 'X-B': '2', 'X-C': '3'})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        last = typing.cast(typing.Dict, self.upstream.last_request)
        order = typing.cast(typing.List, last['header_order'])
        ia = order.index('x-a')
        ib = order.index('x-b')
        ic = order.index('x-c')
        self.assertLess(ia, ib)
        self.assertLess(ib, ic)


    def test_expire_boundary_retain_days(self):
        os.makedirs(self.store, exist_ok=True)
        today = datetime.datetime.now(datetime.timezone.utc).date()
        boundary = (today - datetime.timedelta(days=14)).strftime('%Y-%m-%d') + '.jsonl'
        older = (today - datetime.timedelta(days=15)).strftime('%Y-%m-%d') + '.jsonl'
        for name in (boundary, older):
            with open(os.path.join(self.store, name), 'w', encoding='utf-8') as fh:
                fh.write('{"v": 1}\n')
        result = self.run_expire(self.store, ['--retain-days', '14'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.store, boundary)))
        self.assertFalse(os.path.exists(os.path.join(self.store, older)))


    def test_symlinked_store_in_git_repo_refused(self):
        repo = tempfile.mkdtemp()
        self._git_init(repo)
        link = os.path.join(self.tmp, 'store-link')
        os.symlink(os.path.join(repo, 'inner'), link)
        port, proc = self.start_proxy(store=link)
        self.assertIsNone(port)
        assert proc.stderr is not None
        err = proc.stderr.read()
        code = proc.wait(timeout=10)
        self._close_streams(proc)
        self.assertEqual(code, 2)
        self.assertIn('git', err.lower())


if __name__ == '__main__':
    unittest.main()