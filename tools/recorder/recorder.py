"""Opt-in HTTP recording proxy: forwards every request to an upstream and records it."""

import argparse
import base64
import datetime
import http.client
import http.server
import json
import os
import re
import sys
import threading
import time
import typing
import urllib.parse
import uuid

HOP_BY_HOP = frozenset(['connection', 'keep-alive', 'proxy-connection', 'te',
                        'trailer', 'transfer-encoding', 'upgrade'])
REDACTED_HEADERS = frozenset(['authorization', 'proxy-authorization', 'x-api-key',
                              'api-key', 'cookie', 'set-cookie'])
REDACTED = '<redacted>'
DATE_RE = re.compile(r'^(\d{4})-(\d{2})-(\d{2})\.jsonl$')


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso_ms(dt):
    return dt.strftime('%Y-%m-%dT%H:%M:%S') + '.%03dZ' % (dt.microsecond // 1000)


def text_or_b64(data):
    try:
        return data.decode('utf-8'), False
    except UnicodeDecodeError:
        return base64.b64encode(data).decode('ascii'), True


def redact_headers(pairs):
    out = []
    for name, value in pairs:
        if name.lower() in REDACTED_HEADERS:
            value = REDACTED
        out.append([name, value])
    return out


def check_store_dir(store):
    candidate = os.path.realpath(store)
    while True:
        if os.path.lexists(os.path.join(candidate, '.git')):
            sys.stderr.write(
                'recorder: refusing store %s: a .git entry exists at %s; '
                'recordings must stay outside git checkouts and worktrees\n'
                % (store, candidate))
            raise SystemExit(2)
        parent = os.path.dirname(candidate)
        if parent == candidate:
            return
        candidate = parent


def prepare_store(store):
    check_store_dir(store)
    if not os.path.isdir(store):
        os.makedirs(store, mode=0o700, exist_ok=True)
    if os.stat(store).st_mode & 0o077:
        os.chmod(store, 0o700)


def list_record_files(store):
    entries = []
    try:
        names = os.listdir(store)
    except OSError:
        return entries
    for name in sorted(names):
        match = DATE_RE.match(name)
        if not match:
            continue
        try:
            day = datetime.date(int(match.group(1)), int(match.group(2)),
                                int(match.group(3)))
        except ValueError:
            continue
        full = os.path.join(store, name)
        if os.path.isfile(full):
            entries.append((day, name, full))
    return entries


def _remove(full, deleted):
    try:
        os.remove(full)
    except OSError as exc:
        sys.stderr.write('recorder: could not delete %s: %s\n' % (full, exc))
        return False
    deleted.append(os.path.basename(full))
    return True


def expire(store, retain_days, max_bytes):
    today = utc_now().date()
    deleted = []
    cutoff = today - datetime.timedelta(days=retain_days)
    for day, _name, full in list_record_files(store):
        if day < cutoff:
            _remove(full, deleted)
    total = 0
    for _d, _n, full in list_record_files(store):
        try:
            total += os.path.getsize(full)
        except OSError:
            pass
    while total > max_bytes:
        victims = sorted(entry for entry in list_record_files(store)
                         if entry[0] != today)
        if not victims:
            break
        _day, _name, full = victims[0]
        try:
            size = os.path.getsize(full)
        except OSError:
            continue
        if not _remove(full, deleted):
            break
        total -= size
    return deleted


class Recorder:

    def __init__(self, store, max_bytes):
        self.store = store
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.stopped_dates = set()

    def write(self, record, start_dt):
        day = start_dt.strftime('%Y-%m-%d')
        path = os.path.join(self.store, day + '.jsonl')
        line = (json.dumps(record) + '\n').encode('utf-8')
        with self.lock:
            if day in self.stopped_dates:
                return
            try:
                if os.path.exists(path) and os.path.getsize(path) > self.max_bytes:
                    self.stopped_dates.add(day)
                    sys.stderr.write('recorder: %s is over --max-bytes; '
                                     'stopping records, still forwarding\n' % path)
                    return
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
                if hasattr(os, 'O_NOFOLLOW'):
                    flags |= os.O_NOFOLLOW
                fd = os.open(path, flags, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                    view = memoryview(line)
                    while view:
                        written = os.write(fd, view)
                        view = view[written:]
                finally:
                    os.close(fd)
            except OSError as exc:
                sys.stderr.write('recorder: could not write record: %s\n' % exc)


class ClientGone(Exception):
    pass


class BadRequestBody(Exception):
    pass


class ProxyHandler(http.server.BaseHTTPRequestHandler):

    protocol_version = 'HTTP/1.1'
    timeout = 600.0

    def log_message(self, format, *args):
        pass

    def __getattr__(self, name):
        if name.startswith('do_'):
            return self.handle_any
        raise AttributeError(name)

    def handle_any(self):
        t0 = time.monotonic()
        start_dt = utc_now()
        server = typing.cast('ProxyServer', self.server)
        method = self.command
        path = self.path
        received = [(name, value) for name, value in self.headers.items()]
        was_chunked = 'chunked' in (self.headers.get('Transfer-Encoding') or '').lower()
        fwd = [(name, value) for name, value in received
               if name.lower() not in HOP_BY_HOP]
        if was_chunked:
            fwd = [(name, value) for name, value in fwd
                   if name.lower() != 'content-length']
        has_cl = any(name.lower() == 'content-length' for name, _ in fwd)
        req_body = b''
        conn = None
        status = None
        reason = None
        resp_pairs = []
        pieces = []
        error = None
        self._rec_resp = 0
        self._rec_done = False
        try:
            req_body = self._read_request_body()
            conn = self._upstream_connection(server.upstream,
                                             server.upstream_timeout)
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for name, value in fwd:
                conn.putheader(name, value)
            if not has_cl and (was_chunked or req_body):
                conn.putheader('Content-Length', str(len(req_body)))
            conn.endheaders()
            if req_body:
                conn.send(req_body)
            resp = conn.getresponse()
            status = resp.status
            reason = resp.reason
            resp_pairs = [(name, value) for name, value in resp.getheaders()
                          if name.lower() not in HOP_BY_HOP]
            self.send_response_only(status, reason)
            for name, value in resp_pairs:
                self.send_header(name, value)
            length = resp.length
            no_body = (method == 'HEAD' or status < 200 or status in (204, 304))
            http10 = self.request_version == 'HTTP/1.0'
            if length is None and not no_body and not http10:
                self.send_header('Transfer-Encoding', 'chunked')
            try:
                self.end_headers()
            except OSError:
                raise ClientGone()
            if not no_body:
                short = self._stream(resp, length, pieces, t0,
                                     chunked=length is None and not http10)
                if short is not None:
                    error = short
                    self.close_connection = True
                if length is None and http10:
                    self.close_connection = True
        except ClientGone:
            error = 'client disconnected'
            self.close_connection = True
        except BadRequestBody as exc:
            detail = 'bad request body: %s' % (exc or 'unreadable')
            status, reason, resp_pairs, pieces, error = \
                self._send_json_error(400, detail, t0)
        except (OSError, http.client.HTTPException) as exc:
            if status is None:
                if isinstance(exc, TimeoutError):
                    code, detail = 504, 'upstream: timeout'
                else:
                    code = 502
                    detail = 'upstream: %s' % (exc or type(exc).__name__)
                status, reason, resp_pairs, pieces, error = \
                    self._send_json_error(code, detail, t0)
            else:
                error = 'upstream: %s' % (exc or type(exc).__name__)
                self.close_connection = True
        except Exception as exc:
            detail = '%s: %s' % (type(exc).__name__, exc or '')
            if status is None:
                status, reason, resp_pairs, pieces, error = \
                    self._send_json_error(500, detail, t0)
            else:
                error = detail
            self.close_connection = True
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
        end_ms = (time.monotonic() - t0) * 1000.0
        self._record(server, start_dt, method, path, received, req_body,
                     status, resp_pairs, pieces, end_ms, error)

    @staticmethod
    def _upstream_connection(upstream, timeout):
        parts = urllib.parse.urlsplit(upstream)
        if parts.scheme == 'https':
            return http.client.HTTPSConnection(parts.hostname, parts.port,
                                               timeout=timeout)
        return http.client.HTTPConnection(parts.hostname, parts.port,
                                          timeout=timeout)

    def _read_request_body(self):
        if 'chunked' in (self.headers.get('Transfer-Encoding') or '').lower():
            return self._read_chunked_body()
        length = self.headers.get('Content-Length')
        if length:
            return self.rfile.read(int(length))
        return b''

    def _read_chunked_body(self):
        data = b''
        while True:
            line = self.rfile.readline().strip()
            if not line:
                break
            try:
                size = int(line.split(b';')[0], 16)
            except ValueError:
                raise BadRequestBody('bad chunk size %r' % line)
            if size == 0:
                while True:
                    trailer = self.rfile.readline()
                    if trailer in (b'\r\n', b'\n', b''):
                        break
                break
            data += self.rfile.read(size)
            self.rfile.readline()
        return data

    def _stream(self, resp, length, pieces, t0, chunked=True):
        if length is not None:
            remaining = length
            short = False
            try:
                while remaining > 0:
                    piece = resp.read1(min(65536, remaining))
                    if not piece:
                        break
                    remaining -= len(piece)
                    self._emit(piece, pieces, t0, False)
            except http.client.IncompleteRead as exc:
                short = True
                if exc.partial:
                    self._emit(exc.partial, pieces, t0, False)
            except (ConnectionResetError, BrokenPipeError):
                short = True
            if remaining > 0 or short:
                return 'upstream: short body'
        else:
            while True:
                piece = resp.read1(65536)
                if not piece:
                    break
                self._emit(piece, pieces, t0, chunked)
            if chunked:
                try:
                    self.wfile.write(b'0\r\n\r\n')
                    self.wfile.flush()
                except OSError:
                    raise ClientGone()

    def _emit(self, piece, pieces, t0, chunked):
        t_ms = (time.monotonic() - t0) * 1000.0
        try:
            if chunked:
                self.wfile.write(b'%x\r\n' % len(piece) + piece + b'\r\n')
            else:
                self.wfile.write(piece)
            self.wfile.flush()
        except OSError:
            raise ClientGone()
        if self._rec_done:
            return
        cap = typing.cast('ProxyServer', self.server).record_cap
        room = cap - self._rec_resp
        if len(piece) >= room:
            if room > 0:
                pieces.append((t_ms, piece[:room]))
                self._rec_resp += room
            self._rec_done = True
            return
        pieces.append((t_ms, piece))
        self._rec_resp += len(piece)

    def _send_json_error(self, status, detail, t0):
        body = json.dumps({'error': detail}).encode('utf-8')
        pairs = [('Content-Type', 'application/json'),
                 ('Content-Length', str(len(body)))]
        pieces = []
        try:
            self.send_response_only(status)
            for name, value in pairs:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            pieces.append(((time.monotonic() - t0) * 1000.0, body))
        except OSError:
            pieces = []
        self.close_connection = True
        return status, None, pairs, pieces, detail

    def _record(self, server, start_dt, method, path, received, req_body,
                status, resp_pairs, pieces, end_ms, error):
        try:
            record = {
                'v': 1,
                'id': uuid.uuid4().hex,
                'start': iso_ms(start_dt),
                'method': method,
                'path': path,
                'req_headers': redact_headers(received),
            }
            truncated = self._rec_done
            if len(req_body) > server.record_cap:
                req_body = req_body[:server.record_cap]
                truncated = True
            text, is_b64 = text_or_b64(req_body)
            record['req_body'] = text
            record['req_body_b64'] = is_b64
            record['status'] = status
            record['resp_headers'] = redact_headers(resp_pairs)
            any_b64 = False
            decoded = []
            for t_ms, piece in pieces:
                try:
                    decoded.append((t_ms, piece.decode('utf-8')))
                except UnicodeDecodeError:
                    any_b64 = True
                    break
            if any_b64:
                chunks = [[t_ms, base64.b64encode(piece).decode('ascii')]
                          for t_ms, piece in pieces]
            else:
                chunks = [[t_ms, text] for t_ms, text in decoded]
            record['chunks'] = chunks
            record['chunks_b64'] = any_b64
            record['end_ms'] = end_ms
            record['error'] = error
            record['truncated'] = truncated
            server.recorder.write(record, start_dt)
        except Exception as exc:
            sys.stderr.write('recorder: could not record request: %s\n' % exc)


class ProxyServer(http.server.ThreadingHTTPServer):
    recorder: Recorder
    upstream: str
    upstream_timeout: float
    record_cap: int


def parse_listen(value):
    host, sep, port_s = value.rpartition(':')
    if not sep:
        sys.stderr.write('recorder: --listen must be HOST:PORT, got %r\n' % value)
        raise SystemExit(2)
    try:
        port = int(port_s)
    except ValueError:
        sys.stderr.write('recorder: invalid port in --listen %r\n' % value)
        raise SystemExit(2)
    return host, port


def hourly_expire(args):
    while True:
        time.sleep(3600.0)
        try:
            expire(args.store, args.retain_days, args.max_bytes)
        except Exception as exc:
            sys.stderr.write('recorder: expiry failed: %s\n' % exc)


def run_proxy(args):
    prepare_store(args.store)
    store = os.path.realpath(args.store)
    expire(store, args.retain_days, args.max_bytes)
    host, port = parse_listen(args.listen)
    parts = urllib.parse.urlsplit(args.upstream)
    if not parts.hostname:
        sys.stderr.write('recorder: invalid --upstream %r\n' % args.upstream)
        return 2
    server = ProxyServer((host, port), ProxyHandler)
    server.daemon_threads = True
    server.recorder = Recorder(store, args.max_bytes)
    server.upstream = args.upstream
    server.upstream_timeout = args.upstream_timeout
    server.record_cap = args.record_cap
    threading.Thread(target=hourly_expire, args=(args,), daemon=True).start()
    bound_host, bound_port = server.server_address[0], server.server_address[1]
    sys.stdout.write('listening on %s:%d\n' % (bound_host, bound_port))
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def run_expire(args):
    prepare_store(args.store)
    store = os.path.realpath(args.store)
    for name in expire(store, args.retain_days, args.max_bytes):
        print(name)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='Opt-in HTTP recording proxy.')
    sub = parser.add_subparsers(dest='command', required=True)
    p_proxy = sub.add_parser('proxy', help='forward to an upstream and record')
    p_proxy.add_argument('--listen', required=True, metavar='HOST:PORT')
    p_proxy.add_argument('--upstream', required=True, metavar='URL')
    p_proxy.add_argument('--store', required=True, metavar='DIR')
    p_proxy.add_argument('--retain-days', type=int, default=14)
    p_proxy.add_argument('--max-bytes', type=int, default=10 * 1024 * 1024 * 1024)
    p_proxy.add_argument('--upstream-timeout', type=float, default=600.0,
                         metavar='SECONDS')
    p_proxy.add_argument('--record-cap', type=int, default=64 * 1024 * 1024,
                         metavar='BYTES')
    p_expire = sub.add_parser('expire', help='apply retention to a store and exit')
    p_expire.add_argument('--store', required=True, metavar='DIR')
    p_expire.add_argument('--retain-days', type=int, default=14)
    p_expire.add_argument('--max-bytes', type=int, default=10 * 1024 * 1024 * 1024)
    args = parser.parse_args(argv)
    if args.retain_days < 1 or args.max_bytes < 1:
        sys.stderr.write('recorder: --retain-days and --max-bytes must be >= 1\n')
        return 2
    if args.command == 'proxy':
        return run_proxy(args)
    return run_expire(args)


if __name__ == '__main__':
    sys.exit(main())