"""Bounded streaming OpenAI transport and native GCNStrata observations."""
import http.client
import math
import socket
import threading
import time
import urllib.parse

from common import digest, encoded, strict_json

INFO_FIELDS = ('context', 'kv', 'expert_slots', 'spec', 'mtp_max', 'prefill_cap',
               'prefill_stages', 'prefill_pipe', 'pipeline_windows')
HISTORY_FIELDS = ('prompt_total', 'prompt_read', 'reused', 'engine_generated', 'output_tokens',
                  'drafts_offered', 'drafts_accepted', 'reasoning_recoveries', 'ram_blobs', 'file_blobs')
ERROR_BODY_LIMIT = 8192


def http_error_detail(response, secret):
    """Retain only bounded JSON error fields; never headers, raw bodies or credentials."""
    raw = response.read(ERROR_BODY_LIMIT + 1)
    result = {'status': response.status, 'body_bytes_read': len(raw), 'body_truncated': len(raw) > ERROR_BODY_LIMIT}
    if result['body_truncated']:
        return result
    try:
        value = strict_json(raw)
    except (ValueError, UnicodeError):
        return result
    error = value.get('error') if isinstance(value, dict) else None
    if not isinstance(error, dict):
        return result
    for name, limit in (('type', 80), ('code', 80), ('message', 1200)):
        text = error.get(name)
        if isinstance(text, (str, int)) and not isinstance(text, bool):
            text = str(text)
            if secret:
                text = text.replace(secret, '[redacted]')
            result[name] = ''.join(c if c.isprintable() else ' ' for c in text)[:limit]
    return result


def canonical_message(message):
    result = {k: v for k, v in message.items() if k != 'tool_calls'}
    if message.get('tool_calls'):
        result['tool_calls'] = []
        for call in message['tool_calls']:
            function = dict(call['function'])
            try:
                function['arguments'] = strict_json(function['arguments'])
            except ValueError:
                pass
            result['tool_calls'].append({'type': call['type'], 'function': function})
    return result


def parse_sse(lines, clock, *, max_tokens=0):
    # Each token may carry its own JSON envelope. 32K streamed tool or
    # reasoning deltas can exceed 8 MiB even with a small decoded response.
    wire_limit = (16 if max_tokens > 8192 else 8) << 20
    pieces, content, reasoning, calls = [], [], [], {}
    usage = timings = finish = model = None
    first_event = first_output = first_content = first_tool = None
    done, size = False, 0
    for line in lines:
        size += len(line)
        if len(line) > (1 << 20) or size > wire_limit:
            raise ValueError('SSE size limit')
        if line not in (b'\n', b'\r\n'):
            if line.startswith(b'data:'):
                pieces.append(line[5:].lstrip().rstrip(b'\r\n').decode('utf-8'))
            continue
        if not pieces:
            continue
        event, pieces = '\n'.join(pieces), []
        if event == '[DONE]':
            done = True
            break
        data = strict_json(event)
        now = clock()
        if not isinstance(data, dict) or data.get('error'):
            raise ValueError('invalid/error SSE event')
        if first_event is None:
            first_event = now
        model = data.get('model') or model
        usage = data.get('usage') or usage
        timings = data.get('timings') or timings
        for choice in data.get('choices', []):
            if choice.get('index', 0) != 0:
                raise ValueError('only one completion is supported')
            delta = choice.get('delta') or {}
            text, thought = delta.get('content') or '', delta.get('reasoning_content') or ''
            if not isinstance(text, str) or not isinstance(thought, str):
                raise ValueError('non-text completion delta')
            content.append(text)
            reasoning.append(thought)
            parts = delta.get('tool_calls') or []
            meaningful_tool = any((p.get('function') or {}).get('name') or (p.get('function') or {}).get('arguments') for p in parts)
            if (text or thought or meaningful_tool) and first_output is None:
                first_output = now
            if text and first_content is None:
                first_content = now
            if meaningful_tool and first_tool is None:
                first_tool = now
            for part in parts:
                index = part.get('index')
                if type(index) is not int or not 0 <= index < 8 or part.get('type', 'function') != 'function':
                    raise ValueError('invalid tool index/type')
                call = calls.setdefault(index, {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if part.get('id'):
                    if call['id'] and call['id'] != part['id']:
                        raise ValueError('tool ID changed within a completion')
                    call['id'] = part['id']
                for key in ('name', 'arguments'):
                    value = (part.get('function') or {}).get(key) or ''
                    if not isinstance(value, str):
                        raise ValueError('non-string tool delta')
                    call['function'][key] += value
            finish = choice.get('finish_reason') or finish
    if not done or finish is None:
        raise ValueError('incomplete SSE completion')
    ordered = [calls[k] for k in sorted(calls)]
    ids = [x['id'] for x in ordered]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('missing/duplicate tool IDs')
    message = {'role': 'assistant', 'content': ''.join(content) or None}
    if any(reasoning):
        message['reasoning_content'] = ''.join(reasoning)
    if ordered:
        message['tool_calls'] = ordered
    return {'message': message, 'finish_reason': finish, 'usage': usage, 'timings': timings, 'model': model,
            'first_event_s': first_event, 'ttft_s': first_output, 'first_content_s': first_content, 'first_tool_s': first_tool}


class Client:
    def __init__(self, base_url, key):
        url = urllib.parse.urlsplit(base_url)
        if (url.scheme not in ('http', 'https') or url.hostname not in ('127.0.0.1', 'localhost', '::1') or
                url.username or url.password or url.query or url.fragment or url.path.rstrip('/') not in ('', '/v1')):
            raise ValueError('use an explicit loopback HTTP(S) /v1 endpoint, with no URL credentials')
        self.host, self.port, self.scheme = url.hostname, url.port, url.scheme
        self.path = url.path.rstrip('/') + '/chat/completions'
        self.headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
        if key:
            self.headers['Authorization'] = 'Bearer ' + key

    def connection(self, timeout):
        cls = http.client.HTTPSConnection if self.scheme == 'https' else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def get(self, path, timeout=10):
        connection = self.connection(timeout)
        try:
            connection.request('GET', path, headers=self.headers)
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError('metadata HTTP status ' + str(response.status))
            data = response.read((2 << 20) + 1)
            if len(data) > 2 << 20:
                raise ValueError('metadata response limit')
            return strict_json(data)
        finally:
            connection.close()

    def completion(self, body, timeout):
        payload = encoded(body)
        if len(payload) > 8 << 20:
            raise ValueError('request body limit')
        connection = self.connection(timeout)
        started = time.monotonic()
        expired, sockets = threading.Event(), []
        def expire():
            expired.set()
            active = connection.sock
            for stream in sockets + ([active] if active else []):
                try:
                    stream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            connection.close()
        timer = threading.Timer(timeout, expire)
        timer.daemon = True
        timer.start()
        try:
            connection.request('POST', self.path, body=payload, headers=self.headers)
            sock = connection.sock
            if sock:
                sockets.append(sock)
            if expired.is_set():
                raise TimeoutError('absolute request deadline')
            response = connection.getresponse()
            if response.status != 200 or 'text/event-stream' not in response.getheader('Content-Type', ''):
                secret = self.headers.get('Authorization', '').removeprefix('Bearer ')
                detail = http_error_detail(response, secret)
                error = RuntimeError('completion HTTP status/type mismatch: ' + str(response.status) +
                                     (': ' + detail['message'] if detail.get('message') else ''))
                error.http_error = detail
                raise error
            def lines():
                while True:
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError('absolute request deadline')
                    if sock is not None:
                        sock.settimeout(remaining)
                    line = response.readline((1 << 20) + 1)
                    if not line:
                        return
                    yield line
            result = parse_sse(lines(), lambda: time.monotonic() - started, max_tokens=body.get('max_tokens', 0))
            result['http_s'] = time.monotonic() - started
            result['request_sha256'] = digest(payload)
            if expired.is_set():
                raise TimeoutError('absolute request deadline')
            return result
        except Exception:
            if expired.is_set():
                raise TimeoutError('absolute request deadline') from None
            raise
        finally:
            timer.cancel()
            connection.close()


def idle_metrics(client):
    deadline = time.monotonic() + 3
    while True:
        metrics = client.get('/metrics')
        live = metrics['live']
        if (live['state'] == 'idle' and all(int(live.get(k, 0)) == 0
                for k in ('queued', 'running', 'waiting', 'admitting', 'outside_slots'))):
            return metrics
        if time.monotonic() >= deadline:
            raise RuntimeError('endpoint is busy; harness requires the caller\'s isolated request window')
        time.sleep(0.05)


def observe_turn(response, before, after):
    if after['totals']['requests'] != before['totals']['requests'] + 1:
        raise RuntimeError('concurrent/unaccounted inference request')
    if {k: before['engine'].get(k) for k in INFO_FIELDS} != {k: after['engine'].get(k) for k in INFO_FIELDS}:
        raise RuntimeError('runtime policy changed during a request')
    usage, timing, history = response['usage'], response['timings'], after['requests'][0]
    if not isinstance(usage, dict) or not isinstance(timing, dict):
        raise ValueError('native usage/timing evidence is required')
    for key in ('prompt_ms', 'predicted_ms'):
        if type(timing.get(key)) not in (int, float) or not math.isfinite(timing[key]) or timing[key] < 0:
            raise ValueError('invalid native duration')
    fresh, reused, generated = history['prompt_read'], history['reused'], history['engine_generated']
    if (any(type(x) is not int or x < 0 for x in (fresh, reused, generated)) or
            fresh + reused != usage['prompt_tokens'] or timing['prompt_n'] != fresh or timing['cache_n'] != reused or
            history['output_tokens'] != usage['completion_tokens']):
        raise ValueError('native/input/output accounting mismatch')
    offered, accepted = timing.get('draft_n', 0), timing.get('draft_n_accepted', 0)
    if (type(offered) is not int or type(accepted) is not int or not 0 <= accepted <= offered or
            history.get('drafts_offered', offered) != offered or history.get('drafts_accepted', accepted) != accepted):
        raise ValueError('draft accounting mismatch')
    return {'ttft_s': response['ttft_s'], 'http_s': response['http_s'], 'fresh_tokens': fresh, 'reused_tokens': reused,
            'output_tokens': usage['completion_tokens'], 'engine_generated': generated,
            'prefill_ms': timing['prompt_ms'], 'decode_ms': timing['predicted_ms'],
            'pp_tps': timing.get('prompt_per_second'), 'tg_tps': timing.get('predicted_per_second'),
            'draft_offered': offered, 'draft_accepted': accepted,
            'mtp_acceptance': accepted / offered if offered else None,
            'history': {k: history.get(k) for k in HISTORY_FIELDS}}
