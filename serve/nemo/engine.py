"""One persistent, serialized ASCII protocol connection."""

import os
import select
import subprocess
import threading
import time
from contextlib import contextmanager

from .chat import EngineError


STARTUP_TIMEOUT_S = 600
COMMAND_TIMEOUT_S = 300


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, binary, model, ctx):
        self.ctx = ctx
        self.ram_enabled = int(os.getenv('NEMO_RAM_MIB', '0')) > 0
        self.ram_stats = None
        self.position = 0
        self.drafts_offered = self.drafts_accepted = 0
        self._stats_reply = None
        self.lock = threading.Lock()
        env = os.environ.copy()
        env.pop('STRATA_API_KEY', None)
        env['NEMO_DRAFT_STATS'] = '1'
        self.proc = subprocess.Popen([binary, model, str(ctx)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0, env=env)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            if self._round_trip(b'', STARTUP_TIMEOUT_S) != 'READY\n':
                raise EngineError()
        except BaseException:
            self.proc.kill()
            self.close()
            raise

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.communicate(b'Q\n', timeout=5)
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            self.proc.kill()
        finally:
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()

    def _round_trip(self, command, timeout):
        # One deadline includes pipe backpressure and partial replies. No timer
        # thread per sampled token, and no late timeout can hit a later request.
        deadline = time.monotonic() + timeout
        poller = select.poll()

        def wait():
            left = deadline - time.monotonic()
            if left <= 0 or not poller.poll(left * 1000):
                raise TimeoutError()

        try:
            if command:
                fd = self.proc.stdin.fileno()
                poller.register(fd, select.POLLOUT)
                pending = memoryview(command)
                while pending:
                    wait()
                    pending = pending[os.write(fd, pending):]
                poller.unregister(fd)
            fd = self.proc.stdout.fileno()
            poller.register(fd, select.POLLIN)
            reply = bytearray()
            while True:
                wait()
                chunk = os.read(fd, 128 - len(reply))
                if not chunk:
                    raise EOFError()
                reply.extend(chunk)
                if b'\n' in chunk:
                    if reply.index(b'\n') != len(reply) - 1:
                        raise EngineError()
                    return reply.decode('ascii')
                if len(reply) == 128:
                    raise EngineError()
        except (OSError, EOFError, UnicodeError, EngineError) as exc:
            # Never reuse a possibly desynchronized pipe. Standalone service_actions
            # observes the exit and returns failure to the external supervisor.
            self.proc.kill()
            raise EngineError() from exc

    def _exchange(self, line):
        # Native counters are relative to P, including manually stepped P/C/X.
        if line.startswith('P '):
            self.drafts_offered = self.drafts_accepted = 0
            self._stats_reply = None
        answer = self._round_trip((line + '\n').encode('ascii'), COMMAND_TIMEOUT_S)
        fields = answer.split()
        # Legacy engines and non-MTP sessions reply with just T <token>.
        extended = len(fields) == 4 and fields[0] == 'T' and line.startswith('S ')
        if (len(fields) != 2 and not extended) or any(not f.isdigit() or len(f) > 10 for f in fields[1:]):
            raise EngineError()
        if fields[0] == 'T':
            # None = first sample, False = legacy, True = stats (even 0 0).
            # P discards any proposal, so only later samples can verify one.
            first = self._stats_reply is None
            if not line.startswith('S ') or (not first and extended != self._stats_reply):
                raise EngineError()
            if extended:
                offered, accepted = map(int, fields[2:])
                if not 0 <= accepted - self.drafts_accepted <= offered - self.drafts_offered <= (0 if first else 1):
                    raise EngineError()
                self.drafts_offered, self.drafts_accepted = offered, accepted
            self._stats_reply = extended
        return fields[0], int(fields[1])

    def running(self):
        return int(self.lock.locked())

    def drain(self, timeout):
        if not self.lock.acquire(timeout=timeout):
            return False
        self.lock.release()
        return True

    def stream(self, temperature, top_p, top_k, min_p, rng, check):
        while True:
            yield self.sample(temperature, top_p, top_k, rng.getrandbits(63), min_p)

    @contextmanager
    def session(self, check, ids=(), limit=1):
        while not self.lock.acquire(timeout=0.1):
            check()
        try:
            check()
            yield self
        finally:
            # Always consume a command's response before checking cancellation.
            # The next P supplies a full prompt, allowing safe native prefix reuse.
            self.lock.release()

    def prefill(self, ids, check, progress=None):
        kind, value = self._exchange('P ' + ' '.join(map(str, ids)))
        while kind == 'MORE':
            # Native is parked waiting for C or X. Drain the reset reply before
            # releasing the session, including on disconnect or shutdown.
            try:
                self.position = value
                if progress is not None:
                    progress(value)
                check()
            except BaseException:
                if self._exchange('X') != ('OK', 0):
                    raise EngineError()
                raise
            kind, value = self._exchange('C')
        if kind != 'OK' or value > len(ids):
            raise EngineError()
        if self.ram_enabled:
            # Read M inside the same engine lock as P/C. No history or token IDs.
            fields = self._round_trip(b'M\n', COMMAND_TIMEOUT_S).split()
            if len(fields) != 12 or fields[0] != 'RAM' or not all(v.isdecimal() for v in fields[1:]):
                raise EngineError()
            source, _, cached, fresh, save, restore, used, evict, expired, pressure, failures = map(int, fields[1:])
            if source > 2 or cached != value or fresh + cached != len(ids):
                raise EngineError()
            self.ram_stats = dict(mode=('cold', 'active', 'ram')[source], used_bytes=used,
                                  save_us=save, restore_us=restore, evicted=evict,
                                  expired=expired, pressure=pressure, alloc_failures=failures)
        self.position = len(ids)
        return value

    def sample(self, temperature, top_p, top_k, seed, min_p=0.0):
        command = f'S {temperature} {top_p} {top_k} {seed}'
        if min_p:
            command += f' {min_p}'
        kind, token = self._exchange(command)
        if kind != 'T':
            raise EngineError()
        self.position += 1
        return token
