"""Per-request operator telemetry. Never accept messages, headers or diagnostics."""

import os
import queue
import threading
import time
from contextlib import suppress


class ProgressLog:
    """One bounded writer per service. A blocked Docker pipe must not stall C/X."""

    def __init__(self, write=os.write):
        self.lines = queue.Queue(maxsize=256)
        self.worker = threading.Thread(target=self._drain, args=(write,), daemon=True)
        self.worker.start()

    def __call__(self, line):
        with suppress(queue.Full):
            self.lines.put_nowait(line)

    def _drain(self, write):
        while (line := self.lines.get()) is not None:
            # Short ASCII lines fit PIPE_BUF. Avoid buffered Python I/O in a
            # daemon thread that may still be blocked at interpreter shutdown.
            with suppress(OSError):
                write(2, line.encode('ascii'))

    def close(self):
        # Called after joining handlers. Even shutdown is bounded on a full pipe.
        try:
            self.lines.put(None, timeout=0.1)
        except queue.Full:
            with suppress(queue.Empty):
                self.lines.get_nowait()
            self.lines.put_nowait(None)
        self.worker.join(timeout=0.5)


def rate(tokens, seconds):
    return round(tokens / seconds, 1) if seconds else 0.0


class Progress:
    def __init__(self, number, started, prompt, sink):
        self.number = number
        self.started = started
        self.prompt = prompt
        self.sink = sink
        self.stage = 'queue'
        self.live = {'phase': 'queue', 'prompt': prompt}
        self.generated = self.reasoning = self.accepted = self.offered = 0
        self.pp_rate = self.tg_rate = self.ttft = 0.0
        self.first_delta = None
        self.last_phase = None
        self.last_count = 0
        self.last_log = started
        self.seen = set()

    def log(self, tag, fields):
        if self.sink is not None:
            self.sink(f'[{tag}] #{self.number} {fields}\n')

    def start(self, queued_at):
        self.stage = 'prefill'
        self.pp_start = self.last_pp = time.monotonic()
        self.live = {'phase': 'prefill', 'prompt': self.prompt, 'position': 0}
        self.log('START', f'queue_s={self.pp_start - queued_at:.3f}')

    def more(self, position):
        # MORE gives an absolute cursor, not fresh token count. The first
        # interval includes an unknown amount of reuse until native OK arrives.
        now = time.monotonic()
        previous = self.live['position']
        speed = f' chunk_tps={rate(position - previous, now - self.last_pp)}' if previous else ''
        self.last_pp = now
        self.live = {'phase': 'prefill', 'prompt': self.prompt, 'position': position}
        self.log('PP', f'pos={position}/{self.prompt} elapsed_s={now - self.pp_start:.2f}{speed}')

    def prefilled(self, reused, previous, seconds, ram=None):
        fresh = self.prompt - reused
        # Native rewind can only reuse the full cursor or a saved ancestor.
        mode = 'cold' if not reused else 'restore' if reused < previous else 'continue'
        if ram:
            mode = ram['mode']
        self.log('CACHE', f'reused={reused} fresh={fresh} mode={mode}')
        self.pp_rate = rate(fresh, seconds)
        self.log('PP', f'pos={self.prompt}/{self.prompt} fresh={fresh} pp_tps={self.pp_rate} pp_s={seconds:.3f}')
        self.stage = 'decode'
        self.live = {'phase': 'decode', 'prompt': self.prompt, 'reused': reused, 'generated': 0}

    def sampled(self, count, seconds, now, engine):
        if count == 1:
            self.ttft = now - self.started
        self.generated = count
        self.accepted = engine.drafts_accepted
        self.offered = engine.drafts_offered
        self.tg_rate = rate(count, seconds)

    def decoded(self, thinking, reasoning, now):
        self.reasoning = reasoning
        phase = 'THINK' if thinking else 'DECODE'
        # Publish immutable snapshots for /metrics. Rate-limit log writes even
        # if a malformed completion alternates control markers every draw.
        if self.generated == 1 or self.generated % 16 == 0 or phase != self.last_phase:
            self.live = {**self.live, 'phase': phase.lower(), 'generated': self.generated,
                         'reasoning': reasoning, 'tg_tps': self.tg_rate,
                         'drafts_accepted': self.accepted, 'drafts_offered': self.offered}
        if phase not in self.seen or self.generated - self.last_count >= 128 or now - self.last_log >= 2:
            self.seen.add(phase)
            self.last_count, self.last_log = self.generated, now
            self.log(phase, self.summary())
        self.last_phase = phase

    def summary(self):
        mtp = f'{100 * self.accepted / self.offered:.1f}%' if self.offered else 'n/a'
        return (f'generated={self.generated} reasoning={self.reasoning} tg_tps={self.tg_rate} '
                f'mtp={self.accepted}/{self.offered} ({mtp})')

    def end(self, tag, detail):
        if self.first_delta is not None:
            detail += f' first_delta_s={self.first_delta:.3f}'
        self.log(tag, f'{detail} {self.summary()} pp_tps={self.pp_rate} '
                      f'ttft_s={self.ttft:.3f} total_s={time.monotonic() - self.started:.3f}')
