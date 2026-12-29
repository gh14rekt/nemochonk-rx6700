"""Several conversations over one native engine built with NEMO_LANES.

One scheduler thread owns the pipe. A lone conversation uses the ordinary P/C/S
commands with speculation. As soon as two of them generate, all advance together
in joint windows, and prompts are read in short steps between the windows.
"""

import os
import select
import signal
import threading
import time
from collections import deque
from contextlib import contextmanager

from .chat import EngineError
from .engine import COMMAND_TIMEOUT_S, Engine

WINDOW = 16  # tokens per conversation between scheduling decisions
STEP_BUSY, STEP_SHARED, STEP_LONG, STEP_ALONE = 1024, 4096, 8192, 16384
ROOM = 8192  # rows reserved for an answer, extended while it grows
GRAIN = 128


def up(n):
    return (n + GRAIN - 1) // GRAIN * GRAIN


def shared(a, b):
    """Length of the common prefix, by bisection over list slices."""
    low, high = 0, min(len(a), len(b))
    while low < high:
        mid = (low + high + 1) // 2
        if a[low:mid] == b[low:mid]:
            low = mid
        else:
            high = mid - 1
    return low


class Slot:
    def __init__(self, index):
        self.index = index
        self.tokens = []
        self.base = self.cap = 0
        self.client = None
        self.used = 0.0


class Client:
    """What the HTTP handler sees: the same calls as on a single Engine."""

    def __init__(self, owner, ids, limit):
        self.owner = owner
        self.ids = list(ids)
        self.left = max(1, limit)
        self.phase = 'queued'  # prefill, active, closed
        self.slot = None
        self.deferred = False  # already considered by the admission loop
        self.asked = self.sent = False  # prompt requested, P sent
        self.resumed = False
        self.sampling = None
        self.rng = None
        self.seeds = deque()
        self.out = deque()
        self.waiting = False
        self.position = 0
        self.reused = 0
        self.ram_stats = None
        self.drafts_offered = self.drafts_accepted = 0

    def _wait(self, ready, check):
        while True:
            with self.owner.wake:
                if self.owner.failed:
                    raise EngineError()
                if ready():
                    return
                self.owner.poke(self)
                self.owner.wake.wait(0.1)
                if ready() and not self.owner.failed:
                    return
            check()

    def prefill(self, ids, check, progress=None):
        with self.owner.wake:
            self.asked = True
            self.owner.wake.notify_all()
        seen = self.position
        while self.phase != 'active':
            self._wait(lambda: self.phase == 'active' or self.position != seen, check)
            if self.phase != 'active' and self.position != seen:
                seen = self.position
                if progress is not None:
                    progress(seen)
        return self.reused

    def stream(self, temperature, top_p, top_k, min_p, rng, check):
        with self.owner.wake:
            self.rng = rng
            self.sampling = temperature, top_p, top_k, min_p
        while True:
            with self.owner.wake:
                if not self.out:
                    self.waiting = True
                    self.owner.wake.notify_all()
            self._wait(lambda: self.out, check)
            with self.owner.wake:
                self.waiting = False
                token, self.drafts_offered, self.drafts_accepted = self.out.popleft()
            yield token


class LaneEngine(Engine):
    def __init__(self, binary, model, ctx, lanes, stops):
        super().__init__(binary, model, ctx)
        self.stops = frozenset(stops)
        self.rows = ctx  # align starts, keep the final partial grain usable
        self.slots = [Slot(i) for i in range(lanes)]
        self.queue = deque()
        self.clients = []
        self.wake = threading.Condition()
        self.failed = self.closing = False
        self.turn = 0
        self.step = self.bound = self.reading = None
        self.thread = threading.Thread(target=self._loop, name='nemo-lanes')
        self.thread.start()

    # Called by the server.

    def running(self):
        with self.wake:
            return sum(c.phase in ('prefill', 'active') for c in self.clients)

    def poke(self, client):
        """Cut a long prefill step short: someone else is waiting for the cards."""
        if self.reading in (None, client):
            return
        if client.phase == 'queued':
            # Only a new head of the queue can interrupt. A free lane
            # alone says nothing about space in the KV pool. Once _admit
            # has tried it, normal scheduling will retry it after each step.
            if (client.deferred or not self.queue or self.queue[0] is not client
                    or len(self.clients) >= len(self.slots)):
                return
        elif self.step != STEP_ALONE:
            return  # existing readers must not interrupt one another
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGUSR1)

    def drain(self, timeout):
        deadline = time.monotonic() + timeout
        with self.wake:
            while (self.queue or self.clients) and time.monotonic() < deadline and not self.failed:
                self.wake.wait(0.05)
            return not (self.queue or self.clients)

    def close(self):
        if hasattr(self, 'thread'):
            with self.wake:
                self.closing = True
                self.wake.notify_all()
            self.thread.join(timeout=10)
        super().close()

    @contextmanager
    def session(self, check, ids=(), limit=1):
        client = Client(self, ids, limit)
        with self.wake:
            self.queue.append(client)
            self.wake.notify_all()
        try:
            client._wait(lambda: client.phase != 'queued', check)
            yield client
        finally:
            with self.wake:
                client.phase = 'closed'
                if client in self.queue:
                    self.queue.remove(client)
                self.wake.notify_all()

    # Everything below runs on the scheduler thread.

    def _loop(self):
        try:
            while True:
                with self.wake:
                    while not (self.closing or self._ready()):
                        self.wake.wait()
                    if self.closing:
                        return
                self._reap()
                self._admit()
                self._prompt()
                self._generate()
        except BaseException:
            self.proc.kill()
        finally:
            with self.wake:
                self.failed = True
                self.wake.notify_all()

    def _ready(self):
        return (any(c.phase == 'closed' or c.phase == 'prefill' and c.asked or self._hungry(c) for c in self.clients)
                or self.queue and self._place(self.queue[0], False))

    def _hungry(self, client):
        if client.phase != 'active' or client.sampling is None or client.left <= 0:
            return False
        if sum(c.phase in ('active', 'prefill') for c in self.clients) > 1:
            return len(client.out) < WINDOW
        return client.waiting and not client.out

    def _say(self, line, *kinds):
        fields = self._round_trip((line + '\n').encode('ascii'), COMMAND_TIMEOUT_S).split()
        if not fields or fields[0] not in kinds:
            raise EngineError()
        return fields

    def _bind(self, slot):
        key = slot.index, slot.base, slot.cap
        if key != self.bound:
            self._say('L {} {} {}'.format(*key), 'OK')
            self.bound = key

    def _park(self, slot):
        if slot.tokens:
            self._say(f'F {slot.index}', 'OK')
            self.bound = None
            slot.tokens = []
        slot.base = slot.cap = 0

    def _reap(self):
        for client in [c for c in self.clients if c.phase == 'closed']:
            slot = client.slot
            if client.sent and slot.cap:
                # A prompt interrupted between steps leaves a valid prefix.
                self._bind(slot)
                self._say('X', 'OK')
            slot.client = None
            slot.used = time.monotonic()
            with self.wake:
                self.clients.remove(client)
                self.wake.notify_all()

    def _gaps(self):
        gaps, low = [], 0
        for slot in sorted((s for s in self.slots if s.client), key=lambda s: s.base):
            gaps.append((low, slot.base))
            low = slot.base + slot.cap
        gaps.append((low, self.rows))
        return [(a, b) for a, b in gaps if b > a]

    @staticmethod
    def _fits_reservation(client):
        # A writer can already have spent part of its initial ROOM rows.
        # A reader still needs space for the whole prompt, including any
        # prefix that has not reached the device yet.
        used = len(client.ids) if client.phase == 'prefill' else len(client.slot.tokens)
        return used + client.left + 8 <= client.slot.cap

    def _place(self, client, act=True):
        idle = [s for s in self.slots if s.client is None]
        if not idle:
            return False
        need = min(self.rows, up(len(client.ids) + min(client.left, ROOM) + WINDOW + 8))
        gaps = [(a, b) for a, b in self._gaps() if b - a >= need]
        if not gaps and (sum(b - a for a, b in self._gaps()) < need or any(c.sent for c in self.clients)):
            return False
        if not act:
            return True
        if not gaps:
            self._compact()
            gaps = [(a, b) for a, b in self._gaps() if b - a >= need]
        slot = base = None
        for s in idle:  # continue in place when the conversation is still on the cards
            if s.tokens and any(a <= s.base and b - s.base >= need for a, b in gaps):
                common = shared(s.tokens, client.ids)
                if common >= min(len(client.ids), 256) and (slot is None or common > slot[0]):
                    slot = common, s
        if slot:
            slot = slot[1]
            base = slot.base
        else:
            slot = min(idle, key=lambda s: (bool(s.tokens), s.used))
            self._park(slot)
            if client.left <= ROOM and all(self._fits_reservation(c) for c in self.clients):
                # All answers fit their current reservations. Avoid
                # splitting a usable gap while another prefill is in flight.
                base = gaps[0][0]
            else:
                low, high = max(gaps, key=lambda g: g[1] - g[0])
                # Keep growth space when a longer generation is possible.
                base = low if not low else low + (high - low - need) // 2 // GRAIN * GRAIN
        self._clear(base, base + need, slot)
        slot.base, slot.cap, slot.client, client.slot = base, need, client, slot
        self._bind(slot)
        return True

    def _clear(self, low, high, keep):
        for s in self.slots:
            if s is not keep and s.client is None and s.tokens and s.base < high and low < s.base + s.cap:
                self._park(s)

    def _compact(self):
        """Close the holes between conversations. A moved one goes through RAM; its next prompt step restores it."""
        low = 0
        for client in sorted(self.clients, key=lambda c: c.slot.base):
            slot, cap = client.slot, client.slot.cap
            if slot.base != low:
                if client.phase == 'active':
                    ids = list(slot.tokens)
                self._park(slot)
                self._clear(low, low + cap, slot)
                slot.base, slot.cap = low, cap
                self._bind(slot)
                with self.wake:
                    if client.phase == 'active':
                        client.ids = ids
                        client.phase = 'prefill'
                        client.resumed = client.asked = True
            low += cap

    def _admit(self):
        while True:
            with self.wake:
                if not self.queue:
                    return
                client = self.queue[0]
            if client.phase == 'closed' or not self._place(client):
                with self.wake:
                    if client not in self.queue:
                        continue
                    client.deferred = True
                return
            with self.wake:
                if client not in self.queue:  # closed meanwhile
                    client.slot.client = None
                    continue
                self.queue.remove(client)
                self.clients.append(client)
                client.phase = 'prefill'
                client.deferred = False
                client.sent = False
                self.wake.notify_all()

    def _prompt_plan(self, reading):
        pick = self.turn % len(reading)
        if any(c.phase == 'active' for c in self.clients):
            return pick, STEP_BUSY
        if len(reading) == 1:
            return pick, STEP_ALONE
        # Avoid leaving one full shared step for every other lane when
        # the first long reader finishes. Beside a writer those steps
        # would be split into many smaller commands. Only shape the last
        # shared read for a group of similar long prompts. The native
        # engine still controls alignment, tile sizes and restore points.
        sizes = [len(c.ids) for c in reading]
        if (STEP_LONG > STEP_SHARED and min(sizes) >= STEP_ALONE
                and max(sizes) - min(sizes) <= STEP_BUSY):
            # Until P returns, the slot may still hold an older prompt.
            left = [size - (len(c.slot.tokens) if c.sent else 0)
                    for size, c in zip(sizes, reading)]
            if max(left) - min(left) <= STEP_ALONE:
                # The first prompt may have had a head start. Let its
                # peers catch up, breaking ties in round-robin order.
                order = [(pick + i) % len(reading) for i in range(len(reading))]
                pick = max(order, key=left.__getitem__)
                bulk = ((left[pick] - 1) // STEP_BUSY) * STEP_BUSY
                return pick, min(STEP_LONG, max(STEP_BUSY, bulk))
        return pick, STEP_SHARED

    def _prompt(self):
        reading = [c for c in self.clients if c.phase == 'prefill' and (c.asked or c.resumed)]
        if not reading:
            return
        self.turn += 1
        pick, step = self._prompt_plan(reading)
        self.turn += (pick - self.turn) % len(reading)
        client = reading[pick]
        slot = client.slot
        if step != self.step:
            self._say(f'H {step}', 'OK')
            self.step = step
        self._bind(slot)
        # Waiting users repeat the signal, so one that comes too early is not lost.
        self.reading = client if step > STEP_SHARED else None
        try:
            fields = self._say('C' if client.sent else 'P ' + ' '.join(map(str, client.ids)), 'OK', 'MORE')
        finally:
            self.reading = None
        value = int(fields[1])
        if fields[0] == 'MORE':
            client.sent = True
            slot.tokens = client.ids[:value]
            with self.wake:
                if not client.resumed:
                    client.position = value
                self.wake.notify_all()
            return
        slot.tokens = list(client.ids)
        client.sent = False
        stats = self._say('M', 'RAM')
        source, _, cached, fresh, save, restore, used, evict, expired, pressure, failures = map(int, stats[1:])
        if cached != value or fresh + cached != len(client.ids):
            raise EngineError()
        with self.wake:
            if not client.resumed:
                client.reused = value
                client.position = len(client.ids)
                client.ram_stats = dict(mode=('cold', 'active', 'ram')[source], used_bytes=used, save_us=save,
                                        restore_us=restore, evicted=evict, expired=expired, pressure=pressure,
                                        alloc_failures=failures)
            if client.phase != 'closed':
                client.phase = 'active'
            self.wake.notify_all()

    def _grow(self, client):
        """Room for one more window, or back to the queue to be placed again."""
        slot = client.slot
        want = min(self.rows, up(len(slot.tokens) + min(client.left, WINDOW) + 8))
        if want <= slot.cap:
            return True
        limit = min((s.base for s in self.slots if s.client and s.base > slot.base), default=self.rows)
        if slot.base + want <= limit:
            cap = min(limit - slot.base, slot.cap + ROOM)
            self._clear(slot.base, slot.base + cap, slot)
            slot.cap = cap
            self._bind(slot)
            return True
        if not slot.base and slot.cap == self.rows:
            return True
        with self.wake:
            if client.phase == 'closed':
                return False
            client.ids = list(slot.tokens)
            client.phase = 'queued'
            client.resumed = client.asked = True
            slot.client = None
            slot.used = time.monotonic()
            self.clients.remove(client)
            self.queue.appendleft(client)
        return False

    def _deliver(self, client, token, stats=None):
        slot = client.slot
        slot.tokens.append(token)
        client.seeds.popleft()
        client.left = 0 if token in self.stops else client.left - 1
        with self.wake:
            offered, accepted = stats or (client.drafts_offered, client.drafts_accepted)
            client.out.append((token, offered, accepted))
            self.wake.notify_all()

    def _seeds(self, client, count):
        while len(client.seeds) < count:
            client.seeds.append(client.rng.getrandbits(63))
        return list(client.seeds)[:count]

    def _generate(self):
        with self.wake:
            hungry = [c for c in self.clients if self._hungry(c)]
        hungry = [c for c in hungry if self._grow(c)]
        if not hungry:
            return
        if len(hungry) == 1:
            client, = hungry
            others = len(self.clients) > 1
            self._bind(client.slot)
            temp, top_p, top_k, min_p = client.sampling
            for _ in range(min(client.left, WINDOW) if others else 1):
                seed, = self._seeds(client, 1)
                fields = self._say(f'S {temp} {top_p} {top_k} {seed} {min_p}', 'T')
                stats = tuple(map(int, fields[2:])) if len(fields) == 4 else None
                self._deliver(client, int(fields[1]), stats)
                if client.phase != 'active' or not client.left:
                    break
            return
        jobs, remaining = {}, {}
        for client in hungry:
            slot = client.slot
            count = min(client.left, WINDOW, slot.cap - len(slot.tokens) - 2)
            if count < 1:
                continue  # the last rows of the context, once it is alone
            temp, top_p, top_k, min_p = client.sampling
            seeds = ' '.join(map(str, self._seeds(client, count)))
            ok = self._say(f'A {slot.index} {temp} {top_p} {top_k} {min_p} {seeds}', 'OK')
            if ok != ['OK', str(len(jobs) + 1)] or slot.index in jobs:
                raise EngineError()
            jobs[slot.index] = client
            remaining[slot.index] = count
        if not jobs:
            return

        # A lane may finish early at a native stop. Hold its final token
        # until the engine confirms every lane completed this window.
        final = {}
        for fields in self._lines(' '.join(['G', *map(str, sorted(self.stops))])):
            if fields[0] == 'DONE':
                if fields != ['DONE', str(len(jobs))] or len(final) != len(jobs):
                    raise EngineError()
                for index, token in final.items():
                    self._deliver(jobs[index], token)
                return
            if (fields[0] != 't' or len(fields) != 3 or
                    not all(f.isdecimal() and len(f) <= 6 for f in fields[1:])):
                raise EngineError()
            index, token = int(fields[1]), int(fields[2])
            if index not in jobs or index in final or token >= 262144:
                raise EngineError()
            remaining[index] -= 1
            if token in self.stops or remaining[index] == 0:
                final[index] = token
            else:
                self._deliver(jobs[index], token)
        raise EngineError()

    def _lines(self, command):
        """Replies of one joint window, up to and including DONE."""
        os.write(self.proc.stdin.fileno(), (command + '\n').encode('ascii'))
        fd = self.proc.stdout.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        pending = b''
        while True:
            if not poller.poll(COMMAND_TIMEOUT_S * 1000):
                raise EngineError()
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EngineError()
            *lines, pending = (pending + chunk).split(b'\n')
            for line in lines:
                fields = line.decode('ascii').split()
                if not fields:
                    raise EngineError()
                yield fields
                if fields[0] == 'DONE':
                    return
