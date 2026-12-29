"""Reproduce the lane boundary failures without a model or a background scheduler."""

import random
import threading
import unittest
from collections import deque

from serve.nemo.chat import EngineError
from serve.nemo.lanes import Client, GRAIN, LaneEngine, ROOM, Slot


class Replay(LaneEngine):
    """Provide native replies directly, keeping the real scheduler methods."""

    def __init__(self):
        self.rows = 200704
        self.slots = [Slot(i) for i in range(6)]
        self.clients = []
        self.queue = deque()
        self.wake = threading.Condition()
        self.bound = None
        self.stops = {2}
        self.acks = deque()
        self.lines = iter(())

    def _bind(self, slot):
        self.bound = slot.index

    def _say(self, command, *args):
        if not command.startswith('A '):
            raise AssertionError('unexpected command')
        return ['OK', str(self.acks.popleft())]

    def _lines(self, command):
        if command != 'G 2':
            raise AssertionError('unexpected window')
        yield from self.lines

    def ready_pair(self):
        for i in (0, 1):
            self.queue.append(Client(self, [i + 10] * 8, 2))
        self._admit()
        for i, client in enumerate(self.clients):
            client.phase = 'active'
            client.slot.tokens = list(client.ids)
            client.rng = random.Random(i)
            client.sampling = (0, 1, 0, 0)
        self.acks.extend((1, 2))


class Windows(unittest.TestCase):
    def setUp(self):
        self.engine = Replay()
        self.engine.ready_pair()

    def feed(self, *lines):
        self.engine.lines = (line.split() for line in lines)
        self.engine._generate()

    def test_interleaving_and_real_stop(self):
        self.feed('t 1 11', 't 0 2', 't 1 13', 'DONE 2')
        first, second = self.engine.clients
        self.assertEqual([[x[0] for x in c.out] for c in (first, second)], [[2], [11, 13]])
        self.assertEqual([first.left, second.left], [0, 0])

    def test_ack_count(self):
        self.engine.acks[1] = 3
        with self.assertRaises(EngineError):
            self.feed('t 0 2', 't 1 2', 'DONE 2')

    def test_missing_token(self):
        with self.assertRaises(EngineError):
            self.feed('t 0 10', 't 1 11', 't 1 13', 'DONE 2')
        self.assertGreater(self.engine.clients[1].left, 0)

    def test_bad_done(self):
        with self.assertRaises(EngineError):
            self.feed('t 0 2', 't 1 2', 'DONE 1')
        self.assertFalse(any(c.out for c in self.engine.clients))

    def test_missing_done(self):
        with self.assertRaises(EngineError):
            self.feed('t 0 2', 't 1 2')

    def test_after_stop(self):
        with self.assertRaises(EngineError):
            self.feed('t 0 2', 't 0 11', 't 1 2', 'DONE 2')

    def test_wrong_lane(self):
        with self.assertRaises(EngineError):
            self.feed('t 5 2', 't 1 2', 'DONE 2')

    def test_invalid_token(self):
        for value in ('-1', '262144', '1_2', 'bad'):
            with self.subTest(value=value), self.assertRaises(EngineError):
                self.engine = Replay()
                self.engine.ready_pair()
                self.feed('t 0 ' + value, 't 0 11', 't 1 2', 'DONE 2')

    def test_closed_is_not_running(self):
        self.engine.clients[0].phase = 'closed'
        self.assertEqual(self.engine.running(), 1)
        self.engine.clients[1].phase = 'closed'
        self.assertEqual(self.engine.running(), 0)


class Layout(unittest.TestCase):
    def test_allow_growth_after_first_part_of_a_long_answer(self):
        engine = Replay()
        writer = Client(engine, [10] * 32768, ROOM + 1024)
        engine.queue.append(writer)
        engine._admit()
        writer.phase = 'active'
        writer.slot.tokens = writer.ids + [11] * 1024
        writer.left -= 1024
        engine.queue.append(Client(engine, [12] * 32768, 128))
        engine._admit()
        self.assertEqual(len(engine.clients), 2)
        # Fill the original reservation up to its guard. The next window
        # should grow in place instead of sending the writer to the queue.
        extra = writer.slot.cap - 8 - len(writer.slot.tokens)
        writer.slot.tokens.extend([11] * extra)
        writer.left -= extra
        self.assertTrue(engine._grow(writer))
        self.assertEqual(writer.phase, 'active')
        self.assertLessEqual(writer.slot.base + writer.slot.cap, engine.clients[1].slot.base)

    def test_admit_during_partial_prefill(self):
        for budget, count in [(128, 6), (512, 6), (1024, 5), (4096, 5)]:
            with self.subTest(budget=budget):
                engine = Replay()
                first = Client(engine, [10] * 32768, budget)
                engine.queue.append(first)
                engine._admit()
                first.asked = first.sent = True
                first.slot.tokens = first.ids[:GRAIN]
                engine.queue.extend(Client(engine, [i] * 32768, budget) for i in range(11, 16))
                engine._admit()
                self.assertEqual(len(engine.clients), count)
                self.assertEqual(len(engine.queue), 6 - count)
                end = 0
                for c in sorted(engine.clients, key=lambda x: x.slot.base):
                    self.assertGreaterEqual(c.slot.base, end)
                    self.assertEqual(c.slot.base % GRAIN, 0)
                    end = c.slot.base + c.slot.cap
                    self.assertLessEqual(end, engine.rows)

    def test_six_long_reservations_including_alignment_and_guard(self):
        for size, limit, count, free in [
            (32542, 4096, 6, 1536),
            (32768, 4096, 6, 0),
            (32872, 4096, 6, 0),
            (32873, 4096, 5, 36352),
            (32768, 4200, 6, 0),
            (32768, 4201, 5, 36352),
        ]:
            with self.subTest(size=size, limit=limit):
                engine = Replay()
                engine.rows = 221952
                engine.queue.append(Client(engine, [10] * size, limit))
                engine._admit()
                first = engine.clients[0]
                first.asked = first.sent = True
                first.slot.tokens = first.ids[:GRAIN]
                engine.queue.extend(Client(engine, [i] * size, limit) for i in range(11, 16))
                engine._admit()
                self.assertEqual(len(engine.clients), count)
                self.assertEqual(len(engine.queue), 6 - count)
                cursor = 0
                for c in engine.clients:
                    self.assertEqual(c.slot.base, cursor)
                    self.assertGreaterEqual(c.slot.cap, size + limit + 24)
                    self.assertEqual(c.slot.cap % GRAIN, 0)
                    cursor += c.slot.cap
                self.assertEqual(engine.rows - cursor, free)
