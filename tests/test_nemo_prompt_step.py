"""Step limits in mixed and interrupted multi-user prefill."""

from collections import deque
import signal
import threading
import unittest
from unittest.mock import Mock, patch

from serve.nemo.lanes import Client, LaneEngine, Slot


class PromptStep(unittest.TestCase):
    def setUp(self):
        e = self.engine = LaneEngine.__new__(LaneEngine)
        e.slots = [Slot(i) for i in range(6)]
        e.clients = []
        e.queue = deque()
        e.wake = threading.Condition()
        for i in range(2):
            c = Client(e, [i] * 32768, 4096)
            c.slot = e.slots[i]
            c.asked = True
            c.phase = 'prefill'
            e.clients.append(c)
        self.a, self.b = e.clients

    def test_long_readers_and_writer(self):
        e = self.engine
        self.assertEqual(e._prompt_step(e.clients), 8192)
        self.b.phase = 'active'
        self.assertEqual(e._prompt_step([self.a]), 1024)
        e.clients.pop()
        self.assertEqual(e._prompt_step(e.clients), 16384)

    def test_short_prompt_or_tail_constrains_other_readers(self):
        e = self.engine
        self.a.ids = self.a.ids[:1024]
        self.assertEqual(e._prompt_step(e.clients), 4096)
        self.a.ids = self.a.ids * 32
        self.b.slot.tokens = [3] * 32768  # stale, no P yet
        self.assertEqual(e._prompt_step(e.clients), 8192)
        self.b.sent = self.b.resumed = True
        self.b.slot.tokens = self.b.ids[:24576]
        self.assertEqual(e._prompt_step(e.clients), 8192)
        self.b.slot.tokens = self.b.ids[:24704]
        self.assertEqual(e._prompt_step(e.clients), 4096)

    def test_new_request_can_interrupt_without_reader_ping_pong(self):
        e = self.engine
        e.reading = self.a
        e.step = 8192
        e.proc = Mock()
        e.proc.poll.return_value = None
        e.poke(self.a)
        e.poke(self.b)
        e.proc.send_signal.assert_not_called()
        queued = Client(e, [1, 2], 1)
        e.queue.append(queued)
        e.poke(queued)
        e.proc.send_signal.assert_called_once_with(signal.SIGUSR1)
        e.slots = e.slots[:2]
        e.poke(queued)
        e.proc.send_signal.assert_called_once()

    def test_rejected_queue_head_and_followers_do_not_interrupt(self):
        e = self.engine
        e.rows = 65536
        e.clients.clear()
        e._bind = Mock()
        e.proc = Mock()
        e.proc.poll.return_value = None
        a, b = [Client(e, [17] * 28672, 128) for _ in range(2)]
        e.queue.extend([a, b])
        e._admit()
        a.asked = a.sent = b.asked = True
        a.slot.tokens = a.ids[:128]
        e.reading = a
        e.step = 8192
        pending = Client(e, [42] * 16384, 128)
        follower = Client(e, [23] * 1024, 8)
        e.queue.extend([pending, follower])
        e.poke(pending)
        e.proc.send_signal.assert_called_once_with(signal.SIGUSR1)
        e._admit()
        self.assertTrue(pending.deferred)
        self.assertEqual(len(e.clients), 2)
        for step in (8192, 16384):
            e.step = step
            for _ in range(10):
                e.poke(pending)
                e.poke(follower)
        self.assertEqual(e.proc.send_signal.call_count, 1)
        b.phase = 'closed'
        e._reap()
        e._admit()
        self.assertEqual(pending.phase, 'prefill')
        self.assertFalse(pending.deferred)
        self.assertEqual(follower.phase, 'prefill')

    def test_cancellation_allows_next_waiter_to_interrupt(self):
        e = self.engine
        e.proc = Mock()
        e.proc.poll.return_value = None
        e.reading, e.step = self.a, 8192
        blocked, new = Client(e, [23], 1), Client(e, [42], 1)
        blocked.deferred = True
        e.queue.extend([blocked, new])
        e.poke(new)
        e.proc.send_signal.assert_not_called()
        e.queue.remove(blocked)
        e.poke(new)
        e.proc.send_signal.assert_called_once_with(signal.SIGUSR1)

    def test_prompt_switches_to_small_step_as_soon_as_one_writes(self):
        e = self.engine
        e._say = Mock(side_effect=[['OK', '8192'], ['MORE', '8192'],
                                   ['OK', '1024'], ['MORE', '9216']])
        e.bound = None
        e.step = None
        e.turn = 0
        e.wake = threading.Condition()
        with patch.object(e, '_bind'):
            e._prompt()
            self.a.phase = 'active'
            e._prompt()
        self.assertEqual([x.args[0] for x in e._say.call_args_list[::2]], ['H 8192', 'H 1024'])
        self.assertEqual(e._say.call_args_list[-1].args[0], 'C')
        self.assertIsNone(e.reading)
