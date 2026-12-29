import contextlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
import cold_cache
import registry_asr as bench


class MemoryTests(unittest.TestCase):
    def test_subtracts_stable_idle_from_peak(self):
        self.assertEqual(bench.memory_summary([100, 102, 101], [110, 250, 180]), (101, 250, 149))

    def test_invalid_samples_fail(self):
        for idle, work in [([], [3]), ([1], [3]), ([1, 2], []), ([1, -1], [3]),
                           ([1, 2], [1]), ([0, 1048577], [2000000]), ([1, 2], [float('nan')]),
                           ([True, 2], [3])]:
            with self.subTest(idle=idle, work=work), self.assertRaises(ValueError):
                bench.memory_summary(idle, work)


    def test_baseline_waits_for_first_stable_window(self):
        samples = [10_000_000, 13_000_000, 9_000_000, 100, 102, 101, 103, 100]
        observations = []
        with mock.patch.object(bench.time, 'sleep'):
            self.assertEqual(bench.sample_idle(mock.Mock(side_effect=samples), observations), samples[-5:])
        self.assertEqual(observations, samples)

    def test_baseline_timeout_rejects_unstable_samples(self):
        with mock.patch.object(bench.time, 'sleep'), \
             mock.patch.object(bench.time, 'monotonic', side_effect=[0, 0, 1, 2, 3]):
            with self.assertRaisesRegex(ValueError, 'did not settle'):
                bench.sample_idle(mock.Mock(side_effect=[0, 2_000_000, 0]), [])


class ColdTests(unittest.TestCase):
    def test_eviction_precedes_timer_and_request_follows_ready(self):
        events = []
        @contextlib.contextmanager
        def server(*args):
            events.append('ready')
            yield object()
            events.append('stop')
        def clock():
            events.append('clock')
            return len(events)
        with mock.patch.object(bench, 'server', server), mock.patch.object(bench.time, 'monotonic', clock), \
             mock.patch.object(bench, 'request', side_effect=lambda *a: events.append('request')), \
             mock.patch.object(bench, 'check', return_value=('reference', 0, '')):
            elapsed, reference, evidence = bench.cold_start([], 1, None,
                lambda: events.append('evict') or ['zero pages'], None, 'gpu', None)
        self.assertEqual(events, ['evict', 'clock', 'ready', 'clock', 'request', 'stop'])
        self.assertEqual((elapsed, reference, evidence), (2, 'reference', ['zero pages']))

    def test_failed_reset_never_launches(self):
        with mock.patch.object(bench, 'server') as server:
            with self.assertRaisesRegex(RuntimeError, 'resident'):
                bench.cold_start([], 1, None, mock.Mock(side_effect=RuntimeError('resident')), None, 'gpu', None)
            server.assert_not_called()

    def test_open_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model'
            path.write_bytes(b'model')
            processes = Path(directory) / 'proc'
            processes.mkdir()
            (processes / '123').symlink_to('/proc/self', target_is_directory=True)
            with path.open('rb'):
                with self.assertRaisesRegex(RuntimeError, 'model file open'):
                    cold_cache.ensure_unused([path], processes)


class RegistryTests(unittest.TestCase):
    def test_report_uses_increment_and_marks_npu_unsupported(self):
        timing = 'features;dur=100, audio_encoder;dur=200, text_decoder;dur=300'
        def measured(peak, idle, raw_peak):
            return {'single': [(2.0, timing)] * 5,
                    'concurrent': {n: [([2.0] * n, 2.0)] * 3 for n in (1, 2, 4, 8)},
                    'load_s': [3, 1, 2], 'peak_resident_bytes': 500,
                    'peak_device_memory_bytes': peak, 'idle_device_memory_bytes': idle,
                    'device_memory': {'raw_peak_bytes': raw_peak}}
        args = types.SimpleNamespace(gufo_revision='a' * 40, extension_revision='b' * 40)
        raw = {'gpu': measured(150, 100, 250), 'npu': measured(None, None, None)}
        with mock.patch.object(Path, 'read_text', return_value='model name : AMD Ryzen AI MAX+ 395\n'):
            report = bench.registry(args, raw, b'audio')
        suites = {s['id']: s for s in report['suites']}
        self.assertEqual(suites['loading']['title'], 'Cold model loading to HTTP readiness')
        self.assertEqual(suites['loading']['results'][0]['metrics']['load_ready_s']['value'], 2)
        results = suites['memory']['results']
        self.assertEqual(results[0]['metrics']['peak_device_memory_bytes']['value'], 150)
        self.assertEqual(results[1]['metrics']['peak_device_memory_bytes'],
                         {'value': None, 'status': 'unsupported'})
        self.assertIn('minus the stable prelaunch idle', ' '.join(report['runs']['gpu']['notes']))
        self.assertIn('discarded warm-up burst', ' '.join(report['runs']['gpu']['notes']))


if __name__ == '__main__':
    unittest.main()
