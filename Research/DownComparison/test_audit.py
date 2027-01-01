"""Mutate the redacted interval summary. No Metal or model access."""
from pathlib import Path
import runpy
import unittest

AUDIT = runpy.run_path(str(Path(__file__).with_name('audit.py')))


class Observation(unittest.TestCase):
    def test_decision(self):
        self.assertEqual(AUDIT['check'](AUDIT['read']()), {
            'decision': 'stop',
            'measured_sums_ns': [86211584, 155605333],
            'charged_delta_ns': 86890709,
            'compared_bf16': 104857600,
            'speed_credit': False,
        })

    def mutations(self, cases):
        for path, value in cases:
            with self.subTest(path=path):
                item = cursor = AUDIT['read']()
                for k in path[:-1]:
                    cursor = cursor[k]
                cursor[path[-1]] = value
                with self.assertRaises(ValueError):
                    AUDIT['check'](item)

    def test_exit_and_admission(self):
        self.mutations([
            (('build', 'supervisor'), 1),
            (('build', 'libraries', 3), 'a'*64),
            (('admission', 'cpu_idle_percent', 2, 0), 64),
            (('admission', 'gpu_percent', 0), 16),
            (('admission', 'swapins_delta'), 1),
            (('process', 'observed_peak_bytes'), 12 << 30),
            (('process', 'reap'), False),
            (('process', 'wrapper'), 1),
            (('process', 'samples'), 1),
            (('process', 'stderr_size'), 1),
        ])

    def test_correctness(self):
        self.mutations([(('observation', 'hashes', i), 'b'*64) for i in [0, 5, 9, 11, 12, 13, 18, 23]])

    def test_costs_and_order(self):
        self.mutations([
            (('observation', 'samples', 1, 'warmup'), False),
            (('observation', 'samples', 8, 'arm'), 0),
            (('observation', 'samples', 4, 'gpu_duration_ns'), [1, 1]),
            (('observation', 'samples', 2, 'phase_ns', 'issue'), 0),
            (('observation', 'samples', 9, 'audit_ns'), 0),
            (('observation', 'pipeline_setup_ns', 0), 5),
            (('observation', 'orders', 'BA', 'delta_with_setup_ns'), -1),
            (('observation', 'pooled_median_delta_ns'), [-1, 2]),
            (('observation', 'per_arm_max_allocated_sample_bytes', 0), 0),
            (('observation', 'allocation_samples_nonincreasing'), False),
            (('observation', 'disposition'), 'hold_for_independent_review'),
            (('observation', 'speed_credit'), True),
        ])


if __name__ == '__main__':
    unittest.main()
