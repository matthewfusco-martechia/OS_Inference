from copy import deepcopy
from pathlib import Path
import runpy
import unittest

audit = runpy.run_path(str(Path(__file__).with_name('review.py')))


class Published(unittest.TestCase):
    def setUp(self):
        self.old, self.build, self.worker = audit['observed']()

    def test_observation(self):
        self.assertEqual(audit['check'](self.old, self.build, self.worker), 'nonempty at application constructor')

    def test_crossed(self):
        check = audit['check']
        self.assertRaises(ValueError, check, self.old[:-1], self.build, self.worker)
        self.assertRaises(ValueError, check, self.old, self.old[-2], self.worker)
        self.assertRaises(ValueError, check, self.old, self.build, self.old[-1])
        self.assertRaises(ValueError, check, self.old, self.worker, self.build)

    def test_identity(self):
        other = deepcopy(self.build)
        other['product_sha256'] = self.old[-1]['product_sha256']
        self.assertRaises(ValueError, audit['check'], self.old, other,
                          dict(self.worker, product_sha256=other['product_sha256']))

    def test_hold(self):
        for change in [
            dict(worker_exit=-9), dict(worker_exit=73), dict(worker_exit=True),
            dict(wrapper=7), dict(supervisor=7), dict(no_group=False),
            dict(launch_to_wait_ns=0), dict(launch_to_wait_ns=5_000_000_001),
            dict(stdout_bytes=1), dict(stderr_bytes=1), dict(commands=2),
            dict(swap_delta=[1, 0]), dict(ac=False), dict(guards=5),
            dict(cpu_idle_percent=[64, 99]), dict(gpu_busy_percent=[0, 16]),
            dict(timing_credit=True), dict(model=True), dict(real_score=True)
        ]:
            with self.subTest(change=change):
                self.assertRaises(ValueError, audit['check'], self.old, self.build,
                                  dict(self.worker, **change))


if __name__ == '__main__':
    unittest.main()
