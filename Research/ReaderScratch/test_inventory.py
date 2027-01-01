from pathlib import Path
import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('scratch', HERE / 'inventory.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.trial = self.base / 'trial'
        self.tmp = self.trial / 'tmp'
        self.roles = [self.tmp / r for r in m.ROLES]
        for p in [self.trial, self.tmp, *self.roles]:
            p.mkdir(0o700)
        self.zero = m.snapshot(self.trial, 0)

    def marker(self, i, name='TemporaryDirectory.a1B2c3'):
        folder = self.roles[i] / name
        folder.mkdir(0o700)
        path = folder / m.MARK
        path.touch(0o600)
        return path

    def full(self):
        rows = [self.zero]
        for i in range(3):
            self.marker(i)
            rows.append(m.snapshot(self.trial, i+1, rows[-1]))
        return json.loads(json.dumps(rows))

    def reject(self, *args):
        with self.assertRaises((ValueError, OSError)):
            m.snapshot(self.trial, *args)

    def test_replay(self):
        rows = self.full()
        self.assertEqual(m.review(self.trial, rows), rows[-1])
        for bad in [rows[1:], rows[::-1], [rows[0], rows[0], *rows[2:]]]:
            with self.assertRaises(ValueError):
                m.review(self.trial, bad)
        rows[1]['roles']['untouched']['seal'] = 'f'*64
        with self.assertRaises(ValueError):
            m.review(self.trial, rows)

    def test_unknown_role(self):
        (self.tmp/'unknown').mkdir(0o700)
        self.reject(0)

    def test_unclaimed(self):
        self.marker(0)
        self.marker(2)
        self.reject(1, self.zero)
        self.reject(0)

    def test_order(self):
        self.reject(1, self.zero)
        self.marker(0)
        self.reject(1)
        self.marker(1)
        self.reject(2, self.zero)
        self.reject(True, self.zero)

    def test_name(self):
        for name in ['TemporaryDirectory.a1B2c', 'TemporaryDirectory.a1B2c_',
                     'TemporaryDirectory.é1B2c3','temporarydirectory.a1B2c3']:
            p = self.marker(0, name)
            self.reject(1, self.zero)
            p.unlink()
            p.parent.rmdir()

    def test_extra(self):
        p = self.marker(0)
        (p.parent/'extra').touch(0o600)
        self.reject(1, self.zero)
        self.marker(0, 'TemporaryDirectory.222222')
        self.reject(1, self.zero)

    def test_modes(self):
        p = self.marker(0)
        p.chmod(0o400)
        self.reject(1, self.zero)
        p.chmod(0o600)
        p.parent.chmod(0o750)
        self.reject(1, self.zero)

    def test_contents(self):
        self.marker(0).write_bytes(b'x')
        self.reject(1, self.zero)

    def test_alias(self):
        p = self.marker(0)
        dest = self.base/'copy'
        os.link(p, dest)
        self.reject(1, self.zero)
        p.unlink()
        p.symlink_to(dest)
        self.reject(1, self.zero)

    def test_directory_alias(self):
        self.roles[0].rmdir()
        self.roles[0].symlink_to(self.roles[1])
        self.reject(0)

    def test_ancestor(self):
        alias = self.base/'alias'
        alias.symlink_to(self.base)
        with self.assertRaises(OSError):
            m.snapshot(alias/'trial', 0)

    def test_active_role_replaced(self):
        self.roles[0].rename(self.base/'out')
        self.roles[0].mkdir(0o700)
        self.marker(0)
        self.reject(1, self.zero)

    def test_stat_drift(self):
        self.marker(0)
        os.utime(self.roles[2], ns=(1, 1))
        self.reject(1, self.zero)

    def test_post_replay_replacement(self):
        rows = self.full()
        p = next(self.roles[0].iterdir())/m.MARK
        p.rename(self.base/'old')
        p.touch(0o600)
        with self.assertRaises(ValueError):
            m.review(self.trial, rows)

    def test_race(self):
        p = self.marker(0)
        read = os.read
        def replaced(fd, n):
            p.rename(self.base/'old')
            p.touch(0o600)
            return read(fd, n)
        with patch.object(m.os, 'read', replaced):
            self.reject(1, self.zero)


if __name__ == '__main__':
    unittest.main()
