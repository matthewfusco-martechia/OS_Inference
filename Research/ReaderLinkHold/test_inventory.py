from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inventory as m


class Checks(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(box.cleanup)
        self.base = Path(box.name)
        self.trial = self.base/'trial'
        self.tmp = self.trial/'tmp'
        self.roles = [self.tmp/r for r in m.ROLES]
        for p in [self.trial, self.tmp, *self.roles]:
            p.mkdir(0o700)
        self.zero = m.snapshot(self.trial, 0)

    def refuse(self, n, prev):
        with self.assertRaises((ValueError,OSError)):
            m.snapshot(self.trial, n, prev)

    def test_idle_or_active(self):
        rows = [self.zero]
        for i, p in enumerate(self.roles):
            if i:
                rows.append(m.snapshot(self.trial, i, rows[-1]))
            if i != 1:
                os.utime(p, ns=(10, 10))
            old = rows[-1]['roles'][p.name]
            rows.append(m.snapshot(self.trial, i+1, rows[-1]))
            new = rows[-1]['roles'][p.name]
            self.assertEqual(old['base'], new['base'])
            self.assertEqual(old['seal']==new['seal'], i==1)
            self.assertIs(new['marker'], False)
        history = json.loads(json.dumps(rows))
        self.assertEqual(m.review_links(self.trial, history), rows[-1])
        four = [history[i] for i in (0,1,3,5)]
        self.assertEqual(m.review(self.trial, four), rows[-1])
        with self.assertRaises(ValueError):
            m.review_links(self.trial, four)

    def test_compiler_removed_transient(self):
        q = self.roles[0]/'ephemeral'
        q.touch(0o600)
        q.unlink()
        m.snapshot(self.trial, 1, self.zero)

    def test_191_marker_refused(self):
        q = self.roles[0]/'TemporaryDirectory.A1b2C3'
        q.mkdir(0o700)
        (q/'.keep-directory').touch(0o600)
        self.refuse(1, self.zero)

    def test_other_residues(self):
        for name in ('.keep-directory','modules.timestamp','unclaimed'):
            p = self.roles[0]/name
            p.touch(0o600)
            self.refuse(1, self.zero)
            p.unlink()
        (self.roles[2]/'extra').mkdir(0o700)
        self.refuse(1, self.zero)

    def test_role_members(self):
        (self.tmp/'extra').mkdir(0o700)
        self.refuse(0, None)
        (self.tmp/'extra').rmdir()
        self.roles[0].rename(self.tmp/'other')
        self.refuse(0, None)

    def test_inactive_change(self):
        os.utime(self.roles[1], ns=(1, 1))
        self.refuse(1, self.zero)

    def test_prior_change_and_same_count(self):
        first = m.snapshot(self.trial, 1, self.zero)
        os.utime(self.roles[0], ns=(1, 1))
        self.refuse(1, first)
        self.refuse(2, first)

    def test_root_stamp(self):
        os.utime(self.tmp, ns=(1, 1))
        self.refuse(1, self.zero)

    def test_role_replacement(self):
        self.roles[0].rename(self.base/'held')
        self.roles[0].mkdir(0o700)
        self.refuse(1, self.zero)
        changed = deepcopy(self.zero)
        changed['completed'] = 1
        changed['roles']['untouched']['base'] = '1'*64
        with self.assertRaises(ValueError):
            m.transition(self.zero, changed)

    def test_symlinks(self):
        (self.base/'alias').symlink_to(self.trial)
        with self.assertRaises(OSError):
            m.snapshot(self.base/'alias',0)
        self.roles[1].rmdir()
        self.roles[1].symlink_to(self.roles[0])
        self.refuse(0,None)

    def test_nonprivate(self):
        self.roles[0].chmod(0o750)
        self.refuse(0,None)

    def test_malformed_or_prior(self):
        for key,value in [('version',191),('completed',True)]:
            with self.assertRaises(ValueError):
                m.valid(dict(self.zero,**{key:value}))
        row = deepcopy(self.zero)
        row['roles']['untouched']['marker'] = 0
        with self.assertRaises(ValueError):
            m.valid(row)
        self.refuse(1,None)
        self.refuse(2,self.zero)

    def test_independent_reopen(self):
        original = m.observe
        def drift(t, n):
            row = original(t, n)
            os.utime(self.roles[0], ns=(1, 1))
            return row
        with patch.object(m, 'observe', side_effect=drift):
            with self.assertRaisesRegex(ValueError,'independent reopen'):
                m.snapshot(self.trial,1,self.zero)

    def test_descriptor_race(self):
        listing = os.listdir
        def changed(fd):
            names = listing(fd)
            if names == [] and os.fstat(fd).st_ino == self.roles[0].stat().st_ino:
                self.roles[0].rename(self.base/'old')
                self.roles[0].mkdir(0o700)
            return names
        with patch.object(m.os,'listdir',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'changed while open'):
                m.snapshot(self.trial,1,self.zero)


if __name__ == '__main__':
    unittest.main()
