"""Run with python3 -I -B -S Research/ProjectDeletion/test_ledger.py."""
from contextlib import closing
from multiprocessing import get_context
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import Denied, Effect, Host, Target, initialize

A, B = b"a" * 16, b"b" * 16


class Fixtures:
    """Independent synthetic inventory. No files or keys represent the objects."""
    def __init__(self, root):
        self.path = root / "synthetic.sqlite"

    def seed(self, target):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS fake(scope,kind,generation,PRIMARY KEY(scope,kind))")
            for kind in ("archive", "key"):
                db.execute("INSERT INTO fake VALUES(?,?,?)", (target.scope, kind, target.generation))

    def rows(self, scope=A):
        with closing(sqlite3.connect(self.path)) as db:
            return dict(db.execute("SELECT kind,generation FROM fake WHERE scope=?", (scope,)))

    def remove(self, target, kind):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            args = (target.scope, kind)
            row = db.execute("SELECT generation FROM fake WHERE scope=? AND kind=?", args).fetchone()
            if row is None:
                return Effect.ABSENT
            if row != (target.generation,):
                raise Denied("Object generation mismatch")
            db.execute("DELETE FROM fake WHERE scope=? AND kind=?", args)
            return Effect.REMOVED

    def archive(self, target):
        return self.remove(target, "archive")

    def key(self, target):
        return self.remove(target, "key")


def interrupted(root, point):
    # A fresh interpreter reconnects to the disposable ledger, then dies
    # without Python cleanup at the chosen external side-effect boundary.
    host, fake = Host(root / "policy.sqlite", A), Fixtures(root)

    def erase(target, kind):
        if point == "before_" + kind:
            os._exit(73)
        result = fake.remove(target, kind)
        if point == "after_" + kind:
            os._exit(73)
        return result

    host.retry(host.pending(), lambda t: erase(t, "archive"), lambda t: erase(t, "key"))


def competing_opt_out(root):
    try:
        Host(root / "policy.sqlite", A).request_delete(Target(A, 1))
    except sqlite3.OperationalError as exc:
        if "locked" in str(exc):
            return
        raise
    raise AssertionError("Opt-out accepted during authorized operation")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "policy.sqlite"
        initialize(self.path)
        self.host = Host(self.path, A)
        self.target = self.host.opt_in(None, confirmed=True)
        self.fake = Fixtures(self.root)
        self.fake.seed(self.target)

    def unexpected(self, _):
        self.fail("Callback should not run")

    def recover(self):
        fresh = Host(self.path, A)
        self.assertEqual(fresh.pending(), self.target)
        self.assertIsNone(fresh.disabled())
        with self.assertRaises(Denied):
            fresh.authorized(self.target, self.unexpected)
        with self.assertRaises(Denied):
            fresh.opt_in(self.target, confirmed=True)
        self.assertTrue(fresh.retry(self.target, self.fake.archive, self.fake.key))
        self.assertEqual(self.fake.rows(), {})
        again = Host(self.path, A)
        self.assertIsNone(again.pending())
        self.assertFalse(again.retry(self.target, self.unexpected, self.unexpected))
        with self.assertRaises(Denied):
            again.authorized(self.target, self.unexpected)

    def process(self, function, expected, *args):
        child = get_context("spawn").Process(target=function, args=(self.root, *args))
        child.start()
        child.join(15)
        if child.is_alive():
            child.terminate()
            child.join()
            self.fail("Fault injection stalled")
        self.assertEqual(child.exitcode, expected)
        child.close()

    def crash(self, point, remaining):
        self.assertTrue(self.host.request_delete(self.target))
        self.process(interrupted, 73, point)
        self.assertEqual(self.fake.rows(), remaining)
        self.recover()

    def test_before_archive(self):
        self.crash("before_archive", {"archive": 1, "key": 1})

    def test_after_archive(self):
        self.crash("after_archive", {"key": 1})

    def test_before_key(self):
        self.crash("before_key", {"key": 1})

    def test_after_key(self):
        self.crash("after_key", {})

    def test_missing_or_unknown_ledger(self):
        with self.assertRaises(FileExistsError):
            initialize(self.path)
        missing = self.root / "missing.sqlite"
        with self.assertRaises(sqlite3.OperationalError):
            Host(missing, A).authorized(self.target, self.unexpected)
        self.assertFalse(missing.exists())
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA user_version=42")
        with self.assertRaises(Denied):
            self.host.authorized(self.target, self.unexpected)

    def test_scope_and_generation(self):
        second = Host(self.path, B)
        with self.assertRaises(Denied):
            second.authorized(Target(B, 1), self.unexpected)
        b = second.opt_in(None, confirmed=True)
        self.fake.seed(b)
        for bad in (b, Target(A, 2), Target(A, True)):
            with self.assertRaises(Denied):
                self.host.authorized(bad, self.unexpected)
            with self.assertRaises(Denied):
                self.host.request_delete(bad)
        self.host.request_delete(self.target)
        self.assertIsNone(second.pending())
        with self.assertRaises(Denied):
            second.retry(self.target, self.unexpected, self.unexpected)
        self.recover()
        self.assertEqual(second.authorized(b, lambda t: t), b)
        self.assertEqual(self.fake.rows(B), {"archive": 1, "key": 1})

    def test_reader_excludes_delete(self):
        entrant = Host(self.path, A)

        def read(target):
            with self.assertRaises(sqlite3.OperationalError):
                entrant.request_delete(target)

        self.host.authorized(self.target, read)
        self.assertIsNone(entrant.pending())
        with self.assertRaises(Denied):
            entrant.retry(self.target, self.unexpected, self.unexpected)
        self.assertTrue(entrant.request_delete(self.target))
        self.recover()

    def test_process_exclusion(self):
        self.host.authorized(self.target, lambda _: self.process(competing_opt_out, 0))
        self.assertIsNone(self.host.pending())
        self.assertTrue(self.host.request_delete(self.target))
        self.recover()

    def test_delete_excludes_reentry(self):
        entrant = Host(self.path, A)
        self.host.request_delete(self.target)

        def remove(target):
            with self.assertRaises(sqlite3.OperationalError):
                entrant.authorized(target, self.unexpected)
            with self.assertRaises(sqlite3.OperationalError):
                entrant.retry(target, self.unexpected, self.unexpected)
            with self.assertRaises(sqlite3.OperationalError):
                entrant.opt_in(target, confirmed=True)
            return self.fake.archive(target)

        self.assertTrue(self.host.retry(self.target, remove, self.fake.key))

    def test_unavailable_is_not_absent(self):
        self.host.request_delete(self.target)
        for result in (None, False, True):
            with self.assertRaises(Denied):
                self.host.retry(self.target, lambda _: result, self.unexpected)

        def unavailable(_):
            raise OSError("Synthetic inaccessible parent")

        with self.assertRaises(OSError):
            self.host.retry(self.target, unavailable, self.unexpected)
        self.assertEqual(self.fake.rows(), {"archive": 1, "key": 1})
        with self.assertRaises(OSError):
            self.host.retry(self.target, self.fake.archive, unavailable)
        self.assertEqual(self.fake.rows(), {"key": 1})
        self.recover()

    def test_explicit_replacement(self):
        self.host.request_delete(self.target)
        stale = self.host.pending()
        self.recover()
        self.assertFalse(self.host.request_delete(stale))
        with self.assertRaises(Denied):
            self.host.opt_in(None, confirmed=True)
        with self.assertRaises(Denied):
            self.host.opt_in(stale, confirmed=False)
        reopened = Host(self.path, A)
        self.assertEqual(reopened.disabled(), stale)
        fresh = reopened.opt_in(reopened.disabled(), confirmed=True)
        self.fake.seed(fresh)
        self.assertIsNone(self.host.disabled())
        with self.assertRaises(Denied):
            self.host.retry(stale, self.unexpected, self.unexpected)
        with self.assertRaises(Denied):
            self.host.request_delete(stale)
        with self.assertRaises(Denied):
            self.host.authorized(stale, self.unexpected)
        self.assertEqual(self.host.authorized(fresh, lambda t: t.generation), 2)
        self.assertEqual(self.fake.rows(), {"archive": 2, "key": 2})

    def test_wrong_object_generation(self):
        self.host.request_delete(self.target)
        with closing(sqlite3.connect(self.fake.path)) as db, db:
            db.execute("UPDATE fake SET generation=2 WHERE kind='archive'")
        with self.assertRaises(Denied):
            self.host.retry(self.target, self.fake.archive, self.unexpected)
        self.assertEqual(self.host.pending(), self.target)
        self.assertEqual(self.fake.rows(), {"archive": 2, "key": 1})

    def test_wrong_key_generation(self):
        self.host.request_delete(self.target)
        with closing(sqlite3.connect(self.fake.path)) as db, db:
            db.execute("UPDATE fake SET generation=2 WHERE kind='key'")
        with self.assertRaises(Denied):
            self.host.retry(self.target, self.fake.archive, self.fake.key)
        self.assertEqual(self.host.pending(), self.target)
        self.assertEqual(self.fake.rows(), {"key": 2})

    def test_intent_write_failure(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TRIGGER fail BEFORE UPDATE OF state ON policy
                         WHEN NEW.state='pending' BEGIN SELECT RAISE(ABORT, 'synthetic'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                self.host.request_delete(self.target)
            with self.assertRaises(Denied):
                self.host.retry(self.target, self.unexpected, self.unexpected)
            self.assertEqual(self.fake.rows(), {"archive": 1, "key": 1})
            db.execute("DROP TRIGGER fail")
        self.host.request_delete(self.target)
        self.recover()

    def test_final_write_failure(self):
        self.host.request_delete(self.target)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TRIGGER fail BEFORE UPDATE OF state ON policy
                         WHEN NEW.state='off' BEGIN SELECT RAISE(ABORT, 'synthetic'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                self.host.retry(self.target, self.fake.archive, self.fake.key)
            self.assertEqual(self.fake.rows(), {})
            db.execute("DROP TRIGGER fail")
        self.recover()


if __name__ == "__main__":
    unittest.main()
