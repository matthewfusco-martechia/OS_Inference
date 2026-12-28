"""Synthetic CPU experiment. No engine, filesystem eraser or key provider."""
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
import os
from pathlib import Path
import sqlite3


class Denied(Exception):
    pass


class Effect(Enum):
    REMOVED = auto()
    ABSENT = auto()  # verified absent in an accessible, trusted store


@dataclass(frozen=True)
class Target:
    scope: bytes
    generation: int


@contextmanager
def _locked(path, create=False):
    # Cooperating readers and writers all use the same exclusive admission
    # gate. Busy is a visible failure, never permission to proceed unlocked.
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True,
                         isolation_level=None, timeout=0)
    try:
        db.execute("PRAGMA synchronous=EXTRA")
        db.execute("BEGIN IMMEDIATE")
        if (db.execute("PRAGMA journal_mode").fetchone() != ("delete",) or
                db.execute("PRAGMA synchronous").fetchone() != (3,)):
            raise Denied("Unsupported transaction mode")
        if not create and (db.execute("PRAGMA application_id").fetchone() != (0x4F535044,) or
                           db.execute("PRAGMA user_version").fetchone() != (1,)):
            raise Denied("Unknown ledger")
        yield db
        db.execute("COMMIT")
    finally:
        db.close()  # rolls back an unfinished transaction


def initialize(path):
    """Explicit first installation only. Never invoked by reconnect or retry."""
    path = Path(path).absolute()
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    with _locked(path, create=True) as db:
        db.execute("""CREATE TABLE policy (
            scope BLOB PRIMARY KEY CHECK(typeof(scope)='blob' AND length(scope)=16),
            generation INTEGER NOT NULL CHECK(typeof(generation)='integer' AND generation>0),
            state TEXT NOT NULL CHECK(state IN ('enabled','pending','off'))
        ) WITHOUT ROWID""")
        db.execute("PRAGMA application_id=0x4f535044")
        db.execute("PRAGMA user_version=1")


@dataclass(frozen=True)
class Host:
    """The caller supplies an independently verified synthetic scope."""
    path: Path
    scope: bytes

    def __post_init__(self):
        if type(self.scope) is not bytes or len(self.scope) != 16 or not any(self.scope):
            raise Denied("Invalid scope")
        object.__setattr__(self, "path", Path(self.path).absolute())

    def _current(self, db):
        row = db.execute("SELECT generation,state FROM policy WHERE scope=?", (self.scope,)).fetchone()
        if row is None:
            return None, None
        generation, state = row
        if type(generation) is not int or generation <= 0 or state not in ("enabled", "pending", "off"):
            raise Denied("Invalid policy")
        return Target(self.scope, generation), state

    def _require(self, db, target):
        current, state = self._current(db)
        if (type(target) is not Target or type(target.scope) is not bytes or
                type(target.generation) is not int or target != current):
            raise Denied("Unknown scope or stale generation")
        return state

    def opt_in(self, previous, *, confirmed):
        """A fresh decision must name the disabled generation it replaces."""
        if confirmed is not True:
            raise Denied("Explicit opt-in required")
        with _locked(self.path) as db:
            if previous is None:
                if self._current(db)[0] is not None:
                    raise Denied("Scope already registered")
                db.execute("INSERT INTO policy VALUES (?,1,'enabled')", (self.scope,))
            else:
                if self._require(db, previous) != "off" or previous.generation == 2**63 - 1:
                    raise Denied("Generation unavailable")
                db.execute("UPDATE policy SET state='enabled',generation=generation+1 WHERE scope=?",
                           (self.scope,))
            return self._current(db)[0]

    def authorized(self, target, operation):
        # Keep the lock across all use. A callback must not return a live reader.
        with _locked(self.path) as db:
            if self._require(db, target) != "enabled":
                raise Denied("Opted out")
            return operation(target)

    def request_delete(self, target):
        # This transaction must COMMIT before either external effect is attempted.
        with _locked(self.path) as db:
            state = self._require(db, target)
            if state == "enabled":
                db.execute("UPDATE policy SET state='pending' WHERE scope=?", (self.scope,))
            return state != "off"

    def pending(self):
        with _locked(self.path) as db:
            target, state = self._current(db)
            return target if state == "pending" else None

    def disabled(self):
        """Recover the generation to bind a new explicit decision after restart."""
        with _locked(self.path) as db:
            target, state = self._current(db)
            return target if state == "off" else None

    def retry(self, target, remove_archive, remove_key):
        with _locked(self.path) as db:
            state = self._require(db, target)
            if state == "off":
                return False
            if state != "pending":
                raise Denied("No committed deletion request")
            for remove in (remove_archive, remove_key):
                effect = remove(target)
                if effect is not Effect.REMOVED and effect is not Effect.ABSENT:
                    raise Denied("Removal unconfirmed")
            db.execute("UPDATE policy SET state='off' WHERE scope=?", (self.scope,))
            return True
