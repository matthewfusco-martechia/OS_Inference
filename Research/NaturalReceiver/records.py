"""Synthetic receiver persistence. No execution, scoring or authorization API."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def valid(pin):
    return type(pin) is str and len(pin) == 64 and pin != "0" * 64 and all(t in "0123456789abcdef" for t in pin)


def identity(*, forced, genesis, source, binary, build):
    """All five pins are independent trusted inputs in the protocol model."""
    fields = dict(forced=forced, genesis=genesis, source=source, binary=binary, build=build)
    require(all(valid(v) for v in fields.values()), "origin")
    return digest(canonical(dict(version="receiver-study-1", **fields)))


def _dir(path):
    require(isinstance(path, Path) and path.resolve(strict=True) == path, "directory")
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        require(st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700 and
                os.path.samestat(st, path.lstat()), "private directory")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read(fd, name):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd), "rb") as stream:
        st = os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid() and
                stat.S_IMODE(st.st_mode) == 0o600 and 0 < st.st_size <= 4096, "entry")
        data = stream.read(4097)
        st2 = os.fstat(stream.fileno())
        require(len(data) == st.st_size == st2.st_size and st.st_ctime_ns == st2.st_ctime_ns and
                os.path.samestat(st, os.stat(name, dir_fd=fd, follow_symlinks=False)), "entry changed")
    return data


def _append(fd, name, data):
    require(type(data) is bytes and 0 < len(data) <= 4096, "write")
    mode = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY
    with os.fdopen(os.open(name, mode, 0o600, dir_fd=fd), "wb", buffering=0) as stream:
        require(stream.write(data) == len(data), "short write")
        os.fsync(stream.fileno())
    os.fsync(fd)
    require(_read(fd, name) == data, "readback")


class Journal:
    """One enrollment of a synthetic stream. Authenticated external history is mandatory.

    Opening a new handle requires an externally retained list of completed records.
    A pending precommit has no resume path. Only the object that wrote it can deliver.
    """
    @classmethod
    def create(cls, path, origin):
        require(valid(origin), "origin")
        path.mkdir(mode=0o700, exist_ok=False)
        fd = _dir(path)
        try:
            require(not os.listdir(fd), "new")
            _append(fd, "origin", canonical(dict(origin=origin)))
        finally:
            os.close(fd)
        return cls(path, origin, ())

    def __init__(self, path, origin, attested):
        require(valid(origin) and type(attested) is tuple and len(attested) % 2 == 0 and
                len(attested) <= 42 and all(type(b) is bytes for b in attested), "closed prefix")
        self.path = path
        self.origin = origin
        self.history = attested
        self.closed = False
        self.fd = _dir(path)
        try:
            self.read()
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            os.close(self.fd)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, cls, exc, tb):
        try:
            if exc is not None and not self.closed:
                self.stop()
        finally:
            self.close()

    def _check(self):
        require(not self.closed, "closed")
        require(self.path.resolve(strict=True) == self.path and
                os.path.samestat(self.path.lstat(), os.fstat(self.fd)), "directory changed")
        require(set(os.listdir(self.fd)) == {"origin", *(f"{i:02}" for i in range(len(self.history)))},
                "extra, missing, stopped or incomplete entry")
        require(_read(self.fd, "origin") == canonical(dict(origin=self.origin)), "crossed origin")
        previous = self.origin
        for i, payload in enumerate(self.history):
            previous = self._entry(i, previous, payload)
            require(_read(self.fd, f"{i:02}") == previous, "prefix bytes")
            previous = digest(previous)
        return previous

    @staticmethod
    def _entry(i, previous, data):
        require(type(data) is bytes and 0 < len(data) <= 2048, "payload")
        return canonical(dict(index=i, previous=previous, phase="delivery" if i % 2 else "precommit",
                              payload=digest(data)))

    def read(self):
        self._check()
        return self.history

    def append_once(self, prior, payload):
        try:
            previous = self._check()
            require(type(prior) is tuple and all(type(b) is bytes for b in prior)
                    and prior == self.history and len(prior) < 42, "continuity")
            i = len(prior)
            _append(self.fd, f"{i:02}", self._entry(i, previous, payload))
            self.history += (payload,)
            self._check()
            return digest(payload)
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if not self.closed:
            try:
                _append(self.fd, "stopped", canonical(dict(hold=True)))
            finally:
                self.close()
