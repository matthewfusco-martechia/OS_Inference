"""Synthetic marker bytes only. One process, one private pipe, no external inputs."""
import json
import os
from threading import Event, Lock, Thread

ROLES = ("agent", "donor", "chat")
SCOPES = ("project", "private")
MARKERS = (b"aaa", b"ddd", b"ccc")
STEPS = ("request", "check", "consume", "bytes")


class Denied(Exception):
    pass


class Trial:
    """Serial reads with at most one queued marker byte and one revoking thread."""

    def __init__(self):
        self.lock = Lock()
        self.pending = Event()
        self.dead = False
        self.revoked = None
        self.trace = []
        self.index = self.sent = self.taken = 0
        self.stage = "request"

    def __enter__(self):
        self.reader, self.writer = os.pipe()
        for fd in (self.reader, self.writer):
            os.set_blocking(fd, False)
        return self

    def __exit__(self, *_):
        os.close(self.writer)
        os.close(self.reader)

    def require(self, valid):
        if not valid or self.dead or self.pending.is_set():
            self.dead = True
            raise Denied

    def advance(self, role, step):
        with self.lock:
            self.require(self.index < 3 and role == ROLES[self.index]
                         and step in STEPS[:-1] and step == self.stage)
            self.trace.append(step)
            self.stage = STEPS[STEPS.index(step) + 1]

    def withdraw(self, scope):
        self.pending.set()
        with self.lock:
            self.dead = True
            if scope not in SCOPES or self.revoked is not None:
                raise Denied
            self.revoked = scope
            self.trace.append("effective")

    def send(self, race=None):
        thread = None
        try:
            with self.lock:
                self.require(self.stage == "bytes" and self.sent == self.taken < 3)
                self.trace.append("validated")
                if race is not None:
                    # Force a request after validation, still inside the write critical section.
                    thread = Thread(target=self.withdraw, args=(race,))
                    thread.start()
                    if not self.pending.wait(2):
                        raise RuntimeError("withdrawal thread stalled")
                    self.trace.append("request_observed")
                marker = MARKERS[self.index][self.sent:self.sent + 1]
                if os.write(self.writer, marker) != 1:
                    raise RuntimeError("short write")
                self.sent += 1
                self.trace.append("committed")
        finally:
            if thread is not None:
                thread.join(2)
                if thread.is_alive() or self.revoked != race:
                    raise RuntimeError("withdrawal incomplete")

    def receive(self):
        with self.lock:
            if self.sent != self.taken + 1:
                raise RuntimeError("expected one queued byte")
            # Inspect the byte first to demonstrate visibility even if acceptance fails.
            marker = os.read(self.reader, 1)
            if marker != MARKERS[self.index][self.taken:self.taken + 1]:
                raise RuntimeError("wrong marker")
            self.taken += 1
            self.trace.append("dequeued")
            self.require(self.stage == "bytes")
            if self.taken == 3:
                self.trace.append("accepted")
                self.index += 1
                self.stage = "request" if self.index < 3 else "final"
                self.taken = self.sent = 0

    def complete(self, role):
        for step in STEPS[:-1]:
            self.advance(role, step)
        for _ in range(3):
            self.send()
            self.receive()

    def finish(self):
        with self.lock:
            self.require(self.index == 3 and self.stage == "final")
            self.trace.append("checked")
            self.dead = True


def report():
    with Trial() as control:
        for role in ROLES:
            control.complete(role)
        control.finish()
    with Trial() as race:
        race.complete("agent")
        race.complete("donor")
        start = len(race.trace)
        for step in STEPS[:-1]:
            race.advance("chat", step)
        race.send(race="private")
        for action in (race.receive, race.send, race.finish):
            try:
                action()
            except Denied:
                continue
            raise RuntimeError("accepted after withdrawal")
        trace = race.trace[start:]
    requested = trace[trace.index("request_observed") + 1:]
    effective = trace[trace.index("effective") + 1:]
    return dict(control_reads=control.trace.count("accepted"), chat_trace=trace,
                writes_after_request=requested.count("committed"),
                writes_after_effective=effective.count("committed"),
                bytes_visible_after_effective=effective.count("dequeued"),
                reads_accepted_after_effective=effective.count("accepted"),
                synthetic_only=True, launch=False)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
