"""Single-owner CPU reference for immutable KV reuse. Synthetic weights only."""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

from policy import Checkpoint, Pool, public_ids

ROW = Struct("<II")


def project(token, position):
    if type(token) is not int or not 0 <= token < 2**32:
        raise ValueError("token")
    return (token * 17 + position) % 257, (token * 31 + position * 7) % 251


def seal(key, prompt, allowed):
    ids = public_ids(key, prompt, allowed)
    payload = b"".join(ROW.pack(*project(t, i)) for i, t in enumerate(ids))
    return Checkpoint(key, ids, sha256(payload).hexdigest(), len(payload)), payload


@dataclass(frozen=True)
class Result:
    predictions: tuple
    active_digest: str
    reused: int
    reservation: int
    cancelled: bool


class Reader(Pool):
    def restore(self, trusted, key, prompt, allowed, payload):
        if len(payload) != len(trusted.ids)*ROW.size:
            raise ValueError("invalid geometry")
        super().restore(trusted, key, prompt, allowed, payload)

    def generate(self, key, prompt, allowed, count, on_token=lambda _: True):
        if type(count) is not int or count <= 0:
            raise ValueError("count")
        donor, hit = self._select(key, prompt, allowed)
        # The final prediction is emitted, never fed back into the model.
        reservation = (len(prompt) - hit + count - 1)*ROW.size
        ticket, _ = self._acquire(donor, hit, reservation)
        try:
            backing = self.entries[donor] if donor else b""
            with memoryview(backing)[:hit*ROW.size] as prefix:
                del backing
                return self._decode(key, prefix, prompt, count, reservation, on_token)
        finally:
            self.retire(ticket)

    def _decode(self, key, prefix, prompt, count, reservation, on_token):
        tail = bytearray(reservation)
        hit = len(prefix)//ROW.size
        for i in range(hit, len(prompt)):
            ROW.pack_into(tail, (i-hit)*ROW.size, *project(prompt[i], i))
        used = (len(prompt)-hit)*ROW.size
        predictions = []
        token = prompt[-1]
        for step in range(count):
            # Positive linear attention kernel 1 + query * key. Read only active rows.
            query = token % 13
            num = den = 0
            for bank in (prefix, memoryview(tail)[:used]):
                for k, v in ROW.iter_unpack(bank):
                    weight = 1 + query*k
                    num += weight*v
                    den += weight
            token = (num*257//den) % 251
            predictions.append(token)
            if on_token(token) is not True or key in self.revoked:
                return Result(tuple(predictions), "", hit, reservation, True)
            if step+1 < count:
                ROW.pack_into(tail, used, *project(token, len(prompt)+step))
                used += ROW.size
        digest = sha256(prefix)
        digest.update(tail)
        return Result(tuple(predictions), digest.hexdigest(), hit, reservation, False)


def background_ok(reference, actual, control_ns, loaded_ns, expected):
    return (all(type(t) is int and t > 0 for t in (control_ns, loaded_ns))
            and not reference.cancelled and not actual.cancelled
            and bool(expected) and reference.predictions == actual.predictions == expected
            and reference.active_digest == actual.active_digest
            and loaded_ns*10 <= control_ns*11)
