"""Single-owner offline policy. All authority and byte bounds come from the host."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Binding:
    scope: str
    generation: int
    model: str
    tokenizer: str
    writer: str
    width: int

    def __post_init__(self):
        if (not all(type(x) is str and x for x in
                    (self.scope, self.model, self.tokenizer, self.writer))
                or type(self.generation) is not int or self.generation < 0
                or type(self.width) is not int or self.width <= 0):
            raise ValueError("binding")


@dataclass(frozen=True)
class Checkpoint:
    key: Binding
    ids: tuple
    state_digest: str
    backing: int


def public_ids(key, prompt, allowed):
    if (type(prompt) is not tuple or type(allowed) is not int
            or not 0 <= allowed <= len(prompt) or not prompt):
        raise ValueError("invalid grant")
    n = min(allowed, len(prompt) - 1) // key.width * key.width
    ids = prompt[:n]
    if any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
        raise ValueError("token")
    return ids


class Pool:
    def __init__(self, budget, protected):
        if type(budget) is not int or type(protected) is not int or not 0 < protected < budget:
            raise ValueError("budget")
        self.limit = budget - protected
        self.entries = OrderedDict()
        self.leases = {}
        self.revoked = set()

    @property
    def charged(self):
        return sum(c.backing for c in self.entries) + sum(
            charge for _, charge in self.leases.values())

    def _admit(self, charge, keep=None):
        if type(charge) is not int or charge <= 0:
            raise ValueError("charge")
        pinned = {c for c, _ in self.leases.values()}
        needed = self.charged + charge - self.limit
        victims = []
        for c in self.entries:
            if needed <= 0:
                break
            if c != keep and c not in pinned:
                victims.append(c)
                needed -= c.backing
        if needed > 0:
            raise MemoryError("defer")
        for c in victims:
            del self.entries[c]

    def restore(self, trusted, key, prompt, allowed, payload):
        # trusted is separately authenticated metadata. Never trust archive headers.
        if (key in self.revoked or trusted.key != key or not trusted.ids
                or public_ids(key, prompt, allowed) != trusted.ids
                or type(payload) is not bytes or not payload
                or sha256(payload).hexdigest() != trusted.state_digest
                or trusted.backing < len(payload)):
            raise ValueError("invalid restore")
        if trusted not in self.entries:
            self._admit(trusted.backing)
            self.entries[trusted] = payload

    def _select(self, key, prompt, allowed):
        if key in self.revoked:
            raise ValueError("revoked")
        ids = public_ids(key, prompt, allowed)
        donor, hit = None, 0
        for c in reversed(self.entries):
            if c.key != key:
                continue
            n = 0
            for a, b in zip(c.ids, ids):
                if a != b:
                    break
                n += 1
            n = n // key.width * key.width
            if n > hit:
                donor, hit = c, n
        return donor, hit

    def begin(self, key, prompt, allowed, private_bytes):
        donor, hit = self._select(key, prompt, allowed)
        return self._acquire(donor, hit, private_bytes)

    def _acquire(self, donor, hit, private_bytes):
        self._admit(private_bytes, donor)
        if donor:
            self.entries.move_to_end(donor)
        ticket = object()
        self.leases[ticket] = (donor, private_bytes)
        return ticket, hit

    def retire(self, ticket):
        # Same path for cancellation and success, only after device quiescence.
        del self.leases[ticket]
        self._purge()

    def revoke(self, key):
        self.revoked.add(key)
        self._purge()

    def _purge(self):
        pinned = {c for c, _ in self.leases.values()}
        for c in list(self.entries):
            if c.key in self.revoked and c not in pinned:
                del self.entries[c]
