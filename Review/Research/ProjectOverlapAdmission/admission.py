"""Disabled two-step host sketch. Exact owner references are model inputs, never credentials."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def pin(path, digest):
    if path.resolve(strict=True) != path or path.stat().st_size > 2**20:
        raise ValueError("bad source path")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("unreviewed " + path.name)
    return raw


step = HERE.parent/"ProjectBatchAdmission/step.py"
pin(step,"06d0f322977d4d6d3da102d88b8eab9063c4bd8c372e5d566f4582dc6e33e52e")
B = runpy.run_path(str(step))
need, nat, tag = (B[k] for k in ("need","natural","tag"))
MIB, LIMIT, PAGE = (B[k] for k in ("MIB","LIMIT","PAGE"))
PROCESS = 12 << 30
PAGES = 240*PAGE
LANE = 11_550_720   # includes three control allocations and their four-byte result
TARGET = 24


def total(*args):
    need(all(map(nat,args)) and nat(sum(args)), "invalid or overflowing debit")
    return sum(args)


@dataclass(frozen=True)
class Other:
    """Hypothetical DISJOINT upper bounds. Neither input is a historical process peak."""
    nonkv: int  # model, serial engine, host overhead, prefill, tickets, other commitments
    gap: int    # additional bounded growth between checks
    limit: int = PROCESS


@dataclass(frozen=True)
class Bill:
    nominal: int
    kv: int
    reserved_rows: int
    scratch: int
    host_payload: int
    process: object
    reason: str
    dispatch: bool = False


def quote(nominal, slack, ceiling, writers, n, other):
    """Count every issued lane until independent settlement, including discarded work."""
    need(tag(ceiling) and ceiling<=LIMIT and nat(writers) and writers<=10
         and type(n) is int and n in (8192,32704), "unsupported envelope")
    kv = total(nominal,slack)
    scratch = writers*LANE
    # Distinct Controller::ids and Controller::pending. GPU token and result
    # rings are already included in LANE. No rounding claim about C++ metadata.
    host = writers*(4*n+4)
    process = None
    if other is not None:
        need(type(other) is Other and tag(other.nonkv) and tag(other.gap) and
             tag(other.limit) and other.limit<=PROCESS,"missing disjoint bound")
        process = total(kv,scratch,host,other.nonkv,other.gap)
    reason = ("kv" if kv>ceiling else "unknown" if other is None else
              "process" if process>=other.limit else "simulated_fit")
    return Bill(nominal,kv,2560,scratch,host,process,reason)


@dataclass(frozen=True,eq=False)
class Result:
    slot: int
    ordinal: int
    lane: object
    planes: tuple
    generation: int
    absolute_append: int
    private_append: int
    pending_owner: object


@dataclass(frozen=True,eq=False)
class Decision:
    action: str
    slots: tuple = ()
    moved: tuple = ()
    bill: object = None


@dataclass(frozen=True,eq=False)
class Command:
    issue: int
    jobs: tuple
    held: tuple # original retained slots, never replaced in this challenge


class Window:
    """Serialized synthetic actor. Starts after two independent 22-token preparations.

    Every call must be made under the same external authority transaction.
    All physical returns remain charged. Never call out to a receiver here.
    """
    def __init__(self, frame, other=None):
        base, ids = B["inspect"](frame)
        need(frame.lanes[0].emitted==22, "wrong cursor")
        self.f, self.other, self.ids = frame,other,ids
        self.profile = frame.scope.profile
        self.n = B["PROFILES"][self.profile][0]
        self.row = base["row_bytes"]
        self.nominal = base["kv_peak"]
        self.slack = base["slack_case"]-self.nominal
        self.issued = self.widths = 0
        self.intent = self.command = self.ticket = None
        self.sent = self.quarantined = self.chat_used = False
        self.pending = {}
        self.bypassed = set()
        self.closed = set()
        self.cancelled = set()
        self.at = [22,22]
        self.received = []
        self.owned = {}
        self.movable = set()
        self.transferred = set()
        self.trials = []
        self.bill()  # validate even if shape or quality blocks execution

    def bill(self, lanes=0, copies=0):
        need(nat(lanes) and lanes<=2 and nat(copies) and copies<=lanes, "proposal width")
        return quote(total(self.nominal,copies*2560*self.row),self.slack,self.f.ceiling,
                     self.widths+lanes,self.n,self.other)

    def _require(self, ok, why):
        if not ok:
            self.quarantined = True
            self.intent = None
            raise ValueError(why)

    def _current(self, current):
        # The immutable snapshot and all grants must still be owned. A new
        # authorization snapshot requires another independent host decision.
        self._require(not self.quarantined and current is self.f, "unrecognized snapshot")

    def _decision(self, action, slots=(), moved=(), bill=None):
        self.intent = Decision(action,slots,moved,bill)
        return self.intent

    def plan(self, current):
        self._current(current)
        self.trials = []
        if self.command:
            return self._decision("drain" if self.sent else "resolve_encoding")
        if self.ticket:
            return self._decision("foreground")
        if self.profile not in ("8k-g64","32k-k32"):
            return self._decision("early_stop_hold" if self.profile=="32k-g64" else "no_profile")
        if self.issued>=5:  # four successful single steps plus one never-enqueued veto
            return self._decision("end_window")
        ready = [s for s in (0,1) if s not in self.closed and s not in self.pending
                 and self.at[s]<TARGET]
        # One independent single step may bypass an outstanding acknowledgment.
        if self.bypassed.intersection(self.pending.values()):
            return self._decision("wait_receiver")
        if not ready:
            return self._decision("wait_receiver" if self.pending else
                                  "cancelled" if self.cancelled else
                                  "stopped" if self.closed else "complete")
        ready.sort(key=lambda s:(self.at[s],s))
        first = ready[0]
        choices = [(first,)]
        if len(ready)==2 and self.at[0]==self.at[1]:
            choices.insert(0,(0,1))
        for slots in choices:
            moved = tuple(s for s in slots if s in self.movable)
            b = self.bill(len(slots),len(slots)-len(moved))
            self.trials.append(b)
            if b.reason=="simulated_fit":
                return self._decision("pair" if len(slots)==2 else "single", slots,moved,b)
        return self._decision("defer",bill=self.trials[-1])

    def encode(self, decision, current):
        self._current(current)
        self._require(decision is self.intent and decision is not None and
                      decision.action in ("single","pair") and self.command is None
                      and not self.ticket, "stale intent")
        self.intent = None
        self.issued += 1
        self.widths += len(decision.slots)
        self.nominal = decision.bill.nominal
        jobs=[]
        for slot in decision.slots:
            # Only a previously accepted anonymous writer can move. Never
            # overwrite a committed branch or an immutable prepared snapshot.
            if slot in decision.moved:
                planes=self.owned[slot].planes
                self.movable.remove(slot)
            else:
                planes=tuple(object() for _ in range(240))
            lane=self.f.lanes[slot]
            absolute=self.n+self.at[slot]-1
            private=absolute-lane.matched
            self._require(private==lane.active_private+self.at[slot]-22 and
                          0<=private<lane.pitch,"unverified cursor")
            jobs.append(Result(slot,self.at[slot]+1,lane,planes,self.issued,
                               absolute,private,object()))
        self.command = Command(self.issued,tuple(jobs),self.f.held)
        return self.command

    def submit(self, cmd, current):
        self._current(current)
        self._require(cmd is not None and cmd is self.command and not self.sent, "wrong submission")
        if self.ticket or any(r.slot in self.closed for r in cmd.jobs):
            return "discard_required"
        self.sent = True
        self.bypassed.update(self.pending.values())
        return "drain_required"

    def discard(self, cmd, never_enqueued):
        self._require(cmd is self.command and cmd is not None and not self.sent and
                      never_enqueued is True, "uncertain discard")
        self.command = None
        # Debit stays live. A moved private bank remains readable at its
        # original cursor. No renewed exclusive-write right is inferred.

    def drain(self, cmd, *, completed, returned):
        # Even a revoked / quarantined command owes its original drain.
        self._require(self.sent and cmd is self.command and completed is True and
                      nat(returned) and returned==240*(1+len(cmd.jobs)), "missing drain")
        self.command = None
        self.sent = False
        if not self.quarantined:
            for r in cmd.jobs:
                if r.slot not in self.closed:
                    self.pending[r.slot] = r
        return tuple(r for r in cmd.jobs if self.pending.get(r.slot) is r)

    def cancel(self,lane):
        if not any(x is lane for x in self.f.lanes) or lane.slot in self.closed:
            return False
        self.intent = None
        self.closed.add(lane.slot)
        self.cancelled.add(lane.slot)
        self.pending.pop(lane.slot,None)
        self.movable.discard(lane.slot)
        return True

    def invalidate(self):
        """Call on lost authority, owner uncertainty, expired bounds or pressure change."""
        self.quarantined=True
        self.intent=None

    def accept(self, result, current, *, outcome="accepted"):
        """Atomic local acceptance. No user callback, retry, credit or publication."""
        self._current(current)
        self._require(self.command is None and not self.ticket and type(result) is Result
                      and self.pending.get(result.slot) is result
                      and result.lane is self.f.lanes[result.slot] and result.slot not in self.closed
                      and self.at[result.slot]+1==result.ordinal
                      and outcome in ("accepted","refused","stop"), "unavailable result")
        self.intent = None
        if outcome=="refused":
            self.cancel(result.lane)
            return
        del self.pending[result.slot]
        self.at[result.slot] = result.ordinal
        self.owned[result.slot] = result
        self.received.append((result.slot,result.ordinal))
        if outcome=="stop":
            self.closed.add(result.slot)

    def handoff(self, result, grant, current, *, aliases, exclusive, live):
        """Hypothetical attestation from the sole allocator owner, never an MLX alias."""
        self._current(current)
        self._require(self.command is None and type(result) is Result and
                      result is self.owned.get(result.slot) and result.slot not in self.pending
                      and result.slot not in self.closed and result.slot not in self.movable and
                      result not in self.transferred and result.lane is grant and grant is self.f.lanes[result.slot] and
                      result.ordinal==23 and nat(aliases) and aliases==0 and exclusive is True
                      and live is True, "invalid ownership transfer")
        self.intent = None
        self.movable.add(result.slot)
        self.transferred.add(result)

    def offer(self,ticket):
        if self.chat_used or self.ticket or self.quarantined:
            return "deferred"
        if not (type(ticket) is B["Ticket"] and B["valid_scope"](ticket.scope) and
                ticket.scope==self.f.scope and nat(ticket.slot) and ticket.slot==2 and
                tag(ticket.grant) and tag(ticket.attempt) and
                all(ticket.grant!=l.grant and ticket.attempt!=l.attempt for l in self.f.held+self.f.lanes)
                and type(ticket.planes) is tuple and len(ticket.planes)==240
                and B["distinct"](self.ids+ticket.planes)):
            return "denied"
        self.intent = None
        self.ticket = ticket
        return "queued"

    def foreground(self, ticket, current, outcome):
        self._current(current)
        self._require(self.command is None and ticket is not None and ticket is self.ticket and
                      outcome in ("served","cancelled","denied"),"wrong foreground receipt")
        # The short 512-row ticket fits the protected 2,560-row amount, including
        # one extra page per plane. Replenish before any new background issue.
        b=self.bill()
        if outcome!="denied":
            self._require(b.reason=="simulated_fit", "unfunded foreground")
            self.nominal=total(self.nominal,512*self.row)
            self.slack=total(self.slack,PAGES)
        self.ticket=None
        self.chat_used=True
        self.intent=None
        return self.bill()

    def status(self):
        return dict(sent=self.sent,drain_owed=self.sent,quarantined=self.quarantined,
                    cursors=list(self.at),pending=sorted(self.pending),closed=sorted(self.closed),
                    ticket_owed=self.ticket is not None, cancelled=sorted(self.cancelled),
                    issued=self.issued,accepted=[list(x) for x in self.received],credited_bytes=0,
                    dispatch_allowed=False,published=False)
