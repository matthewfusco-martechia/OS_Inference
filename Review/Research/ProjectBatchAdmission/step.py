"""Metadata-only decision for ONE unqueued two-agent prediction. No device API."""
from dataclasses import dataclass

PAGE = 16384
MIB = 1 << 20
LIMIT = 2560*MIB
MAX = (1<<64)-1
PROFILES = {
    # length, balanced width, public match, public capacity, row bytes
    "8k-g64": (8192,2048,6144,6144,46080),
    "32k-g64": (32704,2044,30660,30720,46080),
    "8k-k32": (8192,2048,6144,6144,48640),
    "32k-k32": (32704,2044,30660,30720,48640),
}
# Each agent needs its own parameters, token feedback and result rings.
# Three logical slots, with only one outstanding prediction per agent.
CONTROL_BYTES = 2*3*PAGE
A, B, CHAT = 0, 1, 2


def need(ok, why):
    if not ok:
        raise ValueError(why)


def natural(n):
    return type(n) is int and 0 <= n <= MAX


def tag(n):
    return natural(n) and n > 0


def charge(profile, *, old=2, chat=False, shared=True, retiring=0, ceiling=LIMIT):
    """KV only. One old public map, separately funded new writers, no release credit."""
    need(profile in PROFILES and natural(old) and old<=2 and type(chat) is bool
         and type(shared) is bool and natural(retiring) and tag(ceiling) and ceiling<=LIMIT,
         "unbounded shape")
    n,_,public,mapped,row=PROFILES[profile]
    if not shared:
        public=mapped=0
    capacity=(n-public+64+511)//512*512
    committed=(mapped + old*capacity + 512*chat)*row
    candidates=2*capacity*row
    reserve=2560*row
    held=committed+retiring
    protected=held+candidates+reserve
    # Assume one extra page per private plane, even on the next chat.
    # Keep this sensitivity separate from the reader's registered pitch bill.
    slack=(old+2+int(chat)+1)*240*PAGE
    bound=protected+slack
    # Servicing this short ticket spends the reserve. Before another step,
    # protect an entire future chat again without assuming any retirement.
    renewed=bound+512*row+240*PAGE
    need(natural(renewed+CONTROL_BYTES),"overflow")
    return dict(allocated_rows=capacity,public_rows=public,mapped_rows=mapped,row_bytes=row,
                committed=committed,unreleased=retiring,held=held,candidates=candidates,
                protected_chat=reserve,kv_peak=protected,short_chat_kv=held+candidates+512*row,
                slack_case=bound,kv_only_fits=protected<=ceiling,slack_case_fits=bound<=ceiling,
                after_chat_with_reserve=protected+512*row,renewal_slack_case=renewed,
                renewal_fits=renewed<=ceiling,pending_payload=8,control_storage=CONTROL_BYTES,
                known_plus_controls=bound+CONTROL_BYTES,process_bound=None,
                dispatch_allowed=False)


@dataclass(frozen=True)
class Scope:
    reader: int
    owner: int
    project: int
    model: int
    revision: int
    epoch: int
    profile: str


@dataclass(frozen=True)
class Lane:
    scope: Scope
    slot: int
    grant: int
    attempt: int
    prefix: int
    matched: int
    pitch: int
    emitted: int
    active_private: int
    planes: tuple       # 240 independent owner IDs, not descriptor addresses
    rings: tuple        # three owners for this lane
    stopped: bool = False
    exclusive: bool = True


@dataclass(frozen=True)
class Prior:
    scope: Scope
    slot: int
    grant: int
    attempt: int
    pitch: int
    planes: tuple


@dataclass(frozen=True)
class Pair:
    scope: Scope
    command: int
    ledger: int
    prefix: int         # immutable mapping ID
    width: int
    mapped: int
    lanes: tuple
    held: tuple         # committed A and B, then optional old 512-row chat
    retired: tuple = () # outstanding (backing ID, byte debit) pairs
    sealed: bool = True
    depth: int = 1
    ceiling: int = LIMIT


@dataclass(frozen=True)
class Ticket:
    scope: Scope
    slot: int
    grant: int
    attempt: int
    planes: tuple       # separate 512-row private chat bank


def valid_scope(k):
    return type(k) is Scope and all(tag(x) for x in (k.reader,k.owner,k.project,k.model,k.revision,k.epoch)) \
        and k.profile in PROFILES


def distinct(values):
    return type(values) is tuple and all(map(tag,values)) and len(set(values))==len(values)


def inspect(f):
    need(type(f) is Pair and valid_scope(f.scope) and tag(f.command) and tag(f.ledger)
         and f.sealed is True and tag(f.depth) and f.depth==1,"unsealed or speculative")
    n,width,public,mapped,_=PROFILES[f.scope.profile]
    need(tag(f.width) and tag(f.mapped) and f.width==width and f.mapped==mapped and
         type(f.lanes) is tuple and len(f.lanes)==2 and type(f.held) is tuple and
         len(f.held) in (2,3) and type(f.retired) is tuple,
         "mapping or retained geometry")
    outstanding=0
    ids=(f.prefix,)
    for slot,old in enumerate(f.held):
        need(type(old) is Prior and valid_scope(old.scope) and old.scope==f.scope and
             natural(old.slot) and old.slot==slot and tag(old.grant) and tag(old.attempt) and
             tag(old.pitch) and old.pitch==(512 if slot==CHAT else 2560) and
             type(old.planes) is tuple and len(old.planes)==240, "bad retained branch")
        ids+=old.planes
    for entry in f.retired:
        need(type(entry) is tuple and len(entry)==2 and tag(entry[1]),"unsettled")
        ids+=(entry[0],)
        outstanding+=entry[1]
    q=charge(f.scope.profile,chat=len(f.held)==3,retiring=outstanding,ceiling=f.ceiling)
    for slot,t in enumerate(f.lanes):
        need(type(t) is Lane and valid_scope(t.scope) and t.scope==f.scope and
             natural(t.slot) and t.slot==slot and tag(t.grant) and tag(t.attempt) and
             tag(t.prefix) and t.prefix==f.prefix and tag(t.matched) and t.matched==public and
             tag(t.pitch) and t.pitch==q["allocated_rows"] and t.exclusive is True and
             t.stopped is False and tag(t.emitted) and t.emitted<64 and
             natural(t.active_private) and t.active_private==n-public+t.emitted-1 and
             t.active_private<t.pitch and type(t.planes) is tuple and len(t.planes)==240 and
             type(t.rings) is tuple and len(t.rings)==3,"unverified private position")
        ids+=t.planes+t.rings
    a,b=f.lanes
    need(a.emitted==b.emitted and distinct(tuple(x.grant for x in f.held+f.lanes)) and
         distinct(tuple(x.attempt for x in f.held+f.lanes)) and distinct(ids),
         "incompatible cursors or shared writable backing")
    return q,ids


class Step:
    """One deterministic dry transition, never an execution handle.

    The host supplies immutable identities captured under its own serial actor.
    Model delivery as an atomic per-slot acceptance point, not an outgoing call.
    """
    def __init__(self,frame):
        self.frame=frame
        self.bill,self.ids=inspect(frame)
        self.next="encode"
        if frame.scope.profile not in ("8k-g64","32k-k32"):
            self.next="quality_hold" if frame.scope.profile=="32k-g64" else "unsupported"
        elif not self.bill["slack_case_fits"]:
            self.next="defer"
        self.aborted=set()
        self.ticket=None
        self.ticket_status="none"
        self.submitted=self.drained=False
        self.unqueued_discarded=False
        self.fence=None
        self.delivered=[0,0]
        self.terminal=[False,False]
        self.trace=[]

    def cancel(self,slot,receipt):
        """Cancellation and grant revocation have the same irrevocable local effect."""
        if not natural(slot) or slot>1 or self.next not in self._open:
            return False
        if self.frame.lanes[slot] is not receipt or slot in self.aborted:
            return False
        self.aborted.add(slot)
        return True

    _open=("encode","submit","discard","drain","deliver_a","deliver_b","close","chat")

    def offer(self,t):
        if self.next not in self._open or self.ticket is not None:
            return "deferred"
        if not (type(t) is Ticket and valid_scope(t.scope) and t.scope==self.frame.scope and
                natural(t.slot) and t.slot==CHAT and tag(t.grant) and tag(t.attempt) and
                all(l.grant!=t.grant and l.attempt!=t.attempt for l in self.frame.lanes+self.frame.held) and
                type(t.planes) is tuple and len(t.planes)==240 and distinct(self.ids+t.planes)):
            return "denied"
        self.ticket=t
        self.ticket_status="pending"
        self.resume=self.next
        if self.next=="submit":
            self.next="discard"
        elif self.next not in ("drain","discard"):
            self.next="chat"
        return "queued"

    def visit(self,point,current,*,fence=None,status=None,ticket=None):
        """A stale observation poisons the attempt. No side can be retried here."""
        need(self.next in self._open,"closed")
        try:
            need(point==self.next,"unexpected boundary")
            inspect(current)
            need(current==self.frame,"authority or backing changed")
            need(point=="drain" or fence is None,"early receipt")
            need(point=="chat" or ticket is None,"wrong ticket")
            self.trace.append(point)
            if point in ("encode","submit"):
                need(status is None,"early output")
                if self.aborted:
                    self.next="serial" if point=="encode" else "discard"
                elif point=="encode":
                    self.next="submit"
                else:
                    self.submitted=True
                    # Local identity models the trusted backend receipt. It is
                    # unique even for an independently replayed identical fixture.
                    self.fence=(current.command,current.ledger,
                        tuple((l.attempt,l.emitted+1,l.rings[2]) for l in current.lanes))
                    self.next="drain"
            elif point=="discard":
                need(status=="never_enqueued" and not self.submitted,"uncertain command")
                self.unqueued_discarded=True
                self.next="chat" if self.ticket_status=="pending" else "serial"
            elif point=="drain":
                need(fence is self.fence and self.submitted and status=="complete","unconfirmed drain")
                self.drained=True
                self.resume="deliver_a"
                self.next="chat" if self.ticket_status=="pending" else self.resume
            elif point=="chat":
                need(not self.submitted or self.drained,"active ring")
                need(ticket is self.ticket and status in ("served","cancelled","denied"),
                     "missing foreground disposition")
                self.ticket_status=status
                # Never issue a batch after an early veto. Surviving agents
                # need an independently revalidated serial continuation.
                self.next=self.resume if self.submitted else "serial"
            elif point in ("deliver_a","deliver_b"):
                slot=int(point=="deliver_b")
                if slot in self.aborted:
                    need(status=="suppress","delivery after cancellation")
                else:
                    need(status in ("accepted","stop","refused"),"missing result")
                    if status=="refused":
                        self.aborted.add(slot)
                    else:
                        self.delivered[slot]=1
                        self.terminal[slot]=status=="stop" or self.frame.lanes[slot].emitted==63
                self.next="deliver_b" if slot==0 else "close"
            else:
                need(status is None,"late output")
                self.next="done"
        except (ValueError,TypeError,AttributeError):
            self.next="quarantine"
            raise

    def result(self):
        def disposition(i):
            if self.next=="quarantine": return "quarantine"
            if self.submitted and not self.drained: return "hold_until_drain"
            if i in self.aborted: return "discard_private"
            if self.next=="serial": return "serial_at_original_cursor"
            if self.next!="done": return "hold"
            if self.terminal[i]: return "audit_final"
            if self.ticket and not self.bill["renewal_fits"]: return "defer_next"
            return "revalidate_next"
        return dict(state=self.next,submitted=self.submitted,drained=self.drained,
                    unqueued_discarded=self.unqueued_discarded,
                    drain_owed=self.submitted and not self.drained,
                    ticket=self.ticket_status,delivered=tuple(self.delivered),
                    emitted=tuple(t.emitted+d for t,d in zip(self.frame.lanes,self.delivered)),
                    delivered_cursor=tuple(t.active_private+d for t,d in zip(self.frame.lanes,self.delivered)),
                    written_private=(None if self.submitted and not self.drained else
                                     tuple(t.active_private+int(self.drained) for t in self.frame.lanes)),
                    disposition=tuple(disposition(i) for i in (0,1)),
                    released_bytes=0,published_histories=0,dispatch_allowed=False)
