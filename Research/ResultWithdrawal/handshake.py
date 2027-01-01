"""Single-threaded synthetic schedules. No transport, secrets or live grants."""
from dataclasses import dataclass,field
import json

def need(condition):
    if not condition:
        raise ValueError('invalid transition')

@dataclass
class Lane:
    """Idealized trusted queue with exactly one byte and one cooperative endpoint."""
    queued: bytes=b''
    buffer: bytes=b''
    delivered: int=0
    used: int=0
    discarded: int=0
    visible_after_effect: int=0
    visible_after_ack: int=0

    def read(self,effective,acked):
        need(len(self.queued)==1 and not self.buffer and not self.delivered)
        self.buffer,self.queued=self.queued,b''
        self.delivered+=1
        self.visible_after_effect+=int(effective)
        self.visible_after_ack+=int(acked)

    def retire(self,use):
        need(len(self.buffer)==1)
        self.buffer=b''
        self.used+=int(use)
        self.discarded+=int(not use)

@dataclass
class Owner:
    """Authority and queue observations are independent of peer assertions."""
    trusted: bool=True
    lane: Lane=field(default_factory=Lane)
    epochs: list=field(default_factory=lambda:[7,19])
    pending: int|None=None
    effective: bool=False
    acknowledged: bool=False
    cancelled: bool=False
    hold: str|None=None
    ready: bytes=b''
    result: bytes=b''
    spent: bool=False
    emitted: int=0
    events: list=field(default_factory=list)

    def stop(self,reason):
        if self.hold is None:
            self.hold=reason
            self.events.append('held')

    def active(self):
        return (self.pending is None and not self.effective and not self.cancelled and
                self.epochs==[7,19] and self.hold is None)

    def prepare(self,bit):
        need(type(bit) is int and bit in (0,1))
        if not self.active() or self.spent:
            self.stop('replay_or_inactive')
            return
        self.spent=True
        self.result=(b'0',b'1')[bit]
        self.ready=b'R'  # Constant, carries no data or data-dependent digest.
        self.events.extend(['reserved','ready'])

    def request(self,scope):
        need(type(scope) is int and scope in (0,1) and self.pending is None)
        self.pending=scope
        self.events.append('requested')

    def invalidate(self):
        need(self.pending is not None and not self.effective)
        self.epochs[self.pending]+=1
        self.effective=True
        self.result=b''
        self.events.append('effective')

    def pull(self,*,race=None):
        # Locked transition in this model. A request can be posted inside it.
        if (not self.active() or self.ready!=b'R' or self.emitted or
                self.result not in (b'0',b'1')):
            self.stop('denied')
            return
        if self.trusted is not True:
            self.stop('untrusted_endpoint')
            return
        self.ready=b''
        self.events.append('checked_both')
        if race is not None:self.request(race)
        self.lane.queued,self.result=self.result,b''
        self.emitted=1
        self.events.append('committed')

    def receive(self):
        self.lane.read(self.effective,self.acknowledged)
        self.events.append('dequeued')

    def retire(self):
        use=self.active()
        self.lane.retire(use)
        self.events.append('used' if use else 'discarded')

    def cancel(self):
        self.cancelled=True
        self.result=b''
        self.events.append('cancelled')

    def acknowledge(self,*,observer=True):
        # A peer's claim of completion cannot substitute for the modeled observer.
        l=self.lane
        if (not self.effective or self.acknowledged or self.hold or self.result or
                observer is not True or self.trusted is not True or l.queued or l.buffer or
                self.emitted!=l.delivered or l.delivered!=l.used+l.discarded):
            self.stop('unaccounted_or_unverified')
            return
        self.acknowledged=True
        self.events.append('acknowledged')

    def report(self):
        l=self.lane
        def after(point):
            return int(point in self.events and 'committed' in self.events and
                       self.events.index(point)<self.events.index('committed'))
        return dict(events=self.events.copy(),emitted=self.emitted,queued=len(l.queued),
                    committed_after_request=after('requested'),committed_after_effect=after('effective'),
                    receiver_buffer=len(l.buffer),used=l.used,discarded=l.discarded,
                    visible_after_effect=l.visible_after_effect,visible_after_ack=l.visible_after_ack,
                    acknowledged=self.acknowledged,hold=self.hold)

def restart():
    # No authenticated durable ownership or observer continuity exists in this model.
    new=Owner(spent=True)
    new.stop('restart_without_continuity')
    return new

def scenario(name,scope,bit=1):
    need(name in SCHEDULES)
    o=Owner(trusted=name!='untrusted')
    o.prepare(bit)
    if name=='ready':
        o.request(scope)
        o.invalidate()
        o.acknowledge()
    elif name=='pending':
        o.request(scope)
        o.pull()
        o.invalidate()
    elif name=='untrusted':
        o.pull()
    else:
        o.pull(race=scope if name=='racing' else None)
        if name in ('buffered','used','copy'):o.receive()
        # The copy counterexample violates the assumption about the trusted consumer.
        hidden=o.lane.buffer if name=='copy' else b''
        if name=='used':o.retire()
        if name=='control':
            o.receive()
            o.retire()
        elif name=='cancel':
            o.cancel()
            o.receive()
            o.retire()
        else:
            if name!='racing':o.request(scope)
            o.invalidate()
            if name=='stalled':
                o.acknowledge()
            elif name=='false_receipt':
                # Cooperative log says done, but actual modeled queue is nonempty.
                o.events.append('peer_claimed_done')
                o.acknowledge()
            elif name=='restart':
                o.stop(restart().hold)
            else:
                if o.lane.queued:o.receive()
                if o.lane.buffer:o.retire()
                o.acknowledge(observer=name!='lost_observer')
        if name=='copy':
            need(o.acknowledged and len(hidden)==1)
            return dict(o.report(),untracked_copy_visible_after_ack=len(hidden),
                        trust_assumption_broken=True)
    return o.report()

SCHEDULES=('control','ready','pending','racing','buffered','queued','used','stalled',
           'false_receipt','lost_observer','cancel','untrusted','restart','copy')

def evidence():
    reports={}
    for name in SCHEDULES:
        report=scenario(name,0,0)
        for scope in (0,1):
            for bit in (0,1):
                need(scenario(name,scope,bit)==report)
        need(report['committed_after_effect']==0)
        if report['acknowledged']:
            need(report['queued']==report['receiver_buffer']==0 and
                 report['emitted']==report['used']+report['discarded'])
        reports[name]=report
    return dict(synthetic=True,live_authority=False,scope_count=2,bit_count=2,schedules=reports)

if __name__=='__main__':print(json.dumps(evidence(),indent=2,sort_keys=True))
