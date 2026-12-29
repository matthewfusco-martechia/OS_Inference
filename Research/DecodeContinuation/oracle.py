"""Synthetic execution oracle. No time model, native callback or dispatch."""
from hashlib import shake_128
from dataclasses import dataclass
from struct import pack

HIDDEN = 10240
PITCH = 2560
PREFIX = 30660
N = 32704
ROW = 46080
SLOTS = 240


def need(ok):
    if not ok:
        raise ValueError("invalid owner, grant, position or transaction")


def synthetic(label, size):
    return shake_128(label).digest(size)


def stride(j):
    return 4 if j%3 else 64


def span(j):
    return 8*stride(j)*(PITCH if j<SLOTS else 30720)


def geometry():
    # Disjoint synthetic ranges only. No large backing allocation.
    p=1<<36
    table=[]
    for j in range(2*SLOTS):
        table.append((p,span(j)))
        p+=span(j)
    return tuple(table+[(p,HIDDEN),(p+HIDDEN,HIDDEN)])


def ranges(table):
    need(len(table)==482)
    prev=0
    for pointer,n in sorted(table):
        need(pointer>0 and prev<=pointer)
        need(pointer+n<1<<64)
        prev=pointer+n
    need(all(n==(span(j) if j<480 else HIDDEN) for j,(_,n) in enumerate(table)))


@dataclass(frozen=True)
class Owner:
    device: int=9
    epoch: int=83
    slot: int=0
    ordinal: int=8
    seed: int=1337
    planes: tuple=geometry()

    @property
    def position(self):
        return N+self.ordinal-1


class Work:
    """One private draft position. No earlier or later row is ever writable."""
    def __init__(self,owner):
        need(1<=owner.ordinal<=63 and owner.slot in (0,1))
        ranges(owner.planes)
        self.owner=owner
        self.rows={}
        self.steps=[]
        self.ring=0
        self.id=None
        self.embedding()

    def embedding(self):
        self.x=synthetic(pack("<II",self.owner.seed,self.owner.position),HIDDEN)
        self.xn=synthetic(b"n"+self.x,HIDDEN)

    def address(self,j,h):
        offset=self.owner.position-PREFIX
        base,n=self.owner.planes[j]
        a=(h*PITCH+offset)*stride(j)
        need(0<=offset<PITCH and 0<=h<8 and 0<=j<SLOTS and 0<=a<=n-stride(j))
        return base+a

    def layers(self,start,through):
        need(self.ring==0 and self.id is None and 0<=start<through<=40)
        self.ring=1
        for i in range(start,through):
            # Both points of the previous residual independently feed this step.
            row=synthetic(bytes([i])+self.xn,1152)
            p=0
            for j in range(i*6,i*6+6):
                for h in range(8):
                    self.rows[self.address(j,h)]=row[p:p+stride(j)]
                    p+=stride(j)
            need(p==1152)
            self.x=synthetic(row+self.x,HIDDEN)
            self.xn=synthetic(self.x+bytes([i+1]),HIDDEN)
            self.steps.append(i+1)
        if through==40:
            self.id=int.from_bytes(self.xn[:4],"little")%151936
        self.ring=0

    def snapshot(self,k):
        return b"".join(self.rows[self.address(j,h)] for j in range(k*6) for h in range(8))

    def result(self):
        need(not self.ring and self.id is not None)
        return self.id,self.snapshot(40)


class Cut:
    """One synchronous frame. Raising retires it, never permits replay."""
    def __init__(self,trial):
        need(not trial.ring and trial.id is None and len(trial.steps) in (10,20,30))
        self.owner=trial.owner
        self.through=len(trial.steps)
        self.stored=trial.x,trial.xn,trial.snapshot(self.through)
        self.byte_count=sum(map(len,self.stored))
        need(self.byte_count==20480+1152*self.through)
        self.chat=None

    def foreground(self,trial,child=4,alias=False):
        try:
            need(self.stored and not trial.ring and self.chat is None and self.owner==trial.owner)
            need(not alias and 0<=child<=64)
            self.chat=child
            # Clobber all scratch available to the nested private decoder.
            trial.x=trial.xn=bytes(HIDDEN)
        except BaseException:
            self.stored=None
            raise

    def take(self,trial,owner,authorized=True):
        saved,self.stored=self.stored,None
        need(saved and self.chat is not None and not trial.ring and authorized and
             self.owner==owner==trial.owner and trial.id is None)
        x,xn,original=saved
        need(trial.snapshot(self.through)==original)
        trial.x,trial.xn=x,xn
        return self.through


def one(owner,arm,arrive,*,fault=None):
    """Observe the serial lane at a named boundary, never assign invented times."""
    need(arm in ("full","quarters","retained"))
    work=Work(owner)
    history=[("issued",owner.slot)]
    queued=[owner.slot^1]
    end=0
    cut=None
    for stop in ((40,) if arm=="full" else (10,20,30,40)):
        if arrive==("before",stop):
            break
        work.layers(end,stop)
        end=stop
        if arrive in (("during",stop),("after",stop)):
            break
    if fault in ("cancel-parent","revoke-parent","command-error"):
        return dict(committed=False,history=history,queued=queued,chat=None)
    if end and end<40 and arm=="retained":
        cut=Cut(work)
    if end==40:
        history.append(("emitted",work.id))
    history.append(("drained",end))
    if fault=="decline":
        return dict(committed=False,history=history,queued=queued,chat=None)
    claimed=0 if fault=="deny-chat" else 4 if fault=="cancel-chat" else 7
    if cut:
        cut.foreground(work,claimed)
    history.append(("chat",claimed))
    chat=claimed==7
    auth=fault!="revoke-resume"
    if not auth:
        if cut:
            try: cut.take(work,owner,False)
            except ValueError: need(not cut.stored)
            else: raise AssertionError("used a revoked continuation")
        return dict(committed=False,history=history,queued=queued,chat=chat)
    if end<40:
        start=cut.take(work,owner,auth) if cut else 0
        if not start: work.embedding()
        work.layers(start,40)
        history.append(("emitted",work.id))
    need(len([n for n,_ in history if n=="emitted"])==1)
    history.append(("next",queued.pop(0)))
    return dict(committed=True,chat=chat,history=history,queued=queued,result=work.result(),
                layers=work.steps,saved=cut.byte_count if cut else 0)
