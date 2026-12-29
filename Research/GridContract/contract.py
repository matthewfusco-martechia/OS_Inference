"""Host reference for one adjacent-band grid. Pure source and index checks only."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import zip_longest
import json
from math import prod
from pathlib import Path
import runpy
from struct import Struct
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
SCHEDULE = "Review/Research/ProjectRequestSchedule/schedule.py"
PINS = {
    SCHEDULE: "3611879e59aa7dd5d807ebfabac809aa49a27714d2d7ad88be98450585f2ad8a",
    "Research/ShortAttentionGate/stage.py": "41686a9d3a9af3e6d5583903b60c4c69863dd1d2b29f837750eea335c5666c09",
    "Research/SerialBands/stage.py": "26d5f41e0e8cb756e20fa7c692b6fe967ad597e0b5d1b60dd166f1714bc57af1",
    "Research/SerialBands/Chain.swift.in": "ef1cf0020a4e63e71adb8ffaa8c1022451bd16e38c8798079e9e4ea72e04091c",
    "Research/SerialBands/check.py": "580f4f54131995616f4e1e904d55e40776f8e0daf0878ff33291052c3482a492",
    "Research/LongBands/stage.py": "c9fb126071e0bb0b80f419c082cae1e5d94f391a1b13a28d3783df339851424a",
    "Research/LongBands/Long.swift.in": "151a7f993912eb085344342c901c204d1887baea31bcf39aaad4cb93c25f299a",
    "Research/LongBands/check.py": "4fcf6850316dfb8ec5c75ede2d87ca0648dc311549a0688a84d0ac49318c795d",
}
STAGES = {
    8192: "8d4ab0970682f0fa751aeb975e2df9ef51758e76ee65c86cdac08606d89f2382",
    32704: "12f13817aec6471836cc9a5ebbc8986b90684e4f633239bff7bca9a2b0179e59",
}
HEADER = "db017ca45ac551cca709a6ed8036e6e1da5469d1f3f72139f4073d373859ffea"
HOST = "9d815a346cdd539ef7aecfe3f0411027cb70dccb03f733f644e36fa9d4332928"
WIDTH = {8192:2048, 32704:2044}
PITCH = {8192:9728, 32704:33792}
ROLES = ("reject","attention","gate","up","paired")
TILES = (0,128,64,64,32)
GROUPS = 4672
GRID = (GROUPS*32,4,1)  # threads for MLXFast, not the number of groups
THREADS = (32,4,1)
WORD = Struct("<7I")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def exact(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,tuple):
        return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


class Wave(NamedTuple):
    n: int
    past: int
    qL: int
    kL: int
    baseTile: int
    postRows: int
    attentionRows: int


class Owner(NamedTuple):
    role: int
    tileX: int
    tileY: int
    row: int
    rows: int
    column: int
    channels: int


def wave(n,past,band):
    """band is the earlier band, numbered 0,1,2. baseTile belongs to the next band."""
    need(type(n) is int and n in WIDTH and type(past) is int and 0<past<n
         and past%WIDTH[n]==0 and type(band) is int and 0<=band<3,"history only")
    m = min(WIDTH[n],n-past-1)
    base = 8*(band+1)
    return Wave(n,past,m,past+m,base,512,min(512,m-64*base))


def index(w):
    need(type(w) is Wave and type(w.baseTile) is int,"wave")
    b = w.baseTile//8-1
    need(exact(w,wave(w.n,w.past,b)),"wave bounds")
    return b


def waves(n):
    need(type(n) is int and n in WIDTH,"length")
    last = n//WIDTH[n]-1
    for chunk in (last,*range(1,last)):
        for b in range(3):
            yield wave(n,chunk*WIDTH[n],b)


def owners(w):
    """One ordinal per group, ordered by submitted x. No execution ordering assumed."""
    index(w)
    for i in range(GROUPS):
        t = (5*i)//73
        if (5*i+5)//73>t:
            head,y = divmod(t,8)
            yield Owner(1,w.baseTile+y,head,64*y,min(64,w.attentionRows-64*y),128*head,128)
            continue
        p = i-t
        role = 4 if w.n==32704 else 2+p//2176
        span = TILES[role]
        stripe,x = divmod(p//4,17408//span)
        y = 4*(stripe%2)+p%4
        yield Owner(role,x,y,64*y,64,span*x,span)


def order():
    """Logical completion dependencies. A completed graph edge needs no CPU fence."""
    yield ("attention",(0,8))
    for a in (0,8,16):
        yield ("o_add_norm",(a,a+8))
        yield ("mixed",(a,a+8,a+16))
        yield ("finish",(a,a+8))
    yield ("o_add_norm",(24,32))
    yield ("gate_up",(24,32))
    yield ("finish",(24,32))
    yield ("join",(0,32))


def dependencies(w):
    return (("full_qkv_rope_append_expand",(0,32)),)+tuple(order())[:2+3*index(w)]


class Plane(NamedTuple):
    name: str
    origin: int   # document row of the first logical row, -1 for parameters
    dtype: str
    shape: tuple
    strides: tuple

    @property
    def size(self):
        return prod(self.shape)*(4 if self.dtype=="u32" else 2)


class View(NamedTuple):
    provenance: tuple   # (request generation, layer, wave), established by a trusted owner
    plane: Plane
    allocation: int    # stable ID of the ultimate backing store, including all aliases
    offset: int        # bytes from a 16-byte aligned backing origin
    capacity: int      # bytes of that allocation


def planes(w):
    """Exact non-scalar port order. Metadata and strides are in elements."""
    b = index(w)
    post = w.past+512*b
    yield Plane("q",w.past,"bf16",(1,40,w.qL,128),(w.qL*5120,128,5120,1))
    def dense(name,base,shape,t="bf16"):
        return Plane(name,base,t,shape,tuple(prod(shape[i+1:]) for i in range(len(shape))))
    kv = (1,8,w.kL,128) if w.n==8192 else (1,w.kL,8,128)
    for name in ("k","v"):
        yield dense(name,0,kv)
    yield dense("post",post,(1,512,5120))
    for r in ("gate","up"):
        yield dense(r+"_codes",-1,(17408,640),"u32")
        for part in ("scale","bias"):
            yield dense(r+"_"+part,-1,(17408,80))
    # One extra attention row for the final-group canary, never a model row.
    yield dense("attention",post+512,(1,w.attentionRows+1,40,128))
    for name in (("gate","up") if w.n==8192 else ("paired",)):
        yield dense(name,post,(1,512,17408))


def guard(w,generation,layer,views,completed,*,grid,threads,ensure_row_contiguous,
          scale_bits,cache_pitch,base_tile):
    """Check supplied ABI facts only. Cannot attest pointers, fences, leases or device state."""
    need(type(generation) is int and 0<generation<1<<64 and type(layer) is int
         and 0<=layer<39 and exact(completed,dependencies(w)),"dependency")
    need(exact(grid,GRID) and exact(threads,THREADS) and ensure_row_contiguous is False
         and exact(scale_bits,0x3db504f3) and exact(cache_pitch,PITCH[w.n])
         and exact(base_tile,w.baseTile),"grid or metadata")
    used = {}
    for v,p in zip_longest(views,planes(w)):
        need(type(p) is Plane and type(v) is View and exact(v.provenance,(generation,layer,w))
             and exact(v.plane,p),"stale or malformed plane")
        need(all(type(x) is int for x in (v.offset,v.allocation,v.capacity))
             and 0<v.allocation<1<<64 and 0<=v.offset and v.offset%16==0
             and v.offset+p.size<=v.capacity<1<<64,"storage")
        cap,ranges = used.setdefault(v.allocation,(v.capacity,[]))
        need(v.capacity==cap and all(v.offset>=end or v.offset+p.size<=begin
             for begin,end in ranges),"alias")
        ranges.append((v.offset,v.offset+p.size))


def prove(w,stream,reference):
    """Validate every submitted owner against the frozen absolute order AND exact rectangles."""
    b = index(w)
    slots = {(1,y,h) for y in range(8) for h in range(40)}
    for r in ((2,3) if w.n==8192 else (4,)):
        slots.update((r,y,x) for y in range(8) for x in range(17408//TILES[r]))
    words = [0]*5
    h = sha256()
    canaries = set()
    for o,scheduled in zip_longest(stream,reference):
        need(type(o) is Owner and all(type(x) is int for x in o) and 1<=o.role<=4,
             "missing or invalid group")
        att = o.role==1
        tile,x = (o.tileX-w.baseTile,o.tileY) if att else (o.tileY,o.tileX)
        key = (o.role,tile,x)
        need(key in slots,"duplicate or out-of-range tile")
        slots.remove(key)
        absolute = tile+(w.baseTile if att else 8*b)
        need(exact(scheduled,(ROLES[o.role],absolute,x)),"submit order")
        width = 128 if att else (64 if w.n==8192 else 32)
        height = min(64,w.qL-64*absolute) if att else 64
        need(o.row==64*tile and o.rows==height and o.column==width*x and o.channels==width
             and 0<o.rows<=64 and o.row+height<=(w.attentionRows if att else 512)
             and o.column+width<=(5120 if att else 17408),"store rectangle")
        if att and tile==7:
            canaries.add(x)
        words[o.role]+=o.rows*o.channels
        h.update(WORD.pack(*o))
    target = 512*17408
    need(not slots and canaries==set(range(40)) and
         words==[0,w.attentionRows*5120]+([target,target,0] if w.n==8192 else [0,0,target]),
         "incomplete ownership")
    return h.hexdigest(),words


def read(path,pin):
    need(path.resolve()==path and path.is_file(),"source path")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest()==pin,"source pin")
    return raw


def source(root):
    """No generated private headers. Both dry manifests commit to all generated bytes."""
    read(HERE/"GridOwner.h",HEADER)
    read(HERE/"verify.cpp",HOST)
    for name,pin in PINS.items():
        read(root/name,pin)
    for n,folder in ((8192,"SerialBands"),(32704,"LongBands")):
        data = runpy.run_path(str(root/"Research"/folder/"stage.py"))["render"]()
        raw = data["manifest.json"]
        need(sha256(raw).hexdigest()==STAGES[n],"stage drift")
        meta = json.loads(raw)
        external = {Path(k).name for k in meta["external"]}
        expected = [(x.past,x.qL) for x in waves(n) if x.baseTile==8]
        need(meta["starts" if n==8192 else "cases"]==[list(pair) for pair in expected]
             and meta["timing"] is False and meta["reader_allowed"] is False
             and set(data)-{"manifest.json"}==set(meta["sources"])-external
             and all(sha256(raw).hexdigest()==meta["sources"][k]
                     for k,raw in data.items() if k!="manifest.json"),"control")
    return runpy.run_path(str(root/SCHEDULE))


def report(root,detail=False):
    old = source(root)
    stream = sha256()
    result = dict(schema=1,stages=STAGES,helper=HEADER,schedule=PINS[SCHEDULE],
                  timing=False,reader_allowed=False,launch_allowed=False,lengths={})
    for n in WIDTH:
        records = []
        totals = [0]*5
        stale = omitted = 0
        for w in waves(n):
            b,c = index(w),w.past//WIDTH[n]
            need(old["shape"](n,c)==(w.past,w.qL) and tuple(old["order"](n,c))==tuple(order()),
                 "prior order")
            task = old["jobs"](n,c,8*b,8*b+8,8*b+16)
            batch = list(owners(w))
            code,words = prove(w,batch,task)
            slabs = old["panels"](n,c)
            for o in batch:
                if o.role==1:
                    # Exclusive key limit for each tile's final query. The preceding
                    # queries in that tile advance by one row from the same diagonal.
                    end = w.kL-w.qL+64*o.tileX+o.rows
                    need(end==w.past+512*(b+1)+o.row+o.rows<=w.kL and
                         (end+31)//32==slabs[o.tileX],"causal coordinates")
                stream.update(WORD.pack(*o))
            totals = [x+y for x,y in zip(totals,words)]
            stale += 4352 if b else 0
            omitted += (512-w.attentionRows)*17408*(2 if n==8192 else 1)
            records.append(dict(wave=list(w),owners_sha256=code))
        need(len(records)==(9 if n==8192 else 45),"missing waves")
        result["lengths"][n] = dict(waves=len(records),groups=len(records)*GROUPS,
            words=dict(zip(ROLES[1:],totals[1:])),canary_words=5120*len(records),
            invalid_absolute_projection_groups=stale,missing_if_ragged_projection_words=omitted)
        if detail:
            result["lengths"][n]["records"]=records
    result["owners_sha256"]=stream.hexdigest()
    return result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=HERE.parents[1])
    p.add_argument("--waves",action="store_true")
    args = p.parse_args()
    print(json.dumps(report(args.repo.resolve(strict=True),args.waves),sort_keys=True,separators=(",",":")))
