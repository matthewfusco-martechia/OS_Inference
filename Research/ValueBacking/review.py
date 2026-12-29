"""Validity of the separate backing telemetry after independent owner preflight."""
from copy import deepcopy
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
O=runpy.run_path(str(HERE/"overlay.py"))
require=O["require"]
PUBLIC=O["PUBLIC"]
PAGE=16384
CAP=2560<<20
PROCESS=12<<30
HELD=30660*5120*2
HIDDEN=32704*5120*2
WEIGHT_MIN=8307783680
# Native allocations in generated MetalBackend::load and setYarn. Exclude
# the two model and 481 KV/observer mappings, which all require equal pointers.
SIZES=(10240,)*4 + (10240,2048,10240,2048,2048) + (10240,)*4 + (34816,)*3 + (
       10240,303872,2*5120*1024,4*40*1024,4*40*1024,3*256,12,12,256)


def rounded(n):
    return (n+PAGE-1)//PAGE*PAGE


def number(x,lo=0,hi=1<<35):
    return type(x) is int and lo<=x<hi


def equal(a,b,why):
    require(O["encode"](a)==O["encode"](b),why)


def weights(sizes):
    require(type(sizes) in (list,tuple) and len(sizes)==2 and
            all(number(v,10,8589869057) for v in sizes),"registered shard lengths")
    w=sum(map(rounded,sizes))
    require(WEIGHT_MIN<=w<9<<30,"shard mapping extent")
    return w


def environment(i):
    """Only the overlay-specific variables. Owner sets every host and offline guard."""
    require(number(i,0,4),"job index")
    p,d,on=O["ORDER"][i]
    return dict(OS_VALUE_CASE="original",OS_VALUE_PHASE=f"{p}-{d}",OS_VALUE_OBSERVE=str(int(on)),
                OS_VALUE_CHECKPOINT="19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754")


def _account(i,pkt,sizes,budget):
    require(number(i,0,4),"job index")
    require(type(pkt) is dict and type(pkt.get("layer")) is dict,"packet")
    layer=pkt["layer"]
    receipt=layer.get("backing")
    require(type(receipt) is dict and set(receipt)==set(
            "schema windows peak weights pool_limit pool_end held_min held_checks plane_checks "
            "layer_bytes prompt_bytes native".split()),"backing receipt")
    p,d,on=O["ORDER"][i]
    w=weights(sizes)
    row=48640 if d==64 else 51200
    pitch=33792*row
    tape=8*33792*(64+512//p)
    # V code bytes per head are 64, scales+bias together occupy 512/p.
    fixed=dict(schema=1,weights=w,pool_limit=0,pool_end=0,held_min=HELD,held_checks=680,
               plane_checks=40,layer_bytes=pitch//40+tape,prompt_bytes=pitch)
    equal({k:receipt[k] for k in fixed},fixed,"ownership checks")
    equal([layer.get("p"),layer.get("d"),layer.get("tape_peak")],[p,d,tape],"measured P owner")
    win=receipt["windows"]
    require(type(win) is list and len(win)==4,"epoch count")
    previous=0
    peaks=[]
    for j,entry in enumerate(win):
        require(type(entry) is list and len(entry)==3 and all(number(v,0,PROCESS) for v in entry),
                "epoch readings")
        start,end,raw=entry
        require(start==previous and end>=w+(0,HIDDEN,pitch+HELD,pitch)[j]
                and end<=max(start,raw),"counter continuity")
        peaks.append(max(entry))
        previous=end
    require(peaks[2]-w-HELD>=pitch+tape,"missing simultaneous P and D backing")
    equal([receipt["peak"],layer.get("mlx_peak")],[max(peaks)]*2,"lost MLX peak")
    a=receipt["native"]
    require(type(a) is list and len(a)==5 and all(number(n) for n in a),"native counters")
    count,requested,charged,wrapped,extra=a
    require(count==len(SIZES)==25 and requested==sum(SIZES) and wrapped==483 and
            charged%PAGE==extra%PAGE==0 and charged>=sum(map(rounded,SIZES)),"native coverage")
    parts=budget["parts"]
    equal([parts["prompt"],parts["tail"],parts["future_reserve"]],[pitch,row*512,row*2560],"pitch")
    require(0<budget["required"]<=CAP,"registered budget")
    counts=pkt.get("counts")
    require(type(counts) is dict,"tail coverage")
    arena=parts["tail"]+parts["counters"]+int(on)*parts["observer"]
    equal([counts.get("observe"),counts.get("tail_bytes"),counts.get("tap_bytes")],
          [int(on),parts["tail"],arena-parts["tail"]],"private arena")
    # Epoch zero ends before the prompt cache is reserved. Retain it for the
    # full-process high-water. The hidden floor applies to epoch two only.
    upper=[rounded(peaks[1]-w),rounded(peaks[2]-w-HELD),rounded(peaks[3]-w)]
    native=charged+extra
    measured=max(upper)+native+arena
    overhead=parts["future_reserve"]+parts["guards"]
    upper_with_reserves=measured+overhead
    floor=budget["required"]+native
    bill=max(floor,upper_with_reserves)
    return dict(windows_peak=peaks,mlx_peak=max(peaks),nonweight_upper=upper,
                direct_native=native,private_arena=arena,committed_upper=measured,
                reserve_and_guards=overhead,upper_with_reserves=upper_with_reserves,
                original_floor=budget["required"],adjusted_floor=floor,
                ledger_peak=bill,headroom=CAP-bill,within_cap=bill<=CAP)


def account(i,packet,shard_sizes,*,root=PUBLIC):
    """Use only supervisor-attested file lengths, never lengths asserted by the child."""
    s,receipt=O["parent"](root)
    require(number(i,0,4),"job index")
    d=O["ORDER"][i][1]
    return _account(i,packet,shard_sizes,receipt["controls"][str(d)]["budget"])


def packet(data):
    """Require the exact compact JSON bytes before persisting a private record."""
    import json
    require(type(data) is bytes and 2<len(data)<=65536 and data.endswith(b"\n")
            and data.count(b"\n")==1,"packet framing")
    x=json.loads(data.decode("utf-8"))
    require(type(x) is dict and O["encode"](x)==data,"noncanonical packet")
    return x


def audit(records,stage_pin,shard_sizes,*,root=PUBLIC):
    """Verify an authenticated contiguous prefix. Owner retains all original raw receipts."""
    _,receipt=O["compose"](root)
    require(O["pin"](receipt)==stage_pin,"outer source")
    s,_=O["parent"](root)
    r=O["prior_review"](s)
    require(type(records) is list and len(records)<=4,"four attempts maximum")
    reduced=[]
    charges=[]
    for i,x in enumerate(records):
        require(type(x) is dict and x.get("stage")==stage_pin,"wrong source")
        row=deepcopy(x)
        if x.get("failures")==[]:
            d=O["ORDER"][i][1]
            charge=_account(i,x.get("packet"),shard_sizes,receipt["controls"][str(d)]["budget"])
            equal(x.get("ledger_peak"),charge["ledger_peak"],"owner accounting")
            require(charge["within_cap"],"over cap")
            del row["packet"]["layer"]["backing"]
            charges.append(charge)
        row["stage"]=O["PARENT"]
        reduced.append(row)
    # Reuse the exact historical score, active-root, observer and prefix checks.
    # Only the private normalized copy carries the predecessor protocol tag.
    review=r["audit"](reduced,O["PARENT"])
    return dict(review,stage=stage_pin,protocol=O["PARENT"],charges=charges)
