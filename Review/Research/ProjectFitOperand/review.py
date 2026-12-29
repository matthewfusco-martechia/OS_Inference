"""Portable bit-for-bit comparison, independent of Xcode and stock source files."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
import struct

HERE=Path(__file__).resolve().parent
GENERATOR="91d1f2acb58a95c60eba278cc629dc8b8624ebec8eec9d57a143acf0c8c5cea4"
STAGE="0df9b4e8acfdce5732954097950fcc3e9904f5bb43045581136da3b87a25bcb8"
MODES=("off","shadow","fit")
path=HERE/"stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=GENERATOR:
    raise ValueError("changed stager")
S=runpy.run_path(str(path))
F,H,check,encode,digest,read=(S[k] for k in ("F","H","check","encode","digest","read"))
HOST={"host":"Apple M5 Pro","ram_bytes":48<<30}


def parse(raw):
    def obj(pairs):
        d=dict(pairs)
        check(len(d)==len(pairs),"duplicate field")
        return d
    check(raw.count(b"\n")==1 and raw.endswith(b"\n") and len(raw)<=65536,"unexpected framing")
    x=json.loads(raw,object_pairs_hook=obj)
    encode(x)  # reject non-finites
    return x


def packed(words,fmt):
    return digest(struct.pack("<"+str(len(words))+fmt,*words))


def expected(mode,path):
    check(mode in MODES and path in F["PATHS"][1:],"profile")
    frames=S["corpus"]()
    source=sum(frames,[])
    codes,s,b,proposal_s,proposal_b,decision,fp,b16=[],[],[],[],[],[],[],[]
    for words in frames:
        p,a,c,dense=H["oracle"](words)
        check((p,a,c)==H["release_fields"](words),"original scalar oracle")
        (q,sa,sb),why=F["fit"](words,p,a,c,F["META"],"off" if mode=="off" else "fit")
        check(q==tuple(p),"code drift")
        codes.extend(p)
        s.append(a)
        b.append(c)
        proposal_s.append(sa)
        proposal_b.append(sb)
        decision.append(("off","accepted","degenerate","equal","no_dominance").index(why))
        chosen=(sa,sb) if mode=="fit" else (a,c)
        routes=F["reconstruct"](F["unpack"](p),*chosen)
        if mode!="fit":
            check(list(map(F["bits"],routes[0]))==dense,"native oracle")
        fp.extend(routes[0])
        b16.extend(map(F["bf"],routes[F["PATHS"].index(path)]))
    stock = [packed(s,"H"),packed(b,"H")]
    proposal=[packed(proposal_s,"H"),packed(proposal_b,"H"),packed(decision,"I")]
    # A single active query coordinate per head. Each of two partitions
    # contains exactly one token, unit value and unit exponential weight.
    scale=F["f32"](1/F["f32"](math.sqrt(128)))
    maxima=[0.+F["f32"](scale*fp[((h//5)*2+t)*128+(h%5)*29+1]) for h in range(40) for t in range(2)]
    native=[packed([0x3f80]*(80*128),"H"),packed([1.]*80,"f"),
            packed(maxima,"f"),packed(fp,"f")]
    return dict(mode=mode,input=packed(source,"H"),current=packed(source[::-1],"H"),
                codes=packed(codes,"I"),stock=stock,proposed=proposal,
                selected=proposal[:2] if mode=="fit" else stock,prefill=packed(b16,"H"),
                generic=native,gqa5=list(native),witness=F["fixture_receipt"](mode,path))


def answer(path):
    """Expected shape for pure tests. This is never a measurement."""
    return dict(schema=1,stage=STAGE,**HOST,rows=[expected(m,path) for m in MODES])


def verify(response):
    check(type(response) is dict and type(response.get("rows")) is list and
          len(response["rows"])==3,"three modes required")
    rows=response["rows"]
    check(all(type(x) is dict and "witness" in x for x in rows),"missing witness")
    path=F["verify_operands"]([x["witness"] for x in rows])
    want=answer(path)
    for i,(r,a) in enumerate(zip(rows,want["rows"])):
        for k,v in a.items():
            check(k in r and encode(r[k])==encode(v),MODES[i]+"."+k)
    check(encode(response)==encode(want),"shape or provenance")
    a,b,c=rows
    check(a["prefill"]==b["prefill"]!=c["prefill"] and
          a["generic"]==b["generic"]!=c["generic"] and
          a["selected"]==b["selected"]!=c["selected"] and b["proposed"]==c["proposed"] and
          a["codes"]==b["codes"]==c["codes"],"missing control or fit contrast")
    return dict(prefill_order=path,groups_per_mode=64,accepted_groups=31,
                changed_shadow_coefficients=0,changed_nibbles=0,
                compared_native_key_words=3*2*2048,compared_mlx_key_words=3*2048,
                modes=list(MODES),verified_synthetic_operands=True,
                model_executed=False,timing_eligible=False,release_qualified=False)


def stamp(x):
    return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) and x!="0"*64


def plan(binary,driver):
    check(stamp(binary) and stamp(driver),"missing binary or driver")
    return dict(schema=1,study="fit-operand",stage=STAGE,generator=GENERATOR,
                reviewer=digest(read(HERE/"review.py")),driver=driver,binary=binary,
                release=S["releases"](),quantized_source=H["QUANTIZED"],**HOST,
                command=["operand"],attempts=1,timeout_s=120,modes=list(MODES))


def attempt(pin):
    return dict(schema=1,index=0,plan=pin)


def seal(pin,raw):
    return digest(encode(dict(plan=pin,attempt=digest(encode(attempt(pin))),result=digest(raw))))


def replay(folder,pin,evidence):
    root=Path(folder).absolute()
    check(root.resolve()==root and stamp(pin) and stamp(evidence),"invalid identity")
    check({p.name for p in root.iterdir()}=={"plan.json","attempt.json","result.json"},"not complete")
    registered=read(root/"plan.json",pin)
    p=parse(registered)
    check(registered==encode(plan(p["binary"],digest(read(HERE/"study.py")))),"registration")
    check(read(root/"attempt.json")==encode(attempt(pin)),"wrong attempt")
    raw=read(root/"result.json")
    check(seal(pin,raw)==evidence,"wrong evidence")
    result=parse(raw)
    check(raw==encode(result) and result.keys()=={"pin","exit","stderr","state","response"}
          and result["pin"]==pin and type(result["exit"]) is int and type(result["stderr"]) is bool,
          "invalid terminal result")
    check(result["exit"]==0 and result["stderr"] is False and result["state"]=="captured",
          "failed process")
    return dict(pin=pin,evidence=evidence,binary=p["binary"],stage=STAGE,**verify(result["response"]))
