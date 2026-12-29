"""Offline adapter after authenticated primary replay. No hardware entry point."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE=Path(__file__).resolve().parent
SOURCE="546f0f996a4862fe595d4f4cf06556c152587d2d476f85c4ba6144362d082503"
RECEIPT="e23a325d850e170661f3b0c513520042d809bbf7ef1b4bbea801977f5cc2e652"
PARENT="f03e2edaadd03f25e7f09f72fe0d8129f64a41aed34a9bafa420f0fc1cb5ffe3"
CHUNKS=(2044,)*15+(2043,1)
HEADS,WIDTH=8,128
BLOCK=65536
START=63*8*3*40
HOST=START+63*8*8
END=HOST+17*8


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def pinned(path,pin):
    check(path.is_file() and path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,"helper drift")
    return runpy.run_path(str(path))


P=pinned(HERE.parent/"MixedTailOwnership/verify.py",PARENT)
S=pinned(HERE/"stage.py",SOURCE)
ORDER=P["ORDER"]


def audit_sources(files=None):
    check(P["audit_sources"]()==S["BASE"],"parent source")
    r=S["receipt"]()
    check(sha256(S["encode"](r)).hexdigest()==RECEIPT,"generation receipt")
    if files is not None:
        check({k:sha256(b).hexdigest() for k,b in files.items()}==r["outputs"],"translation unit drift")
    return RECEIPT


def required(profile,observe):
    check(type(observe) is int and (profile,observe) in ORDER,"unknown arm")
    scale=int(profile==P["MIXED"] and observe)
    return dict(prefill_chunks=68*scale,prefill_words=32704*4*1024*scale,
                sealed_layers=4*scale,prefill_mismatches=0,
                decode_heads=2016*scale,decode_words=258048*scale,decode_mismatches=0,
                source_copy_bytes=4186112*scale,marker_bytes=544*scale)


def budget(profile,observe):
    counts=required(profile,observe)
    parent=P["charge"](profile)
    # Round the independent V copy and a separate allowance for the small host records.
    # The GPU markers occupy already charged witness bytes.
    def pages(n):
        return ((n+16383)//16384)*16384
    src,host=pages(counts["source_copy_bytes"]),pages(counts["marker_bytes"])
    total=parent["required"]+src+host
    check(total<=2560<<20,"logical charge")
    return dict(parent=parent["required"],copy_allowance=src,host_allowance=host,
                extra=src+host,required=total,remaining=(2560<<20)-total)


def compare_words(original,written):
    """Local synthetic BF16 bit oracle. Non-finite pairs never count as complete."""
    check(len(original)==len(written)>0 and len(original)%2==0,"extent")
    valid=errors=0
    for (a,),(b,) in zip(struct.iter_unpack("<H",original),struct.iter_unpack("<H",written)):
        valid+=int(a&0x7f80!=0x7f80 and b&0x7f80!=0x7f80)
        errors+=int(a!=b)
    return valid,errors


def check_snapshot(original,readback):
    """A compact synthetic chunk and head slices from a separate pitched plane."""
    check(len(readback)==HEADS and len(original) in {n*2048 for n in CHUNKS},"shape")
    stride=len(original)//HEADS
    for h,segment in enumerate(readback):
        target=original[h*stride:(h+1)*stride]
        check(compare_words(target,segment)==(stride//2,0),"BF16 store drift")
    return len(original)//2


def check_seal(chunks,readback):
    """Final live chunks, each containing eight head slices. Supports small synthetic chunks."""
    check(len(chunks)==len(readback)>0,"receipt extent")
    wanted,got=sha256(),sha256()
    for original,heads in zip(chunks,readback):
        check(len(heads)==HEADS and len(original)>0 and all(len(h)*HEADS==len(original) for h in heads),
              "seal shape")
        wanted.update(original)
        for h in heads:
            got.update(h)
    check(wanted.digest()==got.digest(),"previous chunk drift")
    return len(chunks)


def decoded_heads(projected,stored,t):
    """CPU analog of the post-append GPU comparison, one layer and one step."""
    check(len(projected)==2048 and len(stored)==8*512*256 and
          type(t) is int and 32704<=t<32767,"cursor or extent")
    sample=[]
    for h in range(8):
        _,off,w=P["locate"](P["MIXED"],33,h,t,True)
        sample.append(compare_words(projected[h*w:(h+1)*w],stored[off:off+w]))
    return sample


def read_markers(profile,observe,taps,expected=None):
    """CPU fixtures only. Never persist the read taps or a plane in measurement evidence."""
    r=required(profile,observe)
    check(len(taps)==4*BLOCK and (expected is not None)==bool(observe),"observer envelope")
    copy=bytearray(taps)
    if r["sealed_layers"]:
        for base in range(0,len(copy),BLOCK):
            for off in range(base+START,base+HOST,8):
                check(struct.unpack_from("<II",copy,off)==(128,0),"decode incomplete or changed")
            for i,n in enumerate(CHUNKS):
                check(struct.unpack_from("<II",copy,base+HOST+8*i)==(n*1024,0),"prefill incomplete or changed")
            copy[base+START:base+END]=b"\xff"*(END-START)
    # Re-run the unchanged read oracle, including its remaining poison checks.
    check(P["verify_taps"](copy,expected)==6048*observe,"missing read observations")
    return r


def validate(name,records):
    """Veto after primary replay. A held or absent measurement cannot qualify."""
    check(type(records) is list and len(records)<=len(ORDER),"plan length")
    clean=[]
    for i,item in enumerate(records):
        want=required(*ORDER[i])
        if not (type(item) is dict and set(item)=={"counts","ids","state","writes"} and
                type(item["writes"]) is dict and set(want)==set(item["writes"]) and
                all(type(item["writes"][k]) is int and item["writes"][k]==v for k,v in want.items())):
            prior=P["validate"](name,clean)
            check(i==len(records)-1 and prior["first_hold"] is None,"continued after failure")
            prior["first_hold"]=dict(index=i,reason="invalid write evidence")
            return dict(prior,write_verified=False,writes=None)
        clean.append({k:item[k] for k in ("counts","ids","state")})
    status=P["validate"](name,clean)
    done=status["complete"]
    return dict(status,write_verified=done,writes=dict(records[-1]["writes"]) if done else None)


if __name__=="__main__":
    print(json.dumps(dict(stage=audit_sources(),compiled=False,launch_allowed=False,
        budget=[dict(profile=p,observe=o,**budget(p,o)) for p,o in ORDER],
        required=required(*ORDER[-1])),indent=2,sort_keys=True))
