"""Independent split-address oracle. Raw activation arrays never enter report validation."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
SOURCE = "088bd323657fa2354b9186c211fa2a6c682e05cf3890bc39e13315764c94fe0c"
RECEIPT = "b5dac743ef21c4af2d8d9cdf7bc3cf937e25730d3c8b8cb466c0f26cc8bac097"
AUDIT = "ea6c420afa489ae29a159408ffae0ebade136d264673c3f806c145164dff08a2"
H = 8
N,END,PP,TP = 32704,32767,33792,512
TAP_BYTES = 262144
MIXED = "k32-vbf4"
ORDER = (("k32",0),("k32",1),(MIXED,0),(MIXED,1))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def helper(path,pin):
    check(path.resolve()==path and path.is_file() and sha256(path.read_bytes()).hexdigest()==pin,"helper drift")
    return runpy.run_path(str(path))


A = helper(HERE.parent/"MixedStateAudit/check.py",AUDIT)
MAP = {profile:A["mapping"](profile) for profile in ("k32",MIXED)}


def audit_sources(files=None):
    s=helper(HERE/"stage.py",SOURCE)
    receipt=s["receipt"]()
    stamp = sha256((json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode()).hexdigest()
    check(stamp==RECEIPT,"unregistered stage")
    files=s["sources"]() if files is None else files
    reader=files["Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"].decode()
    decoder=reader[reader.index("final class PromptReader {"):]
    check("UnsafeMutableRawPointer(mutating:" not in decoder and "func borrow(" not in decoder and
          "mlx_array_data_uint8(array.ctx)" in decoder and "osc_generate_tail(" in decoder,
          "mutable borrow or old ABI")
    metal=files["Sources/OscillaEngine/Metal/MetalBackend.mm"].decode()
    for append in ("exactAppend","append4"):
        args=metal.split("dispatch("+append+",")[1].split("},")[0]
        check("projectCache" not in args and "PARAM(privatePosition)" in args,"unsafe append binding")
    check({k:sha256(v).hexdigest() for k,v in files.items()}==receipt["outputs"],"changed translation unit")
    return stamp


def charge(profile):
    check(profile in MAP,"profile")
    old=A["R"]["L"]["ledger"](4 if profile==MIXED else 0)
    tail=TP*old["bytes_per_row"]
    copies=90112 if profile==MIXED else 0
    total=old["required"]+tail+TAP_BYTES+copies
    check(total<=2560<<20,"budget")
    return dict(prompt=old["persistent"],reserved=old["future"],workspace=old["workspace"],
                tail=tail,witness=TAP_BYTES,singletons=copies,required=total,headroom=(2560<<20)-total)


def locate(profile,d,h,t,write=False):
    check(profile in MAP and type(write) is bool and
          all(type(x) is int and 0<=x<limit for x,limit in ((d,240),(h,H),(t,END))),"address bounds")
    w=MAP[profile][d][4]
    check(w>0 and (not write or t>=N),"empty slot or prompt writer")
    pitch,local=(PP,t) if t<N else (TP,t-N)
    return ("prefix" if t<N else "tail",(h*pitch+local)*w,w)


def validate_maps(profile,prefix,tail,taps):
    """The three inputs contain local synthetic address, length pairs only."""
    check(profile in MAP and len(prefix)==len(tail)==240,"descriptor count")
    spans=[]
    def claim(pair,want):
        p,b=pair
        check(type(p) is type(b) is int and b==want,"extent")
        if not b:
            check(p==0,"non-null empty slot")
            return
        check(p>0 and p%16384==b%16384==0 and p+b<1<<64,"unaligned or overflowing map")
        spans.append((p,p+b))
    for a,b,z in zip(prefix,tail,MAP[profile]):
        claim(a,H*PP*z[4])
        claim(b,H*TP*z[4])
    claim(taps,TAP_BYTES)
    cursor=taps[0]
    for p,b in reversed(tail):
        cursor-=b
        check(not b or p==cursor,"detached tail or witness")
    spans.sort()
    check(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),"overlapping mapping")
    return len(spans)


def prove_writes(profile):
    """Enumerate append threadgroup writes within each head and prove the 63 translates."""
    check(profile in MAP,"profile")
    total=0
    for layer in range(40):
        offset=6*layer
        dense=MAP[profile][offset+3][3]=="VD"
        covered=[bytearray(z[4]) for z in MAP[profile][offset:offset+6]]
        def put(slot,start,size):
            view=covered[slot]
            check(0<=start and start+size<=len(view) and not any(view[start:start+size]),"duplicate or OOB")
            view[start:start+size]=b"\x01"*size
        for half in range(2):
            for y in range(2):
                tile=2*half+y
                for lane in range(0,32,2):
                    put(0,16*tile+lane//2,1)
                put(1,2*tile,2)
                put(2,2*tile,2)
            for lane in range(32):
                if dense:
                    put(3,2*(64*half+2*lane),4)
                else:
                    put(3,32*half+lane,1)
            if not dense:
                put(4,2*half,2)
                put(5,2*half,2)
        check(all(all(data) for data in covered),"untouched component")
        for j,data in enumerate(covered):
            w=len(data)
            if not w:
                continue
            for h in range(H):
                for step in range(63):
                    check(locate(profile,offset+j,h,N+step,True)==("tail",(h*512+step)*w,w),"write translation")
                    total+=w
    check(total==63*A["ROW_BYTES"][profile],"write coverage")
    return total


def final_plane(profile,prompt,d,prefix,tail):
    """Synthetic raw split-plane reader. Reconstruct each logical head in original order."""
    _,_,w=locate(profile,d,0,0)
    entry=MAP[profile][d]
    h=sha256(A["prefix"](profile,prompt,END,entry))
    a,b=memoryview(prefix).cast("B"),memoryview(tail).cast("B")
    check(len(a)==PP*H*w and len(b)==TP*H*w,"inexact plane")
    for head in range(H):
        off=head*TP*w
        rows=b[off:off+63*w]
        check(all(x==255 for x in b[off+63*w:off+TP*w]),"padding write")
        if entry[5]=="bf16":
            check(all(v & 0x7f80 != 0x7f80 for v, in struct.iter_unpack("<H",rows)),"poison or nonfinite")
        for i in range(63):
            row=rows[w*i:w*(i+1)]
            if entry[3]=="VD":
                check(any(v&0x7fff for v, in struct.iter_unpack("<H",row)),"zero dense row")
            elif entry[5]=="u32":
                check(any(x!=255 for x in row),"untouched packed row")
        h.update(a[head*PP*w:(head*PP+N)*w])
        h.update(rows)
    return h.hexdigest()


def lane_bits(parts,lane):
    """One synthetic head of K32 plus either V64 or BF16, little-endian."""
    check(type(lane) is int and 0<=lane<32,"lane")
    check(list(map(len,parts)) in ([64,8,8,64,4,4],[64,8,8,256]),"synthetic head")
    def bf(buf,i):
        word=struct.unpack_from("<H",buf,2*i)[0]
        check(word & 0x7f80 != 0x7f80,"invalid BF16")
        return word<<16
    def value(buf,i):
        return struct.unpack("<f",struct.pack("<I",bf(buf,i)))[0]
    result=[]
    for start,group in ((0,32),(3,64)):
        for i in range(4*lane,4*lane+4):
            if start==3 and len(parts)==4:
                result.append(bf(parts[3],i))
            else:
                code=(parts[start][i//2]>>(4*(i%2)))&15
                x=code*value(parts[start+1],i//group)+value(parts[start+2],i//group)
                bits=struct.unpack("<I",struct.pack("<f",x))[0]
                check(bits & 0x7f800000 != 0x7f800000,"nonfinite unpack")
                result.append(bits)
    return tuple(result)


def verify_taps(data,expected=None):
    """Local synthetic blit oracle. Compare private values immediately and return counts."""
    view=memoryview(data).cast("B")
    check(len(view)==TAP_BYTES,"witness extent")
    count=0
    for layer in (5,15,25,35):
        base=(layer//10)*65536
        pos=base
        if expected is not None:
            for step in range(63):
                for h in range(H):
                    lane=(13*step+h)%32
                    for t in ((503*step+131*h)%30660,N-1+step,N+step):
                        values=struct.unpack_from("<10I",view,pos)
                        check(values[8:]==(t,lane),"witness cursor")
                        check(all(v & 0x7f800000 != 0x7f800000 for v in values[:8]),"nonfinite witness")
                        check(values[:8]==expected(layer,h,t,lane),"witness bits")
                        pos+=40
                        count+=1
        check(all(x==255 for x in view[pos:base+65536]),"witness padding")
    return count


def _result(item,profile,observe):
    check(type(item) is dict and set(item)=={"state","ids","counts"},"envelope")
    counts=item["counts"]
    active=4 if profile==MIXED else 0
    s=counts["sensitive_count"]
    check(type(s) is int and 0<=s<=active*observe,"sensitivity range")
    expected=dict(observe=observe,pitch=TP,consumed=63,tail_bytes=TP*A["ROW_BYTES"][profile],
                  tap_bytes=TAP_BYTES,decode_samples=6048*observe,direct_calls=active,
                  history_calls=16*active,replay_count=active*observe,sensitive_count=s,
                  copy_bytes=22528*active*observe)
    check(A["same"](counts,expected),"read witness mismatch")
    return dict(state=item["state"],ids=item["ids"])


def validate(name,records):
    """Already authenticated ordered envelopes only. A stopped prefix cannot pass."""
    check(name in A["CONTROLS"] and type(records) is list and len(records)<=4,"scope")
    status=dict(name=name,checked=0,complete=False,first_hold=None,control=None,candidate=None,
                observer_pairs=0,sensitive_layers=None,eligible=False,launch_allowed=False)
    accepted=[]
    for i,item in enumerate(records):
        profile,observe=ORDER[i]
        try:
            data=_result(item,profile,observe)
            mixed=profile==MIXED
            r=A["validate"](name,accepted[0] if i else data,data if mixed else None)
            if profile=="k32":
                A["validate"](name,data)
            role="candidate" if mixed else "control"
            if observe:
                check(A["same"](data,accepted[-1]),"observer drift")
                status["observer_pairs"]+=1
            status[role]=r[role]
            status["checked"]+=1
            accepted.append(data)
            if mixed:
                check(r[role]["through_stop_exact"],"answer loss or incomplete recovery")
                if observe:
                    status["sensitive_layers"]=item["counts"]["sensitive_count"]
                    check(status["sensitive_layers"]==4,"missing prefill sensitivity")
        except (KeyError,ValueError,TypeError,AttributeError,IndexError) as err:
            check(i==len(records)-1,"continued after failure")
            # Never report raw exceptions or measurement contents.
            safe=("observer drift","answer loss or incomplete recovery","missing prefill sensitivity")
            status["first_hold"]=dict(index=i,reason=str(err) if str(err) in safe else "invalid evidence")
            break
    status["complete"]=len(records)==4 and not status["first_hold"]
    return status


if __name__=="__main__":
    print(json.dumps(dict(stage=audit_sources(),layout={k:charge(k) for k in MAP},
                          active_tail_bytes={k:prove_writes(k) for k in MAP},launch_allowed=False),
                     sort_keys=True,indent=2))
