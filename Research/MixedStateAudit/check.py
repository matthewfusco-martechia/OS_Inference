"""Pinned K32 controls and a separate logical state domain for mixed precision."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1]/"Review"
EVIDENCE = REVIEW/"docs/prefill/project-cycle2/evidence"
PARENT = HERE.parent/"LongContextRecovery"
N, FINAL, PITCH = 32704, 32767, 33792
CONTROL, MIXED = "k32", "k32-vbf4"
LAYERS = (5,15,25,35)
ROW_BYTES = {CONTROL:48640,MIXED:54528}
SOURCES = {
    PARENT/"review.py": "d2ab5610af4242e497c67c7ef045fb89d1506e2b91412c02e6a83e6e021d83d0",
    REVIEW/"Research/ProjectActiveKV/logical.py": "107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634",
}
# Two independent archived observations for each already scored question.
CONTROLS = {
    "baseline":("audit-k32-01",1,
        "87ff19acb5dde869d174922e913918fb1674bddf4a3c7303871a70471ee4c63d",
        "89fdb7b41a26808f94fb0be8597adc46aed62e117cbacb0f7c2c4cee1e38b221"),
    "held_out_dictionary":("lh-01",0,
        "3648b6e8f139ff46cb05e9db6e521f03cd4e3bde0a0dace1c5adeb92ddfe4283",
        "38a81d37bd3956e508389707af96a8e2dcb35686560cd778b095a5b2678183b7"),
    "original":("choice-01",2,
        "5db8ee19d4c2371697d8be5482ed4104e1305377633d5c1499fb48b34152df28",
        "30c05bb08a608408d69a5e482868bfcd3e47b5e68f31b615ebfc5160d837cea9"),
    "sham":("choice-01",0,
        "563103a28c923d6fb864bdd103fb7638672e42c8900de77e64977875d9e5dab4",
        "dfc01f7580eed3b83a8989d41118674f1088ef0a7cca387e3479aef2ddfdab64"),
    "exchange":("choice-01",4,
        "ce20beafaa2d5fa369dce87f9865e37eea67fb0ba0ecab0d6859275c89c0cfc4",
        "f10717d5654ca85894fa34eaba64c2e198fd8b269270e3c850757a5da7ce4f9f"),
}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def pinned(path,pin):
    require(path.resolve()==path and path.is_file(),"missing or redirected dependency")
    data = path.read_bytes()
    require(digest(data)==pin,"changed dependency")
    return data


def trusted(path):
    pinned(path,SOURCES[path])
    return runpy.run_path(str(path))


R,V1 = map(trusted,SOURCES)
CHECKPOINT = V1["CHECKPOINT"]
same = V1["same"]


def mapping(profile):
    """Descriptor, real tensor (-1 for empty), layer, role, bytes per head-row, dtype."""
    require(profile in ROW_BYTES,"unknown profile")
    result = []
    t = 0
    for layer in range(40):
        selected = profile==MIXED and layer in LAYERS
        roles = ("KC","KS","KB","VD","-","-") if selected else V1["ROLES"]
        sizes = (64,8,8,256,0,0) if selected else (64,8,8,64,4,4)
        for role,size in zip(roles,sizes):
            dtype = "-" if size==0 else "u32" if role in ("KC","VC") else "bf16"
            result.append((len(result),t if size else -1,layer,role,size,dtype))
            t += int(bool(size))
    require(sum(e[4]*8 for e in result)==ROW_BYTES[profile],"layout total")
    return result


def line(entry):
    return ("|".join(map(str,entry))+"\n").encode()


def layout_hash(profile):
    return digest(b"".join(map(line,mapping(profile))))


def owner_check(profile,descriptors,before,after):
    """Local CPU geometry simulation only. No addresses or object identities in receipts."""
    spec = mapping(profile)
    mapped = R["L"]["check_maps"](profile,descriptors)
    require(len(before)==len(after)==sum(e[1]>=0 for e in spec),"wrong owner count")
    seen = set()
    for d,t,_,_,width,dtype in spec:
        if t<0:
            continue
        owner,*info = before[t]
        current,*again = after[t]
        cols = width//(4 if dtype=="u32" else 2)
        require(owner is current and owner is not None and id(owner) not in seen,"owner changed or repeated")
        seen.add(id(owner))
        expected = [*descriptors[d],dtype,[1,8,PITCH,cols],[PITCH*cols,cols,1]]
        require(same(info,expected) and same(again,expected),"unstable no-copy view")
    return mapped


def dense_tail(before,after):
    """One VD head for the 63 future writes, without any inactive padding."""
    require(len(before)==len(after)==63*256 and not any(before),"dirty destination")
    for off in range(0,len(before),256):
        require(any(int.from_bytes(after[j:j+2],"little") & 0x7fff
                    for j in range(off,off+256,2)),"unwitnessed head row")
    for j in range(0,len(after),2):
        require((int.from_bytes(after[j:j+2],"little") & 0x7f80)!=0x7f80,"non-finite dense tail")
    return digest(after)


def header(profile,prompt,rows):
    if profile==CONTROL:
        return V1["header"](CONTROL,prompt,N,rows)
    require(profile==MIXED and rows in (N,FINAL) and V1["stamp"](prompt),"mixed scope")
    return f"oscilla-mixed-v1|{CHECKPOINT}|{prompt}|{N}|{rows}|{PITCH}|{layout_hash(profile)}\n".encode()


def prefix(profile,prompt,rows,entry):
    d,t,layer,role,width,_ = entry
    require(mapping(profile)[d]==entry and t>=0,"unmapped plane")
    if profile==CONTROL or (rows==N and d<33):
        return header(CONTROL,prompt,rows)+f"{layer}|{role}|{width}\n".encode()
    return header(profile,prompt,rows)+line(entry)


def plane_hash(profile,prompt,rows,entry,data):
    """Independent byte oracle. Borrow one complete physical plane at a time."""
    h = sha256(prefix(profile,prompt,rows,entry))
    view = memoryview(data).cast("B")
    size = entry[4]
    require(len(view)==8*PITCH*size,"plane extent")
    for head in range(8):
        off = head*PITCH*size
        h.update(view[off:off+rows*size])
    return h.hexdigest()


def mark(profile,prompt,rows,planes):
    require(type(planes) is list and len(planes)==sum(e[1]>=0 for e in mapping(profile))
            and all(map(V1["stamp"],planes)) and len(set(planes))==len(planes),"plane set")
    root = digest(header(profile,prompt,rows)+b"root\n"+b"".join((s+"\n").encode() for s in planes))
    return dict(active_tokens=rows,active_bytes=rows*ROW_BYTES[profile],planes=planes,sha256=root)


def anchors():
    """Read only the ten pinned historical result records and the frozen answer metadata."""
    scores = R["controls"]()
    require(tuple(CONTROLS)==R["FIRST"],"anchor order")
    result = {}
    for name,(study,start,*pins) in CONTROLS.items():
        entry = scores[name]
        for index,pin in enumerate(pins,start):
            row = json.loads(pinned(EVIDENCE/study/"data"/f"{index:02d}.result.json",pin))
            kv,ids = row["active_kv"],row["token_ids"]
            require(R["stamp"](ids)==entry["ids"] and row["reused_tokens"]==0 and
                    row["native_active_rows"]==FINAL and row["kv_allocated_bytes"]==48640*PITCH,
                    "control identity")
            V1["verify"](kv,CONTROL,entry["prompt"],N)
            if name in result:
                V1["compare"](kv,result[name]["kv"])
                require(ids==result[name]["ids"],"paired IDs")
            result[name] = dict(kv=kv,ids=ids,score=entry)
    return result


def _validate(profile,record,ref):
    require(type(record) is dict and set(record)=={"state","ids"},"result keys")
    s,ids = record["state"],record["ids"]
    sha = R["stamp"](ids)
    prompt = ref["score"]["prompt"]
    a,b = [mark(profile,prompt,n,s[k]["planes"]) for n,k in ((N,"prefill"),(FINAL,"final"))]
    require(set(a["planes"]).isdisjoint(b["planes"]),"copied phase")
    expected = dict(schema=1,profile=profile,checkpoint=CHECKPOINT,prompt_sha256=prompt,
                    predictions_sha256=sha,map_sha256=layout_hash(profile),pitch=PITCH,
                    descriptors=240,tensors=len(a["planes"]),mapped_bytes=PITCH*ROW_BYTES[profile],
                    cursor=FINAL,callbacks=64,owner_passes=2,dense_written_heads=2016 if profile==MIXED else 0,
                    prefill=a,prefix_after_decode=a["sha256"],final=b)
    require(same(s,expected),"state metadata, prefix or aggregate drift")
    if profile==CONTROL:
        require(ids==ref["ids"] and same(a,ref["kv"]["prefill"]) and same(b,ref["kv"]["final"]),
                "archived K32 control drift")
    else:
        require(a["planes"][:33]==ref["kv"]["prefill"]["planes"][:33],"comparable prompt drift")
        legacy = set(ref["kv"]["prefill"]["planes"]+ref["kv"]["final"]["planes"])
        require(legacy.isdisjoint(a["planes"][33:]+b["planes"]),"legacy hash under mixed framing")
    return R["answer"](ref["score"],ref["ids"],ids,prompt)


def validate(name,control,candidate=None):
    """Extra state and answer veto after authenticated primary replay. No release decision."""
    try:
        require(name in CONTROLS,"unknown case")
        ref = anchors()[name]
        report = dict(name=name,control=_validate(CONTROL,control,ref),candidate=None,
                      launch_allowed=False,release_qualified=False)
        if candidate is not None:
            report["candidate"] = _validate(MIXED,candidate,ref)
        return report
    except (KeyError,TypeError,IndexError,AttributeError) as e:
        raise ValueError("malformed measurement") from e


if __name__=="__main__":
    result = {}
    for name,entry in anchors().items():
        r = entry["kv"]
        result[name] = dict(prompt=r["prompt_sha256"],ids=entry["score"]["ids"],
                            prefill=r["prefill"]["sha256"],final=r["final"]["sha256"])
    print(json.dumps(dict(anchors=result,maps={p:layout_hash(p) for p in ROW_BYTES},
                          launch_allowed=False),sort_keys=True,indent=2))
