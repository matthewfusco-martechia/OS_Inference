"""Independent CPU reader for the 40-layer affine4 audit format."""
from hashlib import sha256
import json
import re


CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
WIDTHS = {"k32":(32,64),"v32":(64,32)}
ROLES = ("KC","KS","KB","VC","VS","VB")
ROW_BYTES = 48640
PITCH = {8192:9728,32704:33792}


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def stamp(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}",x) and x!="0"*64


def same(a,b):
    return json.dumps(a,allow_nan=False,sort_keys=True)==json.dumps(b,allow_nan=False,sort_keys=True)


def stride(profile,i):
    k,v = WIDTHS[profile]
    return (64,256//k,256//k,64,256//v,256//v)[i%6]


def header(profile,prompt,n,rows):
    check(profile in WIDTHS and stamp(prompt) and type(n) is int and 0<n<=32704 and
          type(rows) is int and rows in (n,n+63),"profile or active length")
    k,v = WIDTHS[profile]
    return f"oscilla-kv-v1|{CHECKPOINT}|{prompt}|{n}|{rows}|40|8|4|{k}|{v}\n".encode()


def mark(profile,prompt,n,rows,planes):
    check(type(planes) is list and len(planes)==240 and all(map(stamp,planes)) and
          len(set(planes))==240,"missing or duplicate plane digest")
    root = digest(header(profile,prompt,n,rows)+("root\n"+"\n".join(planes)+"\n").encode())
    return dict(active_tokens=rows,active_bytes=rows*ROW_BYTES,planes=planes,sha256=root)


def snapshot(profile,prompt,n,pitch,rows,read):
    """Read a single CPU byte view per plane. No stacks of cache tensors."""
    start = header(profile,prompt,n,rows)
    check(type(pitch) is int and n+63<=pitch<=33792,"pitch")
    hashes = []
    for i in range(240):
        width = stride(profile,i)
        data = memoryview(read(i)).cast("B")
        check(len(data)==8*pitch*width,"plane extent")
        h = sha256(start+f"{i//6}|{ROLES[i%6]}|{width}\n".encode())
        for head in range(8):
            lo = head*pitch*width
            h.update(data[lo:lo+rows*width])
        hashes.append(h.hexdigest())
        del data
    return mark(profile,prompt,n,rows,hashes)


def verify(record,profile,prompt,n):
    """Validate exported digests. No data-dependent byte hashes are recomputed without buffers."""
    check(n in PITCH and profile in WIDTHS and stamp(prompt),"unregistered geometry")
    k,v = WIDTHS[profile]
    pre = mark(profile,prompt,n,n,record["prefill"]["planes"])
    final = mark(profile,prompt,n,n+63,record["final"]["planes"])
    check(set(pre["planes"]).isdisjoint(final["planes"]),"duplicated stage")
    expected = dict(schema=1,profile=profile,key=k,value=v,checkpoint=CHECKPOINT,
                    prompt_sha256=prompt,pitch=PITCH[n],prefill=pre,prefix_after_decode=pre["sha256"],
                    final=final)
    check(same(record,expected),"changed KV metadata, prefix or plane list")
    return dict(prompt_rows=n,final_rows=n+63,active_bytes=(n+63)*ROW_BYTES,
                prefill_sha256=pre["sha256"],final_sha256=final["sha256"])


def compare(a,b):
    """Report the first changed plane in the same prompt and arithmetic profile."""
    for key in ("schema","profile","key","value","checkpoint","prompt_sha256","pitch"):
        check(same(a[key],b[key]),"different audit domains")
    for stage in ("prefill","final"):
        for i,(left,right) in enumerate(zip(a[stage]["planes"],b[stage]["planes"],strict=True)):
            check(left==right,f"{stage} changed at layer {i//6} plane {ROLES[i%6]}")
    check(same(a,b),"changed audit identity")
