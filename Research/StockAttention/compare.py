"""Offline comparison of immutable stock snapshots with the synthetic native target."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack
import runpy

ROOT=Path(__file__).resolve().parent.parent
CAP=9728
M=2048
INNER=M*8*256
SIZE=120*(1<<20)+2*CAP*8*144
SOURCE='0b99cfe50f79dc2f2eaf25ee82ea5aedfe0a3acb21a812195f702c252767705e'
DENSE='6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed'
TARGET='1e460aad95a8b96acfd4d839233c408f3b37174b5c095857714eb7e5a9a99f6c'


def need(ok,label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def pinned(path,h):
    need(path.resolve(strict=True)==path and sha(path.read_bytes())==h,'source drift')
    return runpy.run_path(str(path))


O=pinned(ROOT/'CausalPV/oracle.py',SOURCE)


def from_bf16(bits):
    return unpack('<f',pack('<I',bits<<16))[0]


def bits(x):
    u=unpack('<I',pack('<f',x))[0]
    need(u&0x7f800000!=0x7f800000,'nonfinite')
    return (u+32767+((u>>16)&1))>>16


def integer(x):
    need(abs(x-round(x))<.499,'quantizer ambiguity')
    return round(x)


@lru_cache(maxsize=128)
def encode(row):
    """Both groups of one actual 128-channel row. Reject out-of-fixture ranges."""
    values=list(map(from_bf16,unpack('<128H',row)))
    codes,scales,biases=[],[],[]
    for g in (values[:64],values[64:]):
        lo,hi=min(g),max(g)
        need((lo,hi) in ((-8,7),(-3,1)),'unsupported range')
        delta=lo/integer(15*lo/(hi-lo))
        codes.extend(min(15,integer((x-lo)/delta)) for x in g)
        scales.append(bits(delta))
        biases.append(bits(lo))
    packed=bytes(x+16*y for x,y in zip(codes[::2],codes[1::2]))
    return packed, pack('<HH',*scales), pack('<HH',*biases)


@lru_cache(maxsize=128)
def expand(codes,scales,biases,early=False):
    a,b=map(lambda raw:list(map(from_bf16,unpack('<HH',raw))),(scales,biases))
    def elem(c):
        code=(codes[c//2]>>(4*(c&1)))&15
        v=code*a[c//64]
        return bits((from_bf16(bits(v)) if early else v)+b[c//64])
    return pack('<128H',*(elem(c) for c in range(128)))


def append(planes,live,start):
    need(len(live)==INNER and start in (0,M),'live size')
    for r in range(M):
        for h in range(8):
            p=(r*8+h)*256
            idx=h*CAP+start+r
            for plane,raw in zip(planes,encode(live[p:p+256]),strict=True):
                w=len(raw)
                plane[idx*w:(idx+1)*w]=raw


def history(planes,early=False):
    c,s,b=planes
    for r in range(M):
        for h in range(8):
            i=h*CAP+r
            yield expand(bytes(c[i*64:i*64+64]),bytes(s[i*4:i*4+4]),bytes(b[i*4:i*4+4]),early)


def expected():
    """Stream pieces in wire order. Retain physical head-major capacity across calls."""
    stream=O['blocks']()
    planes=[bytearray(CAP*8*w) for w in (64,4,4)*2]
    digest=sha256()
    for ch in (0,1):
        q,k,v=next(stream),next(stream),next(stream)
        for block in (q,k,v):
            digest.update(block)
        yield ch,'Q',q
        for i,(tag,operand) in enumerate((('K',k),('V',v))):
            live=operand[-INNER:]
            append(planes[3*i:3*i+3],live,ch*M)
            yield ch,'live'+tag,live
        for i,(tag,operand) in enumerate((('K',k),('V',v))):
            if ch:
                old=b''.join(history(planes[3*i:3*i+3]))
                need(operand[:INNER]==old,'native expansion '+tag)
            yield ch,'dense'+tag,operand
        yield ch,'context',b''.join(O['context'](r) for r in range(ch*M,(ch+1)*M))
        for name,plane in zip(('KC','KS','KB','VC','VS','VB'),planes,strict=True):
            yield ch,name,bytes(plane)
    need(digest.hexdigest()==DENSE,'oracle input')


def inspect_piece(ch,tag,actual,gold):
    need(len(actual)==len(gold),'truncated')
    if actual==gold:
        return None
    # Compare blocks first to keep a late mismatch cheap.
    for start in range(0,len(gold),4096):
        if actual[start:start+4096]!=gold[start:start+4096]:
            break
    i=next(j for j in range(start,min(start+4096,len(gold))) if actual[j]!=gold[j])
    if tag in ('KC','VC'):
        j=i
        if (actual[j]&15)==(gold[j]&15):
            shift=4
        else:
            shift=0
        idx,col=divmod(i*2+shift//4,128)
        h,row=divmod(idx,CAP)
        got,want=(x[j]>>shift&15 for x in (actual,gold))
    else:
        j=i//2
        got,want=(int.from_bytes(x[2*j:2*j+2],'little') for x in (actual,gold))
        if tag in ('KS','KB','VS','VB'):
            idx,group=divmod(j,2)
            h,row=divmod(idx,CAP)
            col=64*group
        else:
            heads=40 if tag in ('Q','context') else 8
            row,j=divmod(j,128*heads)
            h,col=divmod(j,128)
            if not tag.startswith('dense'):
                row+=ch*M
    return dict(chunk=ch,field=tag,row=row,head=h,channel=col,got=got,expected=want)


WIRE='5e8cc03a81f83b5b42db94338ff24480b7361baf8705a40710849db2a740cb2a'
NATIVE=dict(input=DENSE,output=TARGET,size=93323264,
            metal='2fd9aeb528c9bab8771579a724c1a90884f87ae72d2b3f89ec86099f20dc2e33',
            host='ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac',
            library='feb463f97ddce856c03b35cb4553de40e522b88a1a666857d4d3ec15a7ab2312',
            binary='3cdff9b0c0430acb89bdae1dfedbee48da0f9fe4dc51a58815015f017e202fc8')


def observer(native):
    """Use the independently authenticated att64 metadata supplied by the reviewer."""
    need(type(native) is dict and type(native.get('size')) is int and native==NATIVE,'native identity')
    need(NATIVE['input']==O['INPUT_SHA'] and NATIVE['size']==O['OUTPUT'],'observer dimensions')
    n=0
    d=sha256()
    for chunk in O['reference']():
        d.update(chunk)
        n+=len(chunk)
    need(n==NATIVE['size'] and d.hexdigest()==NATIVE['output'],'native arithmetic target')


def canonical(plane,width,end):
    """One role in token-major active order, with absolute row then KV head."""
    h=sha256()
    for r in range(end):
        for head in range(8):
            i=(head*CAP+r)*width
            h.update(plane[i:i+width])
    return h.hexdigest()


def inspect(raw,*,stock_sha,native):
    """Report first disagreement per field in wire order. Any disagreement vetoes."""
    observer(native)
    need(type(raw) is bytes and len(raw)==SIZE and sha(raw)==stock_sha,'capture identity')
    view=memoryview(raw)
    mismatch=[]
    offset=0
    canonical_hashes=[{},{}]
    inputs=sha256()
    predicted=sha256()
    for ch,tag,gold in expected():
        predicted.update(gold)
        actual=view[offset:offset+len(gold)]
        difference=inspect_piece(ch,tag,actual,gold)
        if difference:
            mismatch.append(difference)
        if tag in ('Q','denseK','denseV'):
            inputs.update(actual)
        if tag in ('KC','KS','KB','VC','VS','VB'):
            width=64 if tag.endswith('C') else 4
            canonical_hashes[ch][tag]=canonical(actual,width,(ch+1)*M)
        offset+=len(gold)
    need(offset==SIZE and predicted.hexdigest()==WIRE,'target drift')
    need((not mismatch)==(stock_sha==WIRE),'coverage')
    need((inputs.hexdigest()==DENSE)==
         (not any(m['field'] in ('Q','denseK','denseV') for m in mismatch)),'input coverage')
    return dict(exact=not mismatch,first=mismatch[0] if mismatch else None,issues=mismatch,
                input_sha256=inputs.hexdigest(),stock_sha256=stock_sha,active=canonical_hashes,
                launch_allowed=False,credit=False)


def check(raw,*,stock_sha,native):
    report=inspect(raw,stock_sha=stock_sha,native=native)
    if not report['exact']:
        raise ValueError(report)
    return report
