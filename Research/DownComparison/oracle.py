"""Optional one-pass synthetic operand hash regeneration. No external packages, IO of evidence or CLI."""
from hashlib import sha256
from pathlib import Path
from struct import pack
HERE=Path(__file__).resolve().parent
FIXTURE=HERE.parent/'RelayRoles/fixture.hpp'
HOST=HERE/'body.inc'
SEED_WORDS=2048*5120
GROUPS=5120*17408//64
SIZES=(2*SEED_WORDS,GROUPS*32,GROUPS*2,GROUPS*2,GROUPS*128)

def need(v,label):
    if not v:raise ValueError(label)
def _pins():
    for p,h in ((FIXTURE,'56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84'),
                (HOST,'877ebbf1ae0ad1dbe9dd9f1ff9e3f016e3bf9b9788db7a20335e3f2c0d9c5a39')):
        need(p.resolve(strict=True)==p and sha256(p.read_bytes()).hexdigest()==h,'source')
def _mix(v):
    z=(v^(v>>16))*0x7feb352d & 0xffffffff
    z=(z^(z>>15))*0x846ca68b & 0xffffffff
    return z^(z>>16)

def _bf(n,f):
    """Signed n * 2**-f, ordinary finite BF16 domain only. Zero is positive."""
    if n==0:return 0
    sign=0x8000 if n<0 else 0
    n=abs(n)
    shift=n.bit_length()-8
    if shift>0:
        a,b=divmod(n,1<<shift)
        mant=a+int(2*b>(1<<shift) or (2*b==(1<<shift) and a%2))
    else:mant=n<<-shift
    # Include the hidden 1. A rounded 256 carries into the exponent directly.
    return sign|((126+shift+7-f)*128+mant)

def _entry(key):
    s=129+key%64
    b=-(128+key//64)
    values=[pack('<H',_bf(s*q+8*b,16)) for q in range(16)]
    table=tuple(bytes(values[(x>>bits)&15][byte] for x in range(256))
                for bits in (0,4) for byte in (0,1))
    return pack('<H',_bf(s,16)),pack('<H',_bf(b,13)),table

def _seed(start,count):
    lut=[pack('<H',_bf(n-127,7)) for n in range(255)]
    return b''.join(lut[_mix(i+5*1234567)%255] for i in range(start,start+count))

def _chunk(start,count,tables):
    codes,scales,biases,dense=[bytearray() for _ in range(4)]
    tmp=bytearray(128)
    for g in range(start,start+count):
        key=_mix(g+7*98627)&4095
        if key not in tables:tables[key]=_entry(key)
        s,b,table=tables[key]
        scales.extend(s);biases.extend(b)
        base=g*8+7*12711111
        raw=pack('<8I',*(_mix(i) for i in range(base,base+8)))
        codes.extend(raw)
        for j,t in enumerate(table):tmp[j::4]=raw.translate(t)
        dense.extend(tmp)
    return codes,scales,biases,dense

def _stream(seed_words,groups):
    h=[sha256() for _ in range(5)]
    counts=[0]*5
    for i in range(0,seed_words,8192):
        data=_seed(i,min(8192,seed_words-i))
        counts[0]+=len(data);h[0].update(data)
    tables={}
    for g in range(0,groups,1024):
        for j,payload in enumerate(_chunk(g,min(1024,groups-g),tables),1):
            counts[j]+=len(payload);h[j].update(payload)
    return tuple(counts),tuple(x.hexdigest() for x in h)

def regenerate():
    """Caller-controlled full pass. Returns five lowercase hex hashes in 257 slot order."""
    _pins()
    sizes,pins=_stream(SEED_WORDS,GROUPS)
    need(sizes==SIZES and len(set(pins))==5,'size or collision')
    return pins

def compare(raw,pins):
    """Compare only against an independently authenticated five-hash tuple."""
    need(type(raw) is bytes and len(raw)==2304,'wire')
    need(type(pins) is tuple and len(pins)==len(set(pins))==5 and
         all(type(x) is str and len(x)==64 and all(ch in '0123456789abcdef' for ch in x)
             and x not in ('0'*64,sha256(b'').hexdigest()) for x in pins),'input pins')
    for i,pin in enumerate(pins,5):
        need(raw[1536+32*i:1536+32*(i+1)].hex()==pin,'operand mismatch slot '+str(i))
    return dict(operand_slots=[5,6,7,8,9],reference_outputs_pinned=False,eligible=False)
