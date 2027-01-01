"""Disabled source assembly and offline synthetic checks only."""
import runpy,struct
from pathlib import Path
from hashlib import sha256
D=Path(__file__).resolve().parent
P=D.parents[1]
M,N,K=2048,5120,17408
O=M*N
CANDIDATE='369a7ae55dccc17b343dd7fce91fea45edd1a59a6b9793df076b0e4e57c6a27c'
CONTROL='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca'
LIB='e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
GOLD=('0837867203af3342f540d73942a50a17b68d9e2b622c078a71077f59c60988b1',
      '04f8c51aa7cb01225b67339a0daf0e7193d2459b4af4317798fa9e05e497f597')
NAMES='x codes scales biases dense x32 w32 ref16 ref32 ref_fp ref_y trace16 trace32 trace_fp trace_y plain_y'.split()
SIZE=5120
ARENA=sum((2*M*K,N*K//2,N*K//32,N*K//32,2*N*K,M*64,N*64,8*O,4*O,2*O,4*O,2*O,256,2*O,12*O,2*O))+16*512
INPUTS=('d412647373d75b6e6fe9ee2084f08203389492523c49f39d8bb27eceac10894d', '8e30009c3a6bd5f394216fc3dbb79089fdb4042d092ee04d147f70d3afe3cf89', '24247aad7717abb021c383299c7b0175b4fefb077562d794648502e36af2e19b', 'b588da6e9d4b9a720faa093477cd49d8be1ced842e18c254e1cd326401ba6780', '322f802cc2f07c3a8ef96d18ae6bb4ea7c3cc9f7408ea4ab005e7668dad07566', '6d03c14fbd6d256644195c6d37a9a8516dde62bd3b32608fabb76cecc50c637c', '70e712f1e6cd4a52c1efbf17de55eeab0e62f9c58d95030f887d3a98a8c96d00')
HOST='805b8c768d33eef656a0cb1a5803908fc728671ec083c420bb526a833e17d710'
TRACE='1d0dbcbe7978b3e095b444202b9abbc2fc8d0d978dfdd1ebf2b4f06c2be88d34'
def need(value,label):
    if not value:raise ValueError(label)
def sha(data):return sha256(data).hexdigest()
def module(p,pin):
    need(p.resolve(strict=True)==p and sha(p.read_bytes())==pin,p.name)
    return runpy.run_path(str(p))

def order():
    reg=module(P/'Research/RelayOrder/order.py','bb24693dbdb0c567a17679e88f76d6c926ac44b311cb3f42b10f494c089b979b')
    old=module(P/'Research/OrderControl/compare.py','9ffab6405176576a4ce4b0541b7eb69b8d0b8e4bf4dbfbf81159b6cfcc749075')
    x,b,r=reg['fixture']()
    raw,first=old['fixture']()
    a,w=old['operands'](raw)
    need(struct.pack('<512H',*x)==a and struct.pack('<1024H',*(v for v in b for _ in range(32)))==w,'order')
    need(tuple(r['metal'])==old['GOLD']==GOLD and sha(first)==GOLD[0] and
         old['CONTROL']==CONTROL and old['LIB']==LIB,'prior')
    return x,b,first

# Same bindings 0..5. Diagnostic output only at 6.
ARG=b'uint3 tid [[threadgroup_position_in_grid]]'
TAP=b'device float* witness [[buffer(6)]],\n    '+ARG
UPDATE=b'''                    HotFrag::mma(acc[s][p],acc[s][p+1],av,metal::false_type{},
                                 right[p],right[p+1],metal::true_type{});'''
OBSERVE=UPDATE+b'''
                    if (k+t==0u || k+t==16u || k+t==K-16u) {
                        const uint plane=(k+t==K-16u)?2u:(k+t)/16u;
                        STEEL_PRAGMA_UNROLL
                        for (uint i=0;i<8;++i) {
                            const uint r=base+16*s+row+8*(i>>2);
                            const uint outIndex=(plane*M+r)*N+panel+16*p+col+(i&3u);
                            witness[outIndex]=acc[s][p][i];
                            witness[outIndex+16]=acc[s][p+1][i];
                        }
                    }'''
CHANGES=((b'kernel void cooperative_down(',b'kernel void cooperative_down_trace('),(ARG,TAP),(UPDATE,OBSERVE))
def patch(src,reverse=False):
    for a,b in (reversed(CHANGES) if reverse else CHANGES):
        if reverse:a,b=b,a
        need(src.count(a)==1,'trace anchor')
        src=src.replace(a,b)
    return src
def inverse(src):
    base=patch(src,True)
    need(sha(base)==CANDIDATE and patch(base)==src,'trace identity')
    return base

def mix(v):
    v=((v^(v>>16))*0x7feb352d)&0xffffffff
    v=((v^(v>>15))*0x846ca68b)&0xffffffff
    return v^(v>>16)
def bf(x):
    q=struct.unpack('<I',struct.pack('<f',x))[0]
    return (q+32767+(q>>16&1))>>16
def input_pins():
    """Independent flat-index oracle. Stream matrices through hashes a row at a time."""
    lhs,rhs,_=order()
    hashes=[sha256() for _ in range(7)]
    table=[struct.pack('<64H',*(bf(((mix(64*i+j)%255)-127)/128) for j in range(64))) for i in range(256)]
    for row in range(M):
        a=struct.pack('<32H',*lhs[(row%16)*32:(row%16+1)*32])
        x=a+bytes(64)+struct.pack('<HH',0x3f80,0x3b80)+table[mix(row*272+1)&255][4:]+b''.join(
            table[mix(row*272+g)&255] for g in range(2,272))
        need(len(x)==2*K,'x')
        hashes[0].update(x);hashes[5].update(a)
    def group(s,b,c):
        coeff=struct.pack('<64H',*(bf(s*((c>>(4*j))&15)+b) for j in range(64)))
        return c.to_bytes(32,'little'),struct.pack('<H',bf(s)),struct.pack('<H',bf(b)),coeff
    def pattern(h):
        return group((129+(h&63))/65536,-(128+(h>>2))/8192,
                     sum(mix(8*h+i)<<(32*i) for i in range(8)))
    lut=[pattern(h) for h in range(256)]
    zero=group(1,0,0)
    for n in range(N):
        if n<32:
            b=struct.unpack('<f',struct.pack('<I',rhs[n]<<16))[0]
            row=[group(1,b,0)]+[zero]*271
        elif n<64:
            row=[zero,group(-1 if n&2 else 1,0,49 if n&1 else 17)]+[zero]*270
        else:
            row=[lut[mix(n*272+g+7)&255] for g in range(272)]
        for i,parts in enumerate(zip(*row),1):hashes[i].update(b''.join(parts))
        hashes[6].update(row[0][-1][:64])
    return tuple(h.hexdigest() for h in hashes)

def _render():
    candidate=module(D/'down.py','1cb91ea82bdc107034d424876bf2ba5ff177bed2d7feadf1a636273671202600')
    base=candidate['material']()
    trace=patch(base)
    need(inverse(trace)==base,'inverse')
    lib=module(P/'Research/ReferenceControl/reference.py','225956bea24c0544ff32e178238b2b3b837027f05f0bb1602c4ce693c6839d01')
    host,control=lib['sources']()
    need(sha(control)==CONTROL and sha(host)=='2cade012aff62a84fa83c8b9b0e5c91bc61a20ed3494957fb5861b562b69db4f','control')
    pre=host.split(b'static int capture(U k)')[0]
    for a,b in ((b'if (shape && index==6)',b'if (shape && index==5)'),
                (b'atIndex:binds.size()==5?5:6',b'atIndex:5')):
        need(pre.count(a)==1,'binding')
        pre=pre.replace(a,b)
    x,b,_=order()
    path=D/'body.inc'
    need(path.resolve(strict=True)==path and sha(path.read_bytes())=='4676448e7e943ec88f548c3a5cc8dc36102758f72eeaeef14004b6e34a8dd618','host body')
    body=path.read_text()
    for token,value in (('X',','.join(map(str,x))),('B',','.join(map(str,b))),
                        ('ARENA',str(ARENA)),('FIXED',''.join(INPUTS)),('P0',GOLD[0]),('P1',GOLD[1])):
        key='@'+token+'@'
        need(body.count(key)==1,'host token')
        body=body.replace(key,value)
    return {'capture.mm':pre+body.encode(),'down.metal':base,'trace.metal':trace}

def material():
    result=_render()
    need(list(map(sha,result.values()))==[HOST,CANDIDATE,TRACE],'source hash')
    return result

def review(wire):
    need(type(wire) is bytes and len(wire)==SIZE,'raw size')
    _,_,first=order()
    need(wire[:2048]==first and tuple(sha(wire[i:i+2048]) for i in (0,2048))==GOLD,'order witness')
    entries=tuple(wire[i:i+64].decode('ascii') for i in range(4096,SIZE,64))
    need(all(all(c in '0123456789abcdef' for c in v) and v not in ('0'*64,sha(b'')) for v in entries),'hex')
    need(entries[:7]==INPUTS,'input mismatch')
    need(entries[7:11]==entries[11:15] and entries[15]==entries[10],'plane mismatch')
    need(len(set(entries[:11]))==11,'aliased digest')
    return dict(sha256=sha(wire),digests=dict(zip(NAMES,entries)),reference_order=True,
                host_comparison_committed=True,full_raw_replay=False,eligible=False,timing=False)
