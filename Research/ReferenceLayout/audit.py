"""Source-only first-query adapter audit. No compiler, runtime, device or binary input."""
from hashlib import sha256
from pathlib import Path
import ast, json, operator, re, runpy, struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CONTROL='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca'
QUERY='883bc144caad5b6a015f5b230925a175f46de32bb66a32f18525a2b738c927f9'
PITCH=5120
M,N=2048,32

def require(ok,why):
    if not ok:raise ValueError(why)

def digest(x):return sha256(x).hexdigest()

def sources(root=ROOT):
    qpath=root/'Research/QueryTile/tile.py'
    require(digest(qpath.read_bytes())==QUERY,'fixture verifier')
    q=runpy.run_path(str(qpath))
    src={k:q['checked'](k,h).decode() for k,h in q['PINS'].items()}
    q['verify_capture'](src)
    generated=runpy.run_path(str(root/'Research/RelayRoles/control.py'))['source']()
    require(digest(generated.encode())==CONTROL,'reference generator')
    capture=src[q['PARITY']+'capture.metal']
    # Registered capture appends one extra newline before the kernel.
    header=generated.split('kernel void reference',1)[0]
    require(digest((header+'\n'+capture).encode())==q['SHADER'],'different fragment header')
    return q,generated,capture,src['Research/RelayRoles/roles.mm']

def host_contract(host):
    compact=''.join(host.split())
    for fragment in (
        'if(shape&&index==6)++index;', 'offset:guard+arg.offsetatIndex:index',
        'setBytes:shapelength:16atIndex:binds.size()==5?5:6',
        'constUshape[]={M,S,k,1};','Ulen=M*S*k/16;',
        'Bufa(d,len*4),b(d,len*4),w(d,S*k*2);',
        'dispatch(queue,ref,1,M/16,32,{{input},{weightsBF,off*2},{f},{u},{a}},shape);',
        'same(a.data(),b.data(),a.n,"prefix");'):
        require(fragment in compact,'host binding or size')
    require(compact.index('same(a.data(),b.data(),a.n,"prefix");')<
            compact.index('same(fp.data<U>()+m*n+col,f.data<U>()+m*S,S*4,"fullvstap");'),
            'first failure scope')

# Small unsigned, non-overflowing integer subset needed by these two source texts.
OPS={ast.Add:operator.add,ast.Mult:operator.mul,ast.BitOr:operator.or_,ast.BitAnd:operator.and_,
     ast.RShift:operator.rshift,ast.Div:operator.floordiv,ast.Mod:operator.mod}

def expr(text):
    def walk(n):
        if isinstance(n,ast.Name):return lambda env:env[n.id]
        if isinstance(n,ast.Constant) and type(n.value) is int and 0<=n.value<2**32:
            return lambda env:n.value
        require(isinstance(n,ast.BinOp) and type(n.op) in OPS,'unsupported expression')
        left,right,fn=walk(n.left),walk(n.right),OPS[type(n.op)]
        def op(env):
            value=fn(left(env),right(env))
            require(0<=value<2**32,'uint overflow')
            return value
        return op
    return walk(ast.parse(re.sub(r'(?<=\d)u\b','',text),mode='eval').body)

def one(text,pattern):
    hits=re.findall(pattern,text)
    require(len(hits)==1,'missing or duplicate expression')
    return hits[0]

def local_map(body,packed):
    names=('row','col','index','out' if packed else 'dest')
    decl={n:expr(one(body,r'const uint '+n+r'\s*=\s*([^;]+);')) for n in names}
    load=[expr(one(body,vec+r'\[i\] = '+buf+r'\[([^\]]+)\];'))
          for vec,buf in zip(('av','b0','b1'),'abb' if packed else 'xww')]
    store=[expr(one(body,('snapshots' if packed else 'prefix')+r'\[([^\]]+)\]\s*=\s*c'+side+r'\[i\];'))
           for side in '01']
    require(body.count('HotFrag::mma(c0,c1,av,metal::false_type{},b0,b1,metal::true_type{});')==1
            and 'vec<float,8> c0(0.f), c1(0.f);' in body,'fragment call')
    if packed:
        require('a = packed + j*768u;' in body and 'b = a + 256u;' in body,'packed base')
    def addresses(lane,i,pitch=PITCH):
        env=dict(lane=lane,i=i,r=0,c=0,M=M,N=N,K=pitch,j=0)
        for name in names:env[name]=decl[name](env)
        raw=[read(env) for read in load]
        if packed:raw=[raw[0],256+raw[1],256+raw[2]]
        return raw,[write(env) for write in store]
    return addresses

def scatter(body):
    # Bind the proof below to the exact affine part of the emitted source.
    text=''.join(body.split())
    for part in ('r=tile.y*16,c=tile.x*32,M=shape.x,N=shape.y,K=shape.z,panels=K/16;',
                 'for(uintj=0;j<panels;++j)', 'if(shape.w){prefix[j*M*N+dest]=c0[i];prefix[j*M*N+dest+16]=c1[i];}',
                 'constuintdest=(r+row+(i>>2)*8)*N+c+col+(i&3);',
                 'av[i]=x[(r+index/16)*K+16*j+index%16];',
                 'b0[i]=w[(c+index/16)*K+16*j+index%16];',
                 'b1[i]=w[(c+16+index/16)*K+16*j+index%16];'):
        require(text.count(part)==1,'affine layout')
    require(text.count('prefix[')==3,'unexpected prefix access') # includes [[buffer(4)]]
    end=0
    for panel in range(PITCH//16):
        for group in range(M//16):
            start=panel*M*N+group*16*N
            require(start==end,'overlap or hole')
            end=start+512
    require(end==M*N*(PITCH//16) and end*4<2**32,'prefix size')
    return end

def compare(generated,capture,raw):
    ref=generated.split('kernel void reference',1)[1].split('kernel void activate',1)[0]
    dense,small=local_map(ref,False),local_map(capture,True)
    words=struct.unpack('<768H',raw)
    # Independent sparse reconstruction from the fixture's flat integer index.
    # Only the first K16 is needed. Never allocate or read model data.
    def mix(x):
        x=((x^(x>>16))*0x7feb352d)&0xffffffff
        x=((x^(x>>15))*0x846ca68b)&0xffffffff
        return x^(x>>16)
    def bf(x):
        n=struct.unpack('<I',struct.pack('<f',x))[0]
        return (n+32767+((n>>16)&1))>>16
    def weight(addr):
        meta=mix(addr//64+98627)
        code=(mix(addr//8+12711111)>>(4*(addr%8)))&15
        return bf(((129+(meta&63))*code-8*(128+((meta>>6)&63)))/65536)
    owners={}
    inputs=set()
    contributors=[[],[]]
    for lane in range(32):
        for i in range(8):
            pos,out=small(lane,i)
            wide,dest=dense(lane,i)
            require(out==dest,'destination drift')
            for side,n in enumerate(dest):
                require(n not in owners,'duplicate destination')
                owners[n]=(lane,i,side)
            for block,(source,actual) in enumerate(zip(pos,wide,strict=True)):
                offset=source-(0,256,512)[block]
                require(0<=offset<256 and source not in inputs,'operand ownership')
                inputs.add(source)
                row,k=divmod(offset,16)
                row+=16 if block==2 else 0
                require(actual==row*PITCH+k,'row pitch or panel')
                x=bf((mix(actual+1234567)%255-127)/128) if block==0 else weight(actual)
                require(x==words[source],'BF16 staging')
                if row==0:
                    contributors[block].append((k,lane,i))
                    for pitch in (16,32,5120,17408):
                        require(dense(lane,i,pitch)[0][block]==k,'pitch dependence')
    require(inputs==set(range(768)) and set(owners)==set(range(512)),'coverage')
    require(owners[0]==(0,0,0) and contributors[0]==contributors[1] and
            sorted(k for k,_,_ in contributors[0])==list(range(16)),'first dot')
    lanes=sorted({lane for _,lane,_ in contributors[0]})
    count=scatter(ref)
    return dict(input_words=len(inputs),local_outputs=len(owners),prefix_words=count,
                prefix_bytes=count*4,first_dot_input_lanes=lanes,first_destination=list(owners[0]))

def audit():
    q,generated,capture,host=sources()
    host_contract(host)
    raw=q['original_tile']()
    result=compare(generated,capture,raw)
    ideal,_=q['scalar'](raw)
    require(ideal[:4]==bytes.fromhex('a023873d'),'first word')
    return dict(result,first_scalar='3d8723a0',control_source=CONTROL,packed_shader=q['SHADER'],
                historical_full_word=None,device_evidence=False,timing_eligible=False)

if __name__=='__main__':print(json.dumps(audit(),sort_keys=True))
