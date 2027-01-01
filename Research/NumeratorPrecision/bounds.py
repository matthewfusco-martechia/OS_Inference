"""Pure supplemental diagnostics. Requires independent 125 and 126 replay."""
from hashlib import sha256
import struct,re
HEADS=(0,4,5,39)
Q=20971520
def sha(b):return sha256(b).hexdigest()
def need(ok,*why):
    if not ok:raise ValueError(why)
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def f(x):return struct.unpack('<f',struct.pack('<f',x))[0]

def locations():
    # Invert the flattened sink62 output offset, independent of positions().
    for i in range(3072):
        group,slot=divmod(i,3)
        block,row=divmod(group,64)
        c,block=divmod(block,8)
        tail,rank=divmod(block,4)
        first=2048*c+1984*tail
        yield 83886080+i*3072,(c,first+row,HEADS[rank],slot,first-32+32*slot)

def denominator(values,seed):
    # Four adjacent values per lane reduced pairwise. XOR 1 and XOR 8
    # combine adjacent groups of 4 then 8. Two sequential fragment adds.
    need(len(values)==32,'probability width')
    for start in (0,16):
        v=values[start:start+16]
        while len(v)>1:v=[f(a+b) for a,b in zip(v[::2],v[1::2])]
        seed=f(seed+v[0])
    return seed

def inspect_record(block,key):
    c,r,h,s,k=key
    if k<0:
        need(block==b'\xff'*3072,'absent',key)
        return None
    u=struct.unpack('<768I',block)
    x=struct.unpack('<768f',block)
    need(u[:8]==(0x61363257,c,r,h,k,int(s!=0),s,h//5),'geometry',key)
    need(0<=x[11]<=k and 0<=x[12]<=x[11] and 1<=x[13]<=min(k+32,r+1),'mass range',key)
    need(all(0<=v<=1 for v in x[80:112]),'mass',key)
    den=denominator(x[80:112],x[12])
    need(bits(den)==u[13],'denominator',key)
    if s==2:return u[14]-bits(1/den)
    return None

def first_token(context,v):
    need(len(context)==10240 and len(v)==2048,'first token')
    for head in range(40):
        a=head*256
        b=head//5*256
        lhs=struct.unpack_from('<128H',context,a)
        rhs=struct.unpack_from('<128H',v,b)
        for i,(x,y) in enumerate(zip(lhs,rhs)):
            # +0 accumulator may lose the sign of -0.
            need((y&0x7f80)!=0x7f80 and (x==y or (y==0x8000 and x==0)),'first V',head,i)

def policy(actual,stock,strict):
    for pair in (stock,strict):
        need(type(pair) is tuple and len(pair)==2 and all(type(n) is str and
             re.fullmatch('[a-f0-9]{64}',n) and n not in ('0'*64,sha(b'')) for n in pair),'pins')
    need(len(set(stock+strict))==4,'ambiguous targets')
    need(actual[:2]==actual[2:] and len(actual)==4,'plain/observed')
    return tuple(actual[:2])==stock

def audit(wire,stimulus,*,review125,review126,stock_ctx_sha,strict_ctx_sha):
    need(type(wire) is bytes and len(wire)==93323264 and sha(wire)==review125['output_sha'],'wire')
    need(type(stimulus) is bytes and len(stimulus)==67108864 and sha(stimulus)==review125['input_sha'],'input')
    view=memoryview(wire)
    actual=[sha(view[i*Q:(i+1)*Q]) for i in range(4)]
    matched=policy(actual,stock_ctx_sha,strict_ctx_sha)
    need(actual==review125['context_sha'] and all(tuple(item['reference'] for item in review125[name])==pins
         for name,pins in [('stock',stock_ctx_sha),('strict',strict_ctx_sha)]),'125 refs')
    first_token(view[:10240],stimulus[25165824:25167872])
    rcps=[]
    for pos,key in locations():
        delta=inspect_record(view[pos:pos+3072],key)
        if delta:rcps.append((key,delta))
    rows=review126['rows']
    need(tuple(x['head'] for x in rows)==HEADS,'head order')
    for z in rows:
        need(z['consistent125'] is True and z['den_equal'] is True and z['rcp_equal'] is True and
             z['rtz_carry_differences']==[0]*4 and z['differences']['rtz']==0,'two-key discrepancy',z['head'])
    return dict(stock_equal=matched,reciprocal_differences=len(rcps),first_reciprocal=next(iter(rcps),None),
                first_token_words=5120,denominators=2816,three_way=any(z['triple']>0 for z in rows),
                acceptance=False,timing=False)
