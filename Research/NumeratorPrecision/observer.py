"""Pure diagnostic for the numerator-only frozen layer-zero observer."""
import hashlib,re,struct,math
Q=20971520
KV=4194304
INPUT=67108864
OUTPUT=93323264
HEADS=(0,4,5,39)
PADDING=b'\xff'*3072
FLOOR=0xff7fffff
def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,*where):
    if not x:raise ValueError(where)
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def num(u):return struct.unpack('<f',struct.pack('<I',u))[0]
def f(x):return num(bits(x))
def bf(x):
    n=bits(x)
    return (n+32767+((n>>16)&1))>>16
SCALE=bits(f(128**-.5)*f(1.44269504089))
def pin(x):
    return type(x) is str and re.fullmatch('[a-f0-9]{64}',x) and x not in (sha(b''),'0'*64)
def coord(c,p):
    r,a=divmod(p//2,5120)
    return dict(chunk=c,row=2048*c+r,head=a//128,channel=a%128,byte=p)
def first(c,a,b):
    need(len(a)==len(b),'width')
    for k in range(0,len(a),65536):
        x,y=bytes(a[k:k+65536]),bytes(b[k:k+65536])
        if x!=y:return coord(c,k+next(i for i in range(len(x)) if x[i]!=y[i]))
    return None

def positions():
    for c in range(2):
        for tile in (0,31):
            base=2048*c+64*tile
            for h in HEADS:
                for r in range(base,base+64):
                    for slot in range(3):
                        yield c,r,h,slot,base+(slot-1)*32

def record(block,key,prev,context):
    c,r,h,slot,k=key
    def ok(v,msg):need(v,msg,key)
    ok(len(block)==3072,'record')
    if k<0:
        ok(block==PADDING,'missing slab poison')
        return None
    u=struct.unpack('<768I',block)
    a=struct.unpack('<768f',block)
    ok(u[:8]==(0x61363257,c,r,h,k,int(slot>0),slot,h//5),'position')
    ok(u[15]==SCALE and block[752*4:]==PADDING[:64],'scale/padding')
    if slot!=2:
        ok(u[14]==0xffffffff and block[624*4:]==PADDING[:576],'unused final')
    ok(all(map(math.isfinite,a[8:14]+a[15:624])),'finite')
    if k==0:
        ok(u[8]==FLOOR and u[10:13]==(0,0,0) and not any(u[112:240]),'initial state')
    elif slot:
        ok(prev is not None and (u[8],u[11])==(prev[9],prev[13]) and u[112:240]==prev[496:624],'carry link')
    ok(a[9]==max(a[8],max(a[48:80])) and 0<=a[10]<=1 and a[13]>0,'max/factor')
    ok(u[12]==bits(a[10]*a[11]),'denominator rescale')
    if a[8]==a[9]:ok(a[10]==1,'unchanged max')
    for i in range(32):
        if k+i>r:
            ok(u[48+i]==FLOOR and u[80+i]==0,'causal mask')
        else:
            ok(u[48+i]==u[16+i] and 0<=a[80+i]<=1,'visible')
            if a[48+i]==a[9]:ok(a[80+i]==1,'peak')
    for i in range(128):
        ok(u[240+i]==bits(a[112+i]*a[10]),'rescale')
    if k>r:ok(u[13]==u[12] and a[240:368]==a[368:496]==a[496:624],'fully masked')
    elif k+16>r:ok(a[368:496]==a[496:624],'masked right')
    if slot==2:
        ok(math.isfinite(a[14]) and a[14]>0 and all(map(math.isfinite,a[624:752])),'final finite')
        for i in range(128):
            ok(u[624+i]==bits(a[496+i]*a[14]),'normalization')
            ok(context[i]==bf(a[624+i]),'store')
    return u

def two(h,initial,final,stimulus):
    # Chunk zero row one. Only keys 0,1 contribute; no prior visible slab.
    p=initial[80:82]
    t=tuple(x&0xffffe000 for x in p)
    den=bits(num(p[0])+num(p[1]))
    rcp=bits(1/num(den))
    vals=[]
    for k in (0,1):
        v=struct.unpack_from('<128H',stimulus,Q+KV+256*(8*k+h//5))
        vals.append([num(i<<16) for i in v])
    need(all(map(math.isfinite,vals[0]+vals[1])),'V',h)
    def calc(words,i):
        return bits(num(words[0])*vals[0][i]+num(words[1])*vals[1][i])
    def diff(x,y):
        d=[i for i in range(128) if x[i]!=y[i]]
        return dict(count=len(d),first=d[0] if d else None)
    predicted=tuple(calc(t,i) for i in range(128))
    wide=tuple(calc(p,i) for i in range(128))
    def output(z):return tuple(bf(num(n)*num(rcp)) for n in z)
    obs=tuple(bf(num(n)) for n in final[624:752])
    rounded,full=output(predicted),output(wide)
    # Distinct predicted contexts identify informative channels even on an exact probe.
    j=next((i for i in range(128) if rounded[i]!=obs[i]),None)
    if j is None:j=next((i for i in range(128) if rounded[i]!=full[i]),None)
    example=None if j is None else dict(channel=j,k16=initial[368+j],k32=initial[496+j],
                 trailing16=final[368+j],trailing32=final[496+j],predicted=predicted[j],
                 full=full[j],rtz=rounded[j],observed=obs[j])
    return dict(head=h,example=example,probability=p,numerator=t,denominator=initial[13],denominator_cpu=den,
                reciprocal=final[14],reciprocal_cpu=rcp,
                k16=diff(predicted,initial[368:496]),k32=diff(predicted,initial[496:624]),
                trailing16=diff(predicted,final[368:496]),trailing32=diff(predicted,final[496:624]),
                rtz_bf16=diff(rounded,obs),full_bf16=diff(full,obs),
                distinguish=diff(rounded,full))

def trace(blob,contexts,stimulus):
    need(len(blob)==9437184,'trace extent')
    prior=None
    sampled=[]
    used=0
    for j,key in enumerate(positions()):
        c,r,h,slot,k=key
        if slot==0:prior=None
        ctx=struct.unpack_from('<128H',contexts[c],256*((r%2048)*40+h)) if slot==2 else None
        u=record(blob[3072*j:3072*(j+1)],key,prior,ctx)
        if u is not None:used+=1
        if r==1 and slot==2:sampled.append(two(h,prior,u,stimulus))
        prior=u
    need(used==2816 and len(sampled)==4,'coverage')
    return dict(records=used,poison_slots=256,linked_words=131072,two_key=sampled)

def observe(wire,stimulus,*,input_sha,stock_ctx_sha,strict_ctx_sha,stock=None,strict=None):
    need(type(wire) is bytes and len(wire)==OUTPUT,'output')
    need(type(stimulus) is bytes and len(stimulus)==INPUT and sha(stimulus)==input_sha,'input')
    view=memoryview(wire)
    sections=tuple(view[i*Q:(i+1)*Q] for i in range(4))
    result=dict(output_sha=sha(wire),input_sha=input_sha,context_sha=list(map(sha,sections)),
                acceptance=False,timing=False,mlx_trace=False)
    for c in range(2):
        fault=first(c,sections[c],sections[c+2])
        need(fault is None,'plain vs observed',fault)
    for name,refs,pins in [('stock',stock,stock_ctx_sha),('strict',strict,strict_ctx_sha)]:
        need(type(pins) is tuple and len(pins)==2 and all(map(pin,pins)),name,'pins')
        need(refs is None or (type(refs) is tuple and len(refs)==2),name,'refs')
        for c in range(2):
            equal=pins[c]==result['context_sha'][c]
            item=dict(equal=equal,reference=pins[c],localized=refs is not None)
            if refs is not None:
                b=refs[c]
                need(type(b) is bytes or (type(b) is memoryview and b.format=='B' and b.ndim==1 and
                     b.c_contiguous and type(b.obj) is bytes),name,'immutable')
                need(len(b)==Q and sha(b)==pins[c],name,'binding')
                item['first']=first(c,sections[c],b)
            result.setdefault(name,[]).append(item)
    result.update(trace(view[4*Q:],sections,stimulus))
    return result
