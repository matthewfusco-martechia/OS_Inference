"""Offline projection of externally authenticated 94 and 97 wires. Pure, no capture lookup."""
from hashlib import sha256
import re

SERVICE_HOST='976319c8c41de7ae875923ae21afa31aa45134ba968d9a8dc5015e1e2832fb75'
READER='a8fd947d20ffaf8d16d2a871c8bbf6743b7319c84bccc6e85403a1a3dec59b33'
PROBE='27f6d89c654e056db7a7fb308f8ef9674e66f181d9c2e5807f84d03e0635ef3b'
M,HEADS,CAP=2048,8,9728
SERVICE_SIZE,INPUT_SIZE,STOCK_SIZE=261101056,58720256,148242432
HEADER=88*64
# Allocation ordinals inside a service node, in emitted order.
RAW=(('rq',4),('rk',5),('v',3),('dk',9),('dv',10),('context',11),
     ('codes',6),('scales',7),('biases',8))
PLANES=(('codes',64),('scales',4),('biases',4))
NO_CLAIMS=dict(hidden_verified=False,model=False,timing=False)

def need(ok,reason):
    if not ok: raise ValueError(reason)
def sha(x):return sha256(x).hexdigest()
def token(x):return type(x) is str and re.fullmatch('[0-9a-f]{64}',x) and x not in ('0'*64,sha(b''))

class Mismatch(ValueError):
    """Contains only a location. No operand, expected or observed data."""
    def __init__(self,layer,chunk,field,region,byte,row,head,component,wire_byte):
        self.report=dict(matched=False,layer=layer,chunk=chunk,field=field,region=region,
                         byte=byte,row=row,head=head,component=component,wire_byte=wire_byte,**NO_CLAIMS)
        super().__init__(self.report)

def dimensions(chunk):
    h=HEADS
    return ((M,5*h),(M,h),(M,h),((chunk+1)*M,h),((chunk+1)*M,h),(M,5*h))

def layout():
    cursor=0
    for c in (0,1):
        for (field,_),(rows,heads) in zip(RAW[:6],dimensions(c),strict=True):
            size=2*rows*heads*128
            yield c,field,cursor,size,(rows,heads,128),'bf16'
            cursor+=size
        for side in 'KV':
            for plane,width in PLANES:
                size=HEADS*CAP*width
                yield c,side+plane,cursor,size,(HEADS,CAP,16 if width==64 else 2),'u32' if width==64 else 'bf16'
                cursor+=size
    need(cursor==STOCK_SIZE,'stock extent')

def _manifest(manifest,layer,service_sha,input_sha):
    need(type(layer) is int and layer in (0,1),'layer')
    need(type(manifest) is dict and set(manifest)=={'reader','probe','service','layer','blocks',
        'input_sha','length','output_bytes'},'manifest fields')
    need(type(manifest['layer']) is int and manifest['layer']==layer and
         type(manifest['length']) is int and manifest['length']==INPUT_SIZE and
         type(manifest['output_bytes']) is int and manifest['output_bytes']==STOCK_SIZE and
         manifest['service']==service_sha and manifest['input_sha']==input_sha and
         manifest['reader']==READER and manifest['probe']==PROBE,'manifest provenance')
    need(type(manifest['blocks']) is list and len(manifest['blocks'])==6 and
         all(map(token,manifest['blocks'])),'stimulus blocks')

def _nodes(service,layer,manifest):
    need(re.fullmatch(b'[0-9a-f]{5632}',service[:HEADER]),'service header')
    labels=[service[i:i+64].decode('ascii') for i in range(0,HEADER,64)]
    need(all(map(token,labels)) and sha(service[128:HEADER])==labels[1],'written commitment')
    pieces=[]
    cursor=HEADER
    view=memoryview(service)
    stimulus=sha256()
    for j in range(4):
        node={}
        chunk=j%2
        sizes=[rows*heads*256 for rows,heads in dimensions(chunk)]+[M*HEADS*2*w for _,w in PLANES]
        for i,((name,ordinal),size) in enumerate(zip(RAW,sizes,strict=True)):
            part=view[cursor:cursor+size]
            label=labels[4+21*j+ordinal]
            need(len(part)==size and sha(part)==label,'unbound service block '+str(j)+'/'+name)
            if j//2==layer:
                node[name]=part
                if i<3:
                    need(label==manifest['blocks'][3*chunk+i],'bound stimulus order')
                    stimulus.update(part)
            cursor+=size
        if j//2==layer:pieces.append(node)
    need(cursor==SERVICE_SIZE and len(pieces)==2 and stimulus.hexdigest()==manifest['input_sha'],'stimulus seal')
    return pieces

def _diff(a,b):
    """Return first unequal byte with at most 128 KiB of copies in flight."""
    need(len(a)==len(b),'field length')
    for off in range(0,len(a),65536):
        x,y=bytes(a[off:off+65536]),bytes(b[off:off+65536])
        if x!=y:return off+next(i for i in range(len(x)) if x[i]!=y[i])
    return None

def _tensor(layer,chunk,field,node,actual,base,heads):
    native=node[field]
    dense=field in ('dk','dv')
    if dense:
        live=node['rk' if field=='dk' else 'v']
        start=len(native)-len(live)
        i=_diff(native[start:],live)
        if i is not None:
            cell,channel=divmod(i//2,128)
            row,head=divmod(cell,heads)
            raise Mismatch(layer,chunk,field,'service_live_suffix',start+i,chunk*M+row,head,channel,None)
    i=_diff(native,actual)
    if i is not None:
        cell,channel=divmod(i//2,128)
        row,head=divmod(cell,heads)
        if not dense:row+=chunk*M
        region='history' if dense and row<chunk*M else 'current'
        raise Mismatch(layer,chunk,field,region,i,row,head,channel,base+i)

def _plane(layer,chunk,field,nodes,actual,base):
    side=int(field[0]=='V')
    tag=field[1:]
    width=dict(PLANES)[tag]
    item=4 if tag=='codes' else 2
    end=(chunk+1)*M
    pad=bytes((CAP-end)*width)
    for h in range(HEADS):
        # Walk the actual wire in increasing offset order. The retained block is
        # checked directly against chunk zero after its first snapshot passed.
        for row in range(end):
            source_chunk,local=divmod(row,M)
            src=nodes[source_chunk][tag]
            src_offset=(side*M*HEADS+local*HEADS+h)*width
            off=(h*CAP+row)*width
            x,y=actual[off:off+width],src[src_offset:src_offset+width]
            if x!=y:
                d=_diff(x,y)
                region='retained' if source_chunk<chunk else 'append'
                raise Mismatch(layer,chunk,field,region,off+d,row,h,d//item,base+off+d)
        off=(h*CAP+end)*width
        d=_diff(actual[off:off+len(pad)],pad)
        if d is not None:
            raise Mismatch(layer,chunk,field,'padding',off+d,end+d//width,h,(d%width)//item,base+off+d)

def compare(service,stock,*,layer,manifest,service_sha,stock_sha,input_sha,service_host_sha):
    """Require owner-authenticated identities. A failed check raises without returning partial credit."""
    need(service_host_sha==SERVICE_HOST and all(map(token,(service_sha,stock_sha,input_sha))),'source or seals')
    _manifest(manifest,layer,service_sha,input_sha)
    need(type(service) is bytes and len(service)==SERVICE_SIZE and sha(service)==service_sha,'service integrity')
    need(type(stock) is bytes and len(stock)==STOCK_SIZE and sha(stock)==stock_sha,'stock integrity')
    nodes=_nodes(service,layer,manifest)
    view=memoryview(stock)
    count=0
    for c,field,off,size,shape,dtype in layout():
        actual=view[off:off+size]
        if field[0] in 'KV':_plane(layer,c,field,nodes,actual,off)
        else:_tensor(layer,c,field,nodes[c],actual,off,shape[1])
        count+=1
    need(count==24,'coverage')
    return dict(matched=True,layer=layer,blocks=count,bytes=STOCK_SIZE,
                service=service_sha,stock=stock_sha,stimulus=input_sha,**NO_CLAIMS)
