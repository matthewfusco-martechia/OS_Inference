"""Offline only. Report byte consequences separately from speculative causes."""
from hashlib import sha256
from struct import pack, unpack_from

SIZE=148242432
M,CAP,KV=2048,9728,8
LIVE=M*KV*256
WIRE='5e8cc03a81f83b5b42db94338ff24480b7361baf8705a40710849db2a740cb2a'
INPUT='6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed'
PLANES=('KC','KS','KB','VC','VS','VB')

def need(ok,label):
    if not ok: raise ValueError(label)

def layout():
    for c in (0,1):
        for name,extent in [('Q',5*LIVE),('liveK',LIVE),('liveV',LIVE),('denseK',(1+c)*LIVE),
                            ('denseV',(1+c)*LIVE),('context',5*LIVE)]:
            yield c,name,extent
        for tag in PLANES:
            yield c,tag,CAP*KV*(64 if tag[1]=='C' else 4)

def bf(num):
    """In this fixture every integer numerator over 128 fits exactly in FP32."""
    u=unpack_from('<I',pack('<f',num/128))[0]
    hi,lo=divmod(u,65536)
    return hi+int(lo>32768 or (lo==32768 and hi%2))

def discriminants():
    # The sole non-unit scale is 35/128 in row 2047 group 1.
    for col in range(64,128):
        code={64:0,65:15,66:9}.get(col,11)
        product=code*35
        # Round to eight significant bits in exact integer arithmetic.
        unit=1<<max(0,product.bit_length()-8)
        rounded=round(product/unit)*unit
        late,early=bf(product-384),bf(rounded-384)
        if late!=early:yield col,late,early

def probe(history):
    counts=dict(after_bias=0,before_bias=0,neither=0)
    tail=bytearray(history[-KV*256:])
    for h in range(KV):
        for col,a,b in discriminants():
            offset=2*(128*h+col)
            actual=unpack_from('<H',tail,offset)[0]
            counts['after_bias' if actual==a else 'before_bias' if actual==b else 'neither']+=1
    return counts

def signature(actual,gold):
    """Allow either predicted value at discriminants only. Check every other byte independently."""
    counts=probe(actual)
    tail=bytearray(actual[-KV*256:])
    for h in range(KV):
        for col,a,b in discriminants():
            offset=2*(128*h+col)
            need(unpack_from('<H',gold,len(gold)-len(tail)+offset)[0]==a,'reference discriminant')
            tail[offset:offset+2]=pack('<H',a)
    outside=actual[:-len(tail)]!=gold[:-len(tail)] or tail!=gold[-len(tail):]
    label='unknown'
    if not outside and not counts['neither']:
        label='after_bias' if not counts['before_bias'] else 'before_bias' if not counts['after_bias'] else 'mixed'
    return dict(counts=counts,other_bytes_changed=outside,pattern=label)

def _scan(expected,read):
    reference,wire,inputs=sha256(),sha256(),sha256()
    fields=[]
    states=[]
    cache={}
    spans=[]
    offset=0
    for shape,item in zip(layout(),expected,strict=True):
        c,name,n=shape
        ch,tag,gold=item
        need((c,name)==(ch,tag) and type(gold) is bytes and len(gold)==n,'expected layout')
        reference.update(gold)
        actual=read(offset,gold,ch,tag)
        need(type(actual) in (bytes,memoryview) and len(actual)==n,'wire layout')
        wire.update(actual)
        offset+=n
        if name in ('Q','denseK','denseV'):inputs.update(actual)
        if actual!=gold:fields.append([c,name])
        if name.startswith('live'):cache[name[-1]]=actual
        if name.startswith('dense'):
            role=name[-1]
            suffix=actual[-LIVE:]
            spans.append(dict(chunk=c,role=role,live_bound=suffix==cache.pop(role),
                              suffix_exact=suffix==gold[-LIVE:],
                              history_exact=(actual[:LIVE]==gold[:LIVE]) if c else None))
            if c and role=='K':sig=signature(actual[:LIVE],gold[:LIVE])
        if name in PLANES:
            width=64 if name.endswith('C') else 4
            stride=CAP*width
            prefix=c*M*width
            end=(c+1)*M*width
            def match(other,start,stop):
                return all(actual[i+start:i+stop]==other[i+start:i+stop] for i in range(0,n,stride))
            old=cache.pop(name) if c else None
            states.append(dict(chunk=c,plane=name,active_exact=match(gold,0,end),
                               padding_exact=match(gold,end,stride),
                               prior_unchanged=match(old,0,prefix) if c else None))
            if not c:cache[name]=actual
    need(offset==SIZE and not cache and reference.hexdigest()==WIRE,'reference or extent')
    bad=lambda c,name:[c,name] in fields
    need((inputs.hexdigest()==INPUT)==(not any(t in ('Q','denseK','denseV') for c,t in fields)),'projection')
    need((wire.hexdigest()==WIRE)==(not fields),'coverage')
    active=[all(row['active_exact'] for row in states if row['chunk']==c) for c in (0,1)]
    exact_context=[not bad(c,'context') for c in (0,1)]
    same_key_source=all(row['active_exact'] for row in states if row['chunk']==0 and row['plane'][0]=='K')
    # Under matched Q, all changes matching only the diagnosed finite signature multiply exact zero.
    invisible=(not bad(1,'Q') and sig['pattern'] in ('before_bias','mixed')
               and spans[2]['suffix_exact'])
    sig.update(prior_key_planes_exact=same_key_source,
               change_in_zero_query_channels_only=invisible,
               attributable_to_compiler=None)
    contexts=[]
    for c in (0,1):
        same_operands=all(not bad(c,t) for t in ('Q','denseK','denseV'))
        if same_operands:
            relation='same_operands' if exact_context[c] else 'context_drift_same_operands'
        elif c and invisible and not bad(c,'denseV'):
            relation='zero_weight_key_change' if exact_context[c] else 'context_drift_despite_zero_weight_change'
        else:
            relation='different_operands_same_context' if exact_context[c] else 'different_operands_and_context'
        contexts.append(relation)
    return dict(context_relation=contexts,stock_sha=wire.hexdigest(),input_sha=inputs.hexdigest(),different=fields,
        exact=not fields,contexts_exact=exact_context,active_exact=active,planes=states,
        dense=spans,history_K=sig,hidden_state=None,task_quality=None,stock_trace=None,
        native_packed_writer=None,authorization=False)

def explain(raw,*,stock_sha,expected):
    """Use immutable observed bytes, independent seal and stock_check67.expected() iterator."""
    need(type(raw) is bytes and len(raw)==SIZE and sha256(raw).hexdigest()==stock_sha,'observation')
    view=memoryview(raw)
    out=_scan(expected,lambda i,g,c,t:view[i:i+len(g)])
    need(out['stock_sha']==stock_sha,'wire')
    return out
