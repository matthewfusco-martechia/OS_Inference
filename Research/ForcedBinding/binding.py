"""Check a fresh forced-00 handoff before the first fixed-length capture. No launch path."""
from hashlib import sha256
import json

NAMES=('sham','agent_a','agent_b','baseline','chat','archive_dictionary','held_out_logbook')
ORDER=tuple('32704/'+k for k in NAMES)


def need(ok,why):
    if not ok:
        raise ValueError(why)


def pack(doc):
    return (json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def pin(doc):
    return sha256(pack(doc)).hexdigest()


def commitment(action,cut,previous,request,trust,events):
    """Only over independently authenticated current projections. No durable writes."""
    def valid(v):
        return (type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
                and v!='0'*64)
    if not (action=='forced-00' and valid(cut) and valid(previous) and
            type(request) is str and request.isascii() and request.isdecimal() and
            1<=len(request)<=22 and trust['subject']['cutover']==cut and
            type(events) is list and [e['action'] for e in events]==['identity','build','register']
            and events[0]['subject']==trust['subject']):
        raise ValueError('anchor context')
    doc=dict(action=action,previous=previous,request=request,trust=trust,events=events)
    return pin(doc)


def first(owner, public, compare, audit, once, join, *, trust, events, previous, request, anchor):
    """Bind only at forced-00. The independent caller must authenticate all globals and the anchor."""
    used=False

    def prefix(directory,sub,build,registration,terms,ctx):
        nonlocal used
        need(not used,'spent')
        used=True
        need(directory==owner.d and sub is owner.sub and ctx is owner.ctx and
             type(terms) is list and not terms,'wrong action')
        result=compare(directory,sub,build,registration,terms,ctx)
        reg,_,doc=result
        study=ctx['study']
        need(type(doc['next_index']) is int and doc['next_index']==0 and
             reg['binding']==owner.binding==trust['binding'],'owner binding')
        need(type(previous) is str and len(previous)==64 and all(c in '0123456789abcdef' for c in previous)
             and int(previous,16)>0 and type(request) is str and request.isascii()
             and request.isdecimal() and 1<=len(request)<=22,'action identity')

        def verify_lineage():
            need(pin(dict(action='forced-00',previous=previous,request=request,
                          trust=trust,events=events))==anchor,'stale action')
            need(len(events)==3 and pack(trust['subject'])==pack(sub) and
                 pack([build,registration])==pack([e['status'] for e in events[1:]])
                 and pack(reg)==pack(events[2]['record']) and reg['binding']==owner.binding
                 and study is owner.ctx['study'] and pack(study.expected)==pack(events[2]['plan']),
                 'registration history')

        verify_lineage()
        need(pack(audit(trust,events))==pack(dict(state='pending',at='forced-00',
             reason='prefix ends here',forced_verified=0,natural_verified=0,
             launch_allowed=False,additional_credit=0)),'not pending forced-00')
        x=public['X']
        need(tuple(x['NAMES'])==NAMES,'reference order')
        current,_,_,expected=x['_parents'](dict(head=sub['head'],cutover=sub['cutover']))
        design=public['R']['register'](current)
        # Same existing verification body, fresh parent context. No historical trial status as input.
        tokenizer=owner.tokenizer
        inputs=public['inputs'](current,tokenizer,expected)
        need(type(inputs) is dict and tuple(inputs)==ORDER,'regenerated order')
        once(join,events[0],events[2])(design,inputs)
        frozen=tuple(inputs.items())
        for i,(name,key) in enumerate(zip(NAMES,ORDER,strict=True)):
            job=study.expected['jobs'][3*i]
            need(job['name']==name and job['mode']=='off' and job['index']==3*i,'job order')
            raw=study._request(job)
            need(type(raw) is bytes and raw.endswith(b'\n')==(1<=i<=4) and
                 not raw.endswith((b'\n\n',b'\r\n')),'framing')
            need((key,sha256(raw).hexdigest())==frozen[i],'current digest')
        need(owner.tokenizer==tokenizer and frozen==tuple(inputs.items()),'map or tokenizer changed')
        x['_load'](tokenizer,events[0]['tokenizer_after'],64<<20)
        verify_lineage()
        return result
    return prefix
