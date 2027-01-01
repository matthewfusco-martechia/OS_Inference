"""Offline byte reader. The caller owns capture authentication. No live or launch APIs."""
from hashlib import sha256
from pathlib import Path
import math, runpy, struct

HERE=Path(__file__).resolve().parent
N=2048*17408
SIZE=524576

def need(ok,s):
    if not ok: raise ValueError(s)

def oracle():
    return runpy.run_path(str(HERE/'scalar.py'))

def finite(w): return w&0x7f80!=0x7f80
def value(w): return struct.unpack('<f',struct.pack('<I',w<<16))[0]
def single(x): return struct.unpack('<f',struct.pack('<f',x))[0]
def bf(x):
    try: v=struct.unpack('<I',struct.pack('<f',x))[0]
    except OverflowError: return 0xff80 if x<0 else 0x7f80
    return (v+32767+((v>>16)&1))>>16

def cpu(g):
    x=value(g)
    t=0.0 if abs(x)>=89 else single(1/single(1+single(math.exp(abs(x)))))
    return bf(x*value(bf(t if x<0 else single(1-t))))

def _first(first,totals,bins):
    if not any(totals):
        need(first==(0xffffffff,0,0,0,0,0,0),'unexpected first')
        return None
    i,g,u,s,p,q,c=first
    need(i<N and max(first[1:])<65536 and g in bins and finite(u),'first fields')
    count,rep,up=bins[g]
    if i==0 or count==1: need((s,u)==(rep,up),'first occurrence')
    if finite(s): need(bf(value(s)*value(u))==c,'first CPU product')
    flags=(not all(map(finite,(s,p,q))),s!=rep,p!=q,p!=c)
    need(any(flags) and all(int(v)<=n<=N-i-1+int(v) for v,n in zip(flags,totals)),'first discrepancy')
    return dict(index=i,gate=g,up=u,silu=s,product=p,frozen=q,host_product=c)

def _bounds(rows,distinct,bad_rows,bad_keys,changed,bins,first):
    # A bucket's first row cannot change. An altered value in a mismatching
    # bucket may correct the error, or it may still be wrong.
    a=bad_rows-bad_keys
    b=(rows-bad_rows)-(distinct-bad_keys)
    need(0<=changed<=a+b,'inconsistent multiplicity')
    # The first recorded failure can identify one particular changed occurrence.
    if first and first['silu']!=bins[first['gate']][1]:
        g=first['gate']
        was_bad=bins[g][1]!=cpu(g)
        a-=int(was_bad)
        b-=int(not was_bad)
        bad_rows+=int(first['silu']!=cpu(g))-int(was_bad)
        changed-=1
        need(min(a,b,changed)>=0,'impossible changed sample')
    low=bad_rows-min(a,changed)+max(0,changed-a)
    high=bad_rows+min(b,changed)
    return [low,high]

def score(raw):
    need(type(raw) is bytes and len(raw)==SIZE,'bare stream length')
    header=struct.unpack_from('<32I',raw)
    peak=14*N+17408*5120*41//16+9*512
    live=6*(2*N+512)
    need(header[:11]==(0x41435431,2048,5120,17408,5,6,128,8,N,peak,live)
         and not any(header[23:]),'header')
    unique=header[11]
    bad,changed,peer,cast=header[12:16]
    need(1<=unique<=65280 and max(bad,changed,peer,cast)<=N,'totals')
    digests=[raw[j:j+32].hex() for j in range(128,288,32)]
    need(digests[0]!=digests[1] and (digests[3]==digests[4])==(peer==0),'digest contradictions')
    bins={}
    for g,(n,s,u) in enumerate(struct.iter_unpack('<IHH',memoryview(raw)[288:])):
        if not n: need(s==u==0,'empty bucket')
        else:
            need(finite(g) and finite(u),'projection casts would have failed')
            bins[g]=(n,s,u)
    need(len(bins)==unique and sum(v[0] for v in bins.values())==N,'histogram')
    first=_first(header[16:23],header[12:16],bins)
    c=oracle()
    diff=[]
    outside=gate_keys=up_examples=nonfinite_keys=nonfinite_weight=0
    for g,(n,s,u) in bins.items():
        if not c['role_possible'](g): outside+=n; gate_keys+=1
        if not c['role_possible'](u): up_examples+=1
        if not finite(s): nonfinite_keys+=1; nonfinite_weight+=n
        target=cpu(g)
        need(target==c['mul'](g,c['sigmoid'](g)),'CPU oracle disagreement')
        if s!=target:
            diff.append(dict(gate=g,first_up=u,observed=s,expected=target,count=n))
    need(bad>=max(nonfinite_keys,nonfinite_weight-changed),'nonfinite contradiction')
    weight=sum(z['count'] for z in diff)
    bounds=_bounds(N,unique,weight,len(diff),changed,bins,first)
    digest_hold='0'*64 in digests or len(set(digests[:4]))!=4
    witness_off_grid=bool(first and not c['role_possible'](first['up']))
    return dict(sha256=sha256(raw).hexdigest(),digests=digests,rows=N,unique=unique,
        host_nonfinite_rows=bad,changed_rows=changed,frozen_product_differences=peer,
        host_cast_differences=cast,host_first=first,representative_bad_keys=len(diff),
        representative_bad_weight=weight,cpu_bad_rows=bounds[0] if bounds[0]==bounds[1] else None,
        cpu_bad_row_bounds=bounds,cpu_bad_key_bounds=[len(diff),min(unique,len(diff)+changed)],
        mismatched_representatives=diff,off_grid_gate_rows=outside,off_grid_gate_keys=gate_keys,
        off_grid_up_examples=up_examples,off_grid_first_failure_up=witness_off_grid,
        digest_hold=digest_hold,
        exact=not any([bad,changed,peer,cast,weight,outside,up_examples,witness_off_grid,digest_hold]),
        custody_verified=False,mlx_verified=False,timing_eligible=False)

def require_exact(raw):
    r=score(raw)
    need(r['exact'] is True,'arithmetic hold')
    return r


REPORT='f770193e22d67c5f923c9243c7b79fe40a7dc69a4389d17bfd2846bf727a8912'

def check_report(x):
    """Validate consistency separately from the exact frozen report identity."""
    need(x['decision']=='reject_timing' and all(x[k] is False for k in
         ('model','service','timing','full_mlx')),'scope')
    h=x['geometry']
    need(h==dict(rows=2048,input_width=5120,output_width=17408,gate_seed=5,up_seed=6,activation_lanes=8),'fixture')
    refusal,alias,build,run=x['attempts']
    need(refusal['reason']=='swapins' and refusal['compiler_starts']==0 and
         refusal['swapins_delta']==4 and refusal['swapouts_delta']==0,'refusal')
    need(alias['reason']=='ambiguous BF16 abs' and alias['compiler_starts']==1 and alias['products']==0
         and all(a['supervisor']==a['wrapper']==1 for a in (alias,refusal)),'compile')
    need(build['wrapper']==build['supervisor']==0 and build['products']==build['compiler_starts']==3 and
         all(type(run[k]) is int and run[k]==0 for k in ('child','reap','supervisor','wrapper',
             'receipt_review','arithmetic_review')) and run['exact'] is False,'outcome')
    c=x['comparison']
    need(c['positions']==N and 0<c['distinct_gate_words']<=65280 and
         0<c['frozen_product_differences']<=N and c['plane_sha256']['product']!=c['plane_sha256']['frozen']
         and not any(c[k] for k in ('unstable_silu_positions','nonfinite_positions',
             'fp32_reference_silu_differences','final_multiply_cast_differences')),'positions')
    first=c['first_difference']
    g,u=first['gate'],first['up']
    _,act,out=oracle()['stages'](g,u)
    need(0<=first['index']<=N-c['frozen_product_differences'] and
         first['silu']==act and first['host_product']==first['product']==out!=first['frozen'],'first')
    checks=x['guards']
    need(checks['external_power'] is True and checks['swapins_delta']==checks['swapouts_delta']==0,'guards')
    for prefix in ('','build_'):
        idle=checks[prefix+'idle_pct']
        gpu=checks[prefix+'gpu_pct']
        need(len(idle)==len(gpu)==4 and all(len(pair)==2 and all(65<=v<=100 for v in pair) for pair in idle)
             and all(0<=v<=15 for v in gpu),'load')
    t=checks['sample_offset_s']
    b=checks['process_bytes']
    need(len(t)==len(b)>=2 and all(0<v-u<=1.5 for u,v in zip([0]+t[:-1],t)) and
         min(b)>0 and max(b)==checks['peak_sampled_bytes']<12<<30 and
         checks['peak_buffer_bytes']==14*N+17408*5120*41//16+9*512 and
         checks['final_buffer_bytes']==6*(2*N+512),'memory')
    return x

def recorded():
    import json
    b=(HERE/'observed.json').read_bytes()
    need(sha256(b).hexdigest()==REPORT,'record identity')
    return check_report(json.loads(b))

def replay(raw):
    """Require an exact retained packet. Success here confirms a numerical rejection."""
    expected=recorded()['comparison']
    need(sha256(raw).hexdigest()==expected['sha256'],'observation identity')
    actual=score(raw)
    need(not actual['exact'] and actual['digests']==list(expected['plane_sha256'].values())
         and actual['host_first']==expected['first_difference'] and
         actual['rows']==expected['positions'] and actual['unique']==expected['distinct_gate_words'] and
         actual['frozen_product_differences']==expected['frozen_product_differences'] and
         actual['host_cast_differences']==actual['host_nonfinite_rows']==actual['changed_rows']==0
         and actual['cpu_bad_rows']==actual['off_grid_gate_rows']==actual['off_grid_up_examples']==0,'packet')
    return actual
