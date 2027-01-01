"""Supplemental post-observation review. No launch or timing authority."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import math,runpy,struct
UNIT='7e2594b949fcd3fdff91d55ce177a8751f7eec7953b4b87d0e08ef78e471c46a'
D=Path(__file__).resolve().parent
ORDER=(0,1,0,1,1,0,0,1,1,0)
PAIRS=((2,3),(5,4),(6,7),(9,8))
PHASES=('prepare','issue','sync','drain')
T=2048*5120
F=2048*17408
W=5120*17408
ARENA=10*T+2*W+W//2+W//16+10*F+2*F+256+15*512
def sha(x):return sha256(x).hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def _source():
    p=D/'source.py'
    need(p.resolve(strict=True)==p and sha(p.read_bytes())=='2432ceeffc80c575ac8d1d241d7b2d8f7b7e1d64039e3b2f3d81e460c4045118','source')
    return runpy.run_path(str(p))
S=_source()
def ratio(x):return [x.numerator,x.denominator]

def _check(raw,commitment):
    need(type(raw) is bytes and len(raw)==2304,'wire')
    h=struct.unpack_from('<32Q',raw)
    need(h[:8]==(257,10,2048,5120,17408,ARENA,6,10) and not any(h[26:]),'header')
    need(h[8]>0 and all(x<y for x,y in zip(h[8:13],h[9:14])),'setup')
    need(h[18]==h[21]==32 and h[19]>=128 and h[22]>=32 and 18432<=h[20]<=h[14] and h[23]==0,'pipeline')
    need(h[24]>=ARENA and h[25]>=ARENA,'device accounting')
    hashes=struct.unpack_from('<'+'32s'*24,raw,1536)
    need(sha(raw[1536:1696])==commitment and hashes[0]!=hashes[1] and hashes[3]==hashes[4]
         and hashes[2]==hashes[13],'correction')
    need(hashes[12]==bytes.fromhex(UNIT),'unit plane')
    need(all(x!=bytes(32) and x!=sha256(b'').digest() for x in hashes) and len(set(hashes[:13]))==12,'identity')
    need(all(x==hashes[11] for x in hashes[14:]),'down')
    pipelines=[h[10]-h[9],h[11]-h[10]]
    previous=h[12];gpu_previous=0;gpu=[];samples=[];times=[];peaks=[0,0]
    for i,arm in enumerate(ORDER):
        t=struct.unpack_from('<16Q',raw,256+i*128)
        need(t[:3]==(i,arm,(128,32)[arm]),'order')
        need(previous<=t[3] and all(x<y for x,y in zip(t[3:9],t[4:10])) and t[9]<=h[13],'clock')
        start,end=struct.unpack('<dd',struct.pack('<QQ',*t[10:12]))
        need(math.isfinite(start) and math.isfinite(end) and 0<start<end and start>=gpu_previous,'GPU clock')
        gpu_previous=end
        gpu.append((Fraction(end)-Fraction(start))*10**9)
        elapsed=t[8]-t[4]
        need(0<gpu[-1]<=elapsed,'GPU duration envelope')
        times.append(elapsed)
        alloc=t[12:16]
        need(min(alloc)>=ARENA,'allocation')
        peaks[arm]=max(peaks[arm],max(alloc))
        phase={k:t[5+j]-t[4+j] for j,k in enumerate(PHASES)}
        need(sum(phase.values())==elapsed,'phase')
        samples.append(dict(index=i,arm=arm,warmup=i<2,elapsed_ns=elapsed,phase_ns=phase,
                  gpu_duration_ns=ratio(gpu[-1]),device_allocated_bytes=list(alloc),poison_ns=t[4]-t[3],
                  gap_before_ns=t[3]-previous,audit_ns=t[9]-t[8]))
        previous=t[9]
    gross=h[13]-h[8]
    external=sum(w[k] for w in samples for k in ('gap_before_ns','poison_ns','audit_ns'))
    need(gross==(h[12]-h[8])+sum(times)+external+h[13]-previous,'span')
    effects=[]
    for a,b in PAIRS:
        delta={k:samples[b]['phase_ns'][k]-samples[a]['phase_ns'][k] for k in PHASES}
        need(sum(delta.values())==times[b]-times[a],'difference')
        effects.append(dict(control=a,candidate=b,delta_ns=times[b]-times[a],
                   gpu_delta_ns=ratio(gpu[b]-gpu[a]),phase_delta_ns=delta))
    by_order={}
    for name,indices in (('AB',(0,2)),('BA',(1,3))):
        wall=sum(effects[j]['delta_ns'] for j in indices)
        device=sum(gpu[PAIRS[j][1]]-gpu[PAIRS[j][0]] for j in indices)
        # Pessimistically charge each pipeline once in EACH order screen.
        by_order[name]=dict(delta_sum_ns=wall,delta_with_setup_ns=wall+pipelines[1]-pipelines[0],
                            gpu_delta_sum_ns=ratio(device))
    warm=times[1]-times[0]
    direct=sum(times[b]-times[a] for a,b in PAIRS)
    # Separate pipeline setup and first observation, charged exactly once in gross comparison.
    charged=direct+warm+pipelines[1]-pipelines[0]
    pooled2=sorted(times[b] for _,b in PAIRS);base2=sorted(times[a] for a,_ in PAIRS)
    med2=sum(pooled2[1:3])-sum(base2[1:3])
    lower=all(r['delta_sum_ns']<0 and r['delta_with_setup_ns']<0 and r['gpu_delta_sum_ns'][0]<0
              for r in by_order.values()) and charged<0 and med2<0
    memory=peaks[1]<=peaks[0]
    return dict(wire_sha=sha(raw),host_span_ns=gross,common_setup_ns=h[9]-h[8],
        fixture_setup_ns=h[12]-h[11],pipeline_setup_ns=pipelines,post_audit_ns=h[13]-previous,
        setup_device_bytes=list(h[15:18]),fixture_device_bytes=[h[24],h[25]],
        per_arm_max_allocated_sample_bytes=peaks,device_shared_limit=h[14],
        pipeline_limits=[list(h[18:21]),list(h[21:24])],arena_bytes=ARENA,
        samples=samples,pairs=effects,orders=by_order,warmup_delta_ns=warm,measured_sum_delta_ns=direct,
        pooled_median_delta_ns=[med2,2],all_ten_with_both_setups_delta_ns=charged,
        hashes=[x.hex() for x in hashes],lower_both_with_charges=lower,allocation_samples_nonincreasing=memory,
        disposition='hold_for_independent_review' if lower and memory else 'stop',
        spill_observed=None,process_peak_bytes=None,speed_credit=False,eligible=False,whole_request=False)

def review(raw):
    return _check(raw,S['CORRECTED'])
