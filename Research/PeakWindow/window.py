"""Screen edits against the original process samples and MLX lifetime marks.

A change that leaves an earlier high unchanged cannot remove that high later.
Only the exact two marked replays are eligible. No new measurements or launches.
"""
import json
from hashlib import sha256
from pathlib import Path

INDEX='b865c40636042c203c191b6b9e609d949c4e1993ab2848bb8d855350a49cdbd8'
PLAN='005e9e7ca5784492f4ab5df142b92ba93ec16760a2a87adb6eaae04f1745ee7d'
EVIDENCE='fa8139b4d48aaead0063e2ac572629b35b73e9c6bcfe15459edcaeba20b7059d'
ROOT=Path(__file__).resolve().parents[2]/'Review/docs/prefill/project-cycle2/evidence/rch-32704-03'
MIB=1<<20


def require(b,why):
    if not b:
        raise ValueError(why)


def read(path,h):
    require(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<1<<20,'file')
    b=path.read_bytes()
    require(sha256(b).hexdigest()==h,'digest')
    return json.loads(b)


def group(root=ROOT):
    idx=read(root/'index.json',INDEX)
    r=read(root/'verified.json',idx['report_sha256'])
    h=idx['files']
    require(idx['study']==dict(kind='restore-probe',pin=PLAN,evidence=EVIDENCE,stopped=False)
            and h['plan.json']==PLAN==r['pin'] and r['evidence']==EVIDENCE and
            sha256((json.dumps(h,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()==EVIDENCE,
            'registration')
    folder=root/'data'
    require(len(h)==13 and set(h)=={f.name for f in folder.iterdir()},'inventory')
    records={f:read(folder/f,p) for f,p in h.items()}
    require(r['complete'] is True and r['last_evaluation_reproduced'] is False and r['mode']=='chunk' and
            r['forced_ids']==1600 and r['agent_quality_failures']==['fresh-a','fresh-edited-a','fresh-edited-b']
            and not any(r[k] for k in ('eligible_for_release','quality_gain','timing_eligible',
                                         'chat_quality_assessed','live_admission')),'comparison')
    require([j['arm'] for j in r['jobs']]==['off','stock','marks','marks','stock'] and
            all(j['capped_parent_match'] is True and 0<j['sampled_peak_bytes']<12<<30 for j in r['jobs']),
            'order')
    return r,records


def observation(sample):
    # Same mapping adjustment as the registered observer. Never add all mapped
    # file bytes to TOTAL, and never add process and MLX lifetime counters.
    t,m=(sample['rows'][k] for k in ('TOTAL','mapped file'))
    for row in (t,m):
        require(all(type(x) is int and x>=0 for x in row.values()),'counters')
        dirty=row['dirty_bytes']-row['swapped_or_compressed_bytes']
        require(dirty>=0 and row['resident_bytes']==dirty+row['clean_bytes']+row['reclaimable_bytes'],
                'contents')
    require(all(t[k]>=m[k] for k in ('wired_bytes','resident_bytes')),'mapping')
    adj=max(0,m['wired_bytes']-m['resident_bytes'])
    return max(t['wired_bytes'],t['resident_bytes']+adj),adj


def sweep_window(record):
    ticks=record['trace']['samples']
    spans=record['sweep_ns']
    require(len(spans)==len(ticks)>=2,'missing intervals')
    out=[]
    last=previous=0
    for (a,b),sample in zip(spans,ticks,strict=True):
        t=round(sample['seconds']*1e9)
        require(type(a) is type(b) is int and last<a<b<=record['elapsed_ns'] and
                previous<t and a-1000<=t<=b+1000,'sweep drift')
        out.append((a,b,*observation(sample)))
        last,previous=b,t
    return out

def limits(rec,job,target=64*MIB):
    """Calculate necessary changes only. The target is a byte difference."""
    require(type(target) is int and target>0,'target')
    x=rec['row']
    q=job['probe']
    marks=x['chunk_marks']['marks']
    w=sweep_window(rec)
    require(len(marks)==16 and len(q['chunks'])==8 and rec['trace']['missed']==[] and
            rec['trace']['attempted']==len(w) and rec['exit_poll'] is False,'coverage')
    high=max(y[2] for y in w)
    peak=x['peak_mlx_bytes']
    require(high==job['sampled_peak_bytes']==q['process_peak_bytes']==rec['trace']['sampled_peak_bytes'] and
            peak==job['peak_mlx_bytes']==q['mlx_peak_bytes']==rec['phases']['marks'][-1]['peak'],'peak')
    process=[]
    crossings=[]
    first=[]
    budgets=[]
    by_chunk=[]
    covered=set()
    outside=set(range(len(w)))
    end=last_peak=0
    for j,c in enumerate(q['chunks']):
        a,b=marks[2*j:2*j+2]
        lo=16352+2044*j
        hi=min(32703,lo+2044)
        start=a[3]+x['entry_offset_ns']
        stop=b[3]+x['entry_offset_ns']
        require(a[:3]==[lo,hi,0] and b[:3]==[lo,hi,1] and
                end<start<stop<=rec['elapsed_ns'] and last_peak<=a[6]<=b[6]<=peak,'chunk')
        end,last_peak=stop,b[6]
        ids={t for t,(s,e,_,_) in enumerate(w) if start<s<e<stop}
        require(ids and ids<=outside,'sweep overlap')
        outside-=ids
        best=max(w[t][2] for t in ids)
        ties={t for t in ids if w[t][2]==best}
        count=len(ties) if best==high else 0
        require((j,lo,hi,start,stop,stop-start,len(ids),best,count)==
                tuple(c[k] for k in ('index','lo','hi','start_ns','end_ns','elapsed_ns',
                                      'samples','sampled_peak_bytes','peak_sweeps')) and
                all(m[4:]==[c[key+'_'+v] for v in ('active','cache','peak')]
                    for m,key in ((a,'pre'),(b,'post'))),'source disagreement')
        if count:
            process.append(j+1)
            covered.update(ties)
        if a[6]<peak==b[6]:
            first.append(j+1)
        if best>high-target:
            crossings.append(j+1)
        # All starts are one-based. Intervals crossing the proposed boundary
        # are excluded from the unchanged prefix, even if their clock reads early.
        earlier=max(z for _,e,z,_ in w if e<start)
        budgets.append([high-earlier,peak-a[6]])
        by_chunk.append(dict(chunk=j+1,sweeps=len(ids),process_max=best,mlx_max=b[6],
                             process_above=max(0,best-(high-target)),
                             mapped_adjustments_at_max=sorted({w[t][3] for t in ties})))
    require(covered=={t for t,p in enumerate(w) if p[2]==high} and
            len(covered)==q['peak_ticks']==q['peak_sweeps'] and process==[1+q['peak_chunk']] and
            first==[1+q['mlx_first_peak_chunk']],'peak attribution')
    return dict(target_bytes=target,process_max=high,mlx_max=peak,process_chunk=process[0],
                mlx_first=first[0],process_chunks_above_target=crossings,
                other_sweeps_above_target=sum(w[t][2]>high-target for t in outside),
                total_sweeps=len(w),inside_sweeps=len(w)-len(outside),
                latest_possible_start=[max((j+1 for j,p in enumerate(budgets) if p[i]>=target),default=None)
                                       for i in range(2)],
                prefix_headroom_bytes=budgets,by_chunk=by_chunk)


def summary():
    r,files=group()
    return [limits(files[f'{idx:02d}.json'],r['jobs'][idx]) for idx in (2,3)]


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True,indent=2))
