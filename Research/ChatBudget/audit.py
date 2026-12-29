"""Private offline review of first digit, natural stop and return. No release or trial entry."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

DEV=Path(__file__).resolve().parents[2]
PINS={
    'Research/WarmBreakdown/replay.py':'a2b6e53a23e1c50dd0faa05d4ba876e4b091b786b982e45da70fef8604dd2f90',
    'Research/PollingWindow/audit.py':'b4d6f885ac90cc83f0d75e655708ee81f58692cd7eefcbf7de7a8e3c6d5d43f9',
    'Review/Research/ProjectWarmCompletion/review.py':'bebdc84051dd40cbe61f440b09d41254e4b4db5d0374900d582c499edc02443a',
}
MS=10**6
SLOW=80*MS  # descriptive split, no routing decision
CLOCKS=('intended','submitted')


def check(ok,what):
    if not ok:
        raise ValueError(what)


def load(key):
    path=DEV/key
    check(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==PINS[key],'changed review')
    return runpy.run_path(str(path))


def span(xs):
    return dict(n=len(xs),min_ns=min(xs),max_ns=max(xs),sum_ns=sum(xs),over_80ms=sum(t>SLOW for t in xs))


def rank(xs):
    check(len(xs)==100 and all(type(t) is int and t>=0 for t in xs),'timing cohort')
    return sorted(xs)[94]


def times(event,preload,phase):
    c=event['chat']
    ts,cb=c['token_times_ns'],c['callback_times_ns']
    check(len(ts)==len(cb)==len(c['ids'])==7 and c['ids'][-1]==151645
        and c['status']=='served' and c['reused']==0 and c['active_tokens'] in (134,166)
        and c['allocated_bytes']==512*46080 and c['admission']['accepted']==1,
        'unexpected private path')
    origin=event['submit_ns']
    due={'deadline':event['due_ns'],'decode':event['signal_ns'],'alone':origin}[phase]
    check(event['mode']==phase and c['first_ns']==ts[0] and c['last_ns']==ts[-1]
        and c['first_callback_ns']==cb[0] and c['visible_ns']<ts[1]
        and event['owner_denied'] is True and preload['retained_bytes']==0,'uncertain callback')
    timeline=[preload['last_ns'],preload['end_ns'],preload['reset_ns'],event['clock_ns'],due,origin,
              event['received_ns'],c['begin_ns'],ts[0],cb[0],c['visible_ns']]
    for t,b in zip(ts[1:],cb[1:],strict=True):
        timeline.extend([t,b])
    timeline.extend([c['gate_ns'],c['end_ns'],c['return_ns'],event['end_ns']])
    check(all(type(v) is int and v>0 for v in timeline) and timeline==sorted(timeline),'clock order')
    gap=cb[1]-cb[0]
    return dict(age=cb[0]-preload['last_ns'],gap=gap,
        later=[b-a for a,b in zip(cb[1:6],cb[2:],strict=True)],
        post=c['return_ns']-cb[-1],queue=c['begin_ns']-origin,
        service=event['end_ns']-event['clock_ns'],
        **{clock:dict(visible=c['visible_ns']-start,stop=cb[-1]-start,returned=c['return_ns']-start)
           for clock,start in zip(CLOCKS,(due,origin),strict=True)})


def ages(rows):
    # Time since the preload stop is a proxy for queue inactivity only
    # when no intervening agent decode ran. Never use it for generation.
    sets={}
    for low,high,name in [(0,1100,'under_1100'),(1100,1200,'transition'),(1200,None,'at_least_1200')]:
        xs=[d['gap'] for d in rows if d['age']>=low*MS and (high is None or d['age']<high*MS)]
        sets[name]=span(xs) if xs else None
    check(sum(s['n'] for s in sets.values() if s)==len(rows),'age coverage')
    return sets


def compare(pairs,clock):
    check(clock in CLOCKS and len(pairs)==100,'unmatched')
    out={}
    for endpoint in ('visible','stop','returned'):
        idle=[x[0][clock][endpoint] for x in pairs]
        busy=[x[1][clock][endpoint] for x in pairs]
        cap=rank(idle)*11//10
        def assess(xs):
            at=rank(xs)
            return dict(p95_ns=at,over=sum(t>cap for t in xs),excess_ns=max(0,at-cap))
        w=sorted(range(len(busy)),key=lambda i:(busy[i],i))[94]
        solo,loaded=pairs[w]
        out[endpoint]=dict(idle_ns=rank(idle),threshold_ns=cap,loaded=assess(busy),witness_pair=w,
            witness_idle_ns=idle[w],witness_gap_ns=loaded['gap'] if endpoint!='visible' else None,
            ratio=rank(busy)/rank(idle),orders_ab_ba_over=[sum(t>cap for t in busy[j::2]) for j in range(2)])
        if endpoint=='stop':
            # Preserve the sender and every idle reference. The second callback
            # is after visibility, so changing this interval gives no first digit credit.
            changes={'zero_loaded_queue':(True,False),'own_idle_first_gap':(False,True),
                     'both':(True,True)}
            out['sensitivity_no_credit']={name:assess([
                wait-(b['queue'] if first else 0)-(b['gap']-a['gap'] if second else 0)
                for (a,b),wait in zip(pairs,busy,strict=True)]) for name,(first,second) in changes.items()}
    return out


def panel(stage,w,completion):
    analysis,report,records,visible,_=w['replay'](stage)
    root,_=w['package'](stage)
    plan=json.loads(w['read'](root/'plan.json',w['PINS'][stage][1]))
    work=completion['review'](plan,report,records)
    check(visible['latency_usable'] is True and work['resources_ok'] is True
          and not analysis['target_met'] and len(records)==200,'unusable or changed outcome')
    idle,busy=work['panels']
    check(all(t['roles']['chat']['correct']==100 for t in (idle,busy)) and
          busy['roles']['agent_a']['incorrect']==100 and busy['roles']['agent_b']['correct']==100
          and busy['all_correct']==0,'changed natural completion')
    mode={'prompt':'deadline','generation':'decode'}[stage]
    pairs=[]
    progress=[]
    for i,p in enumerate(analysis['pairs']):
        check(p['pair']==i and (p['idle']['index'],p['busy']['index'])==
              ((2*i,2*i+1) if not i%2 else (2*i+1,2*i)),'paired order')
        both=[]
        for task in ('idle','busy'):
            raw=records[p[task]['index']]
            e,=raw['events']
            check(e['n']==32704 and e['route']==('alone' if task=='idle' else 'agent_a')
                  and e['chat']['active_tokens']==166,'out-of-window service')
            z=times(e,raw['marker']['preload'],'alone' if task=='idle' else mode)
            ns=p[task]['ns']
            check(all(z[c]['visible']==ns[c] for c in CLOCKS) and z['queue']==ns['queue']
                  and z['service']==p[task]['elapsed'],'clock drift')
            if task=='busy':
                a,b=e['agent_a'],e['agent_b']
                check(e['chat']['return_ns']<=a['resume_ns']<a['return_ns']<=b['begin_ns']
                      <=b['return_ns']<=e['end_ns'] and b['admission']['required']==1793064960,
                      'missing progress or reservation')
                progress.append(dict(layers=len(a['polls']),a=a['return_ns']-a['enqueued_ns'],
                       b=b['return_ns']-b['enqueued_ns'],resume=a['resume_ns']-e['chat']['return_ns'],
                       depth=raw['marker']['ring'],process=raw['elapsed_ns']))
            both.append(z)
        pairs.append(both)
    costs={c:compare(pairs,c) for c in CLOCKS}
    for c in CLOCKS:
        shown='scheduled' if c=='intended' else c
        stop=costs[c]['stop']
        check(stop['loaded']['p95_ns']==round(busy['roles']['chat'][shown]['p95_ms']*MS)
          and stop['idle_ns']==round(idle['roles']['chat'][shown]['p95_ms']*MS)
          and costs[c]['visible']['loaded']['p95_ns']==round(analysis['p95'][c]['agents_ms']*MS)
          and costs[c]['visible']['idle_ns']==round(analysis['p95'][c]['reference_ms']*MS),'upstream p95')
    buckets={}
    for j,arm in enumerate(('idle','loaded')):
        trials=[pair[j] for pair in pairs]
        buckets[arm]=dict(gap=span([v['gap'] for v in trials]),
           later=span([t for v in trials for t in v['later']]),
           stop_to_return=span([v['post'] for v in trials]),
           orders_ab_ba_slow=[sum(v['gap']>SLOW for v in trials[k::2]) for k in range(2)],
           preload_age=ages(trials) if stage=='prompt' else None)
    loaded=[v[1] for v in pairs]
    split=None
    if stage=='prompt':
        split={label:span([v['gap'] for v,stat in zip(loaded,progress,strict=True) if a<=stat['layers']<=b])
               for a,b,label in [(1,16,'through_16'),(17,17,'at_17'),(18,39,'from_18')]}
    high=lambda f:max(f(v) for v in records)
    return dict(index_sha256=w['PINS'][stage][0],target_met=False,clocks=costs,
        callback_intervals=buckets,observed_prompt_layer_groups=split,
        system_swap_increases_within_pair=sum(records[i+1]['swap_before']>records[i]['swap_after']
                                               for i in range(0,200,2)),
        progress=dict(correct=busy['correct'],incorrect=busy['incorrect'],attempts=busy['attempts'],
                      all_three=busy['all_correct'],authority_denied_checks=200,
                      service_ns=sum(v['service'] for v in loaded),
                      elapsed_ns=sum(x['process'] for x in progress),
                      a_ready_to_return=span([x['a'] for x in progress]),
                      b_ready_to_return=span([x['b'] for x in progress]),
                      private_return_to_resume=span([x['resume'] for x in progress])),
        peaks=dict(sampled_bytes=high(lambda x:x['trace']['sampled_peak_bytes']),
                   kv_required_loaded=1793064960,
                   **{k:high(lambda x:x['marker']['after'][k]) for k in
                        ('peak_footprint_bytes','peak_resident_bytes','peak_mlx_bytes')}))


def small(p,w):
    root=w['E']/'p-poll-8192-01'
    stats=p['analyze'](root)
    _,_,records=p['load'](root)
    groups={}
    for record in records:
        e,=record['events']
        check(e['n']==8192 and e['chat']['active_tokens']==134,'wrong size')
        groups.setdefault(record['arm'],[]).append(times(e,record['marker']['preload'],'deadline'))
    check(sorted(groups)==['fine','four'] and all(len(t)==8 for t in groups.values()),'arm size')
    return dict(index_sha256=p['INDEX'],advance=stats['advance'],progress_failure=True,
                memory_delta=stats['peak_change_bytes'],matched_idle=False,p95=None,
                age_bins={k:ages(v) for k,v in groups.items()})


def audit():
    warm,early,completion=map(load,PINS)
    return dict(dispatch=False,qualified=False,prompt=panel('prompt',warm,completion),
                generation=panel('generation',warm,completion),earlier8=small(early,warm))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,separators=(',',':'),allow_nan=False))
