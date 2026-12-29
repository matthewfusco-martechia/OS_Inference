"""Diagnostic clock validator layered on authenticated controls. Never a permit."""
from pathlib import Path
import runpy

S=runpy.run_path(str(Path(__file__).resolve().with_name('stage.py')))
NAMES=S['NAMES']
MS=1_000_000
EARLY,LATE=638,1240
HOLD=12 << 30

def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def integer(x):
    return type(x) is int and 0<=x<1<<64


def ordered(ts):
    need(all(integer(t) and t for t in ts) and list(ts)==sorted(ts),'inconsistent timebase')


def strip(event,arm,deadline,shards,preload_last_ns):
    """Validate on a common monotonic origin, then return a clean copy for normal replay.

    Caller must independently bind arm, deadline and exact page-rounded shard lengths.
    The original warm, visibility, quality, authority and stop checks remain mandatory.
    """
    c=event['chat']
    front=dict(c)
    z=front.pop('weight_window')
    need(set(z)==set(NAMES) and all(integer(v) for v in z.values()),'invalid receipt')
    need(arm in ('trace','request') and type(deadline) is int and deadline in (0,EARLY,LATE)
         and event['n']==32704 and event['value']==deadline and event['owner_denied'] is True
         and event['mode']==('deadline' if deadline else 'alone')
         and event['route']==('agent_a' if deadline else 'alone')
         and event['disposition']==('served' if deadline else 'direct'),'ineligible workload')
    need(z['schema']==1 and z['submitted']==7 and z['waited']==6 and c['status']=='served'
         and c['active_tokens']==166 and c['allocated_bytes']==23592960 and c['reused']==0
         and c['admission']['required']==(1557135360 if deadline else 23592960)
         and c['admission']['limit']==2560<<20 and c['admission']['reserve']==117964800
         and c['admission']['accepted']==1,'failed or changed path')
    need(tuple(shards)==(z['shard0'],z['shard1']) and
         all(integer(x) and x>0 and x%16384==0 for x in shards),'incorrect mappings')
    request=int(arm=='request')
    need((z['action'],z['requests'],z['ends'],z['allocations'])==(1+request,request,request,2*request)
         and (z['allocated_size']>=sum(shards) if request else z['allocated_size']==0),
         'missing, partial or leaked request')
    cb=c['callback_times_ns']
    need(len(cb)==7 and cb[0]==c['first_callback_ns'] and len(c['ids'])==7
         and c['ids'][-1]==151645 and 151645 not in c['ids'][:-1],'wrong stop')
    due=event['due_ns'] if deadline else event['submit_ns']
    ordered([preload_last_ns,event['clock_ns'],z['arm_ns'],z['armed_ns'],
             event['opened_ns'] if deadline else due,due,event['submit_ns'],
             event['received_ns'],c['begin_ns'],cb[0],c['visible_ns'],
             *[z[k] for k in NAMES[7:15]],*cb[1:],z['drop_ns'],z['dropped_ns'],
             c['gate_ns'],c['return_ns'],event['end_ns']])
    if deadline:
        need(due==event['opened_ns']+deadline*MS,'deadline drift')
    whole=cb[1]-cb[0]
    # Device interval lengths only, no subtraction of host and device timestamps.
    span=z['ready0_ns']-z['encode0_ns']
    for name in ('kernel_duration','gpu_duration'):
        need(0<z[name]<=span+1000,'missing or impossible command interval')
    parts=dict(return_from_callback=z['begin_ns']-cb[0],
               wrap=z['bound_ns']-z['begin_ns'],encode=z['encode0_ns']-z['bound_ns'],
               commit=z['commit0_ns']-z['encode0_ns'],
               enqueue_second=z['wait0_ns']-z['commit0_ns'],
               wait=z['ready0_ns']-z['wait0_ns'],deliver=cb[1]-z['ready0_ns'])
    need(sum(parts.values())==whole,'lost work')
    out=dict(arm=arm,deadline=deadline,gap=whole,parts=parts,first_gpu=z['gpu_duration'],
             age=cb[0]-preload_last_ns,first_kernel=z['kernel_duration'],
             setup=(event['opened_ns'] if deadline else event['submit_ns'])-event['clock_ns'],
             teardown=z['dropped_ns']-z['drop_ns'],service=event['end_ns']-event['clock_ns'],
             scheduled=c['visible_ns']-due,submitted=c['visible_ns']-event['submit_ns'],
             stop=cb[-1]-due,stop_submitted=cb[-1]-event['submit_ns'],
             returned=c['return_ns']-due,returned_submitted=c['return_ns']-event['submit_ns'])
    return dict(event,chat=front),out


def discriminate(controls):
    """Falsifier only. Accept four full replays in exact E,L,L,E order."""
    need([(x['arm'],x['deadline']) for x in controls]==
         [('trace',n) for n in (EARLY,LATE,LATE,EARLY)],'wrong diagnostic controls')
    tests=[]
    for early,late in ((controls[0],controls[1]),(controls[3],controls[2])):
        def suspected(row):
            # Only test if the delay occurs after encoding the first command.
            p=row['parts']
            need(sum(p.values())==row['gap'],'modified control')
            return p['commit']+p['wait']
        tests.append(dict(exposure=early['age']<1100*MS and late['age']>=1200*MS,
                          reproduced=early['gap']<=45*MS and late['gap']>=80*MS,
                          localized=suspected(late)-suspected(early)>=50*MS,
                          gpu_bounded=late['first_gpu']<=early['first_gpu']+10*MS))
    return dict(observable=all(all(t.values()) for t in tests),tests=tests,authorized=False)


def schedule():
    """One paired screen. Each block includes a new direct control in both variants."""
    jobs=[]
    for i,n in enumerate((EARLY,LATE,LATE,EARLY)):
        sides=['trace','request'][::1 if i in (0,2) else -1]
        for arm in sides:
            for deadline in ((0,n) if i<2 else (n,0)):
                jobs.append((arm,deadline))
    return jobs


def evaluate(rows):
    """Supplement to full warm replay, never a replacement for it or the memory ledger."""
    need([(x['arm'],x['deadline']) for x in rows]==schedule(),'missing or reordered launch')
    peaks=('sampled','footprint','rss','mlx')
    visible=('scheduled','submitted')
    finish=('stop','stop_submitted','returned','returned_submitted')
    for x in rows:
        need(x['replayed'] is True and x['exact_reference'] is True and
             x['control_grades']==([False,True,True] if x['deadline'] else [True])
             and all(type(y) is bool for y in x['control_grades'])
             and x['interrupted']==bool(x['deadline']) and type(x['interrupted']) is bool
             and integer(x['missed']) and integer(x['swaps']) and x['missed']==x['swaps']==0
             and x['within_and_between_stable'] is True and x['consumption_observed'] is True,
             'invalid grade, endpoint or safety')
        need(all(integer(x[k]) and 0<x[k]<HOLD for k in peaks),'resource hold')
        durations=visible+finish+('elapsed','service','gap')+(
            ('agent_a','agent_b','agents_last') if x['deadline'] else ())
        need(all(integer(x[k]) and 0<x[k]<=x['elapsed'] for k in durations)
             and integer(x['setup']) and x['setup']<=x['elapsed'],'invalid durations')
    holds=[]
    for loaded in (False,True):
        for metric in peaks:
            def maximum(arm):
                return max(x[metric] for x in rows if x['arm']==arm and bool(x['deadline'])==loaded)
            if maximum('request')>maximum('trace'):
                holds.append(('loaded' if loaded else 'idle')+'_'+metric)
    for i in range(4):
        block=rows[4*i:4*i+4]
        for loaded in (False,True):
            sides={x['arm']:x for x in block if bool(x['deadline'])==loaded}
            t,u=sides['trace'],sides['request']
            changes=visible+finish+('elapsed','service')+(
                ('agent_a','agent_b','agents_last') if loaded else ())
            # The interval starts before arming. For user clocks also charge
            # the entire additional setup even if the original sender starts later.
            gain={k:t[k]-u[k]-(max(0,u['setup']-t['setup']) if k in visible+finish else 0)
                  for k in changes}
            if any(-100*gain[k]>(3 if loaded else 1)*t[k] for k in changes):
                holds.append(f'block_{i}_'+('loaded' if loaded else 'idle')+'_regression')
            if loaded and t['deadline']==EARLY and max(t['age'],u['age'])>=1100*MS:
                holds.append(f'block_{i}_early_exposure')
            def blocked(x):
                return x['parts']['commit']+x['parts']['wait']
            if t['deadline']==LATE and (min(t['age'],u['age'])<1200*MS or
                blocked(t)-blocked(u)<40*MS or
                t['gap']<80*MS or u['gap']>50*MS or
                t['gap']-u['gap']<50*MS or min(gain[k] for k in finish)<40*MS):
                holds.append(f'block_{i}_no_transfer')
    return dict(holds=holds,diagnostic_only=not holds,wrong_a=8,p95=None,authorized=False)
