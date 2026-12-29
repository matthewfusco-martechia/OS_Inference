"""Exact clocks and conditional necessary bounds for the published G64 32K panels."""
from argparse import ArgumentParser
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean
import json
import runpy

H = runpy.run_path(str(Path(__file__).resolve().with_name('replay.py')))
require = H['check']
CLOCKS = ('intended','submitted')
PARTS = ('submission','queue','service')


def elapsed(x):
    return type(x) is int and x >= 0


def rank(values):
    require(len(values) > 0 and all(elapsed(t) for t in values), 'bad time or empty cohort')
    return sorted(values)[(len(values)*95+99)//100-1]


def verify_clock(ns):
    require(all(elapsed(ns[k]) for k in CLOCKS+PARTS) and
            ns['submitted']==ns['queue']+ns['service'] and
            ns['intended']==ns['submission']+ns['submitted'], 'broken visible clock')


def witnessed(row, key, field):
    return row[field]['ns'][key]


def clocks(rows, key):
    """Account for BOTH rank positions and actual matching. Never sum marginal percentiles."""
    require(key in CLOCKS and len(rows)==100 and [p['pair'] for p in rows]==list(range(100)),
            'wrong clock or pair order')
    for i,p in enumerate(rows):
        ia,ib = (2*i,2*i+1) if i%2==0 else (2*i+1,2*i)
        require(type(p['pair']) is type(p['idle']['index']) is type(p['busy']['index']) is int and
                (p['idle']['index'],p['busy']['index'])==(ia,ib) and
                p['order']==('alone_first' if i%2==0 else 'agents_first'), 'mismatched pair')
        for who in ('idle','busy'):
            verify_clock(p[who]['ns'])
        require(p['idle']['ns']['submission']==0, 'wrong direct clock')
    ref,load = [[witnessed(p,key,who) for p in rows] for who in ('idle','busy')]
    cap = 11*rank(ref)//10
    # Stable pair index breaks ties for displaying one witness only.
    i,j = [sorted(range(100),key=lambda n:(v[n],n))[94] for v in (ref,load)]
    busy,idle = rows[j]['busy'],rows[j]['idle']
    parts = {k:busy['ns'][k]-idle['ns'][k] for k in PARTS if key=='intended' or k!='submission'}
    adjust = ref[j]-ref[i]
    require(sum(parts.values())+adjust==load[j]-ref[i], 'rank mismatch')
    over = sum(x>cap for x in load)
    return dict(idle_ns=ref[i], loaded_ns=load[j], ratio=load[j]/ref[i], gate_ns=cap,
                over_gate=over, min_rows_to_improve=max(0,over-5), shortfall_ns=max(0,load[j]-cap),
                idle_rank_pair=i, loaded_rank_pair=j, loaded_index=busy['index'], matched_idle_index=idle['index'],
                loaded_ties=load.count(load[j]), idle_ties=ref.count(ref[i]),
                trigger_value=busy['value'], matched_idle_ns=ref[j],
                loaded_components_ns={k:busy['ns'][k] for k in parts},
                matched_component_delta_ns=parts, matched_idle_minus_idle_rank_ns=adjust,
                by_order_ratio={rows[w]['order']:rank(load[w::2])/rank(ref[w::2]) for w in (0,1)})


def cap_test(fixed, queue, threshold):
    """Largest cap q such that rank95(fixed_i + min(queue_i,q)) <= threshold."""
    require(len(fixed)==len(queue)==100 and all(elapsed(x) for x in (*fixed,*queue,threshold)), 'bad cap input')
    def result(limit):
        values = [fixed[i]+min(limit,queue[i]) for i in range(100)]
        return dict(p95_ns=rank(values),over=sum(t>threshold for t in values))
    # Rows already inside the threshold cannot worsen. The sixth-smallest
    # remaining headroom is the tight integer bound. Negative => impossible.
    room = sorted(threshold-f for f,q in zip(fixed,queue) if f+q>threshold)
    limit = None if len(room)<=5 or room[5]<0 else room[5]
    if limit is not None:
        require(result(limit)['over']<=5<result(limit+1)['over'], 'bad one-ns boundary')
    return dict(tight_cap_ns=limit, impossible_at_zero=result(0)['over']>5,
                already_inside=len(room)<=5,
                clips_ms={str(ms):result(ms*1_000_000) for ms in (0,10,20)})


def min_uncovered(intervals, k):
    """Exact best common k interior phase positions. Return only the lower bound on misses."""
    require(type(k) is int and 0<=k<=5 and len(intervals)<=100 and
            all(type(l) is type(h) is Fraction and 0<l<=h<1 for l,h in intervals), 'bad phase window')
    ordered = sorted(intervals,key=lambda t:t[1])
    @lru_cache(None)
    def solve(left, n):
        if not left or not n:
            return len(left)
        # Either forgo this first interval or move a covering point to
        # its right end. All later right ends are at least as far right.
        x = ordered[left[0]][1]
        remaining = tuple(i for i in left if ordered[i][0]>x)
        return min(1+solve(left[1:],n),solve(remaining,n-1))
    return solve(tuple(range(len(ordered))),k)


def prompt_boundary(event, immediate, gate):
    # Measured poll ticks start each chat exactly under the same inbox mutex.
    # Never infer a new boundary beyond the original observed pickup.
    require(type(immediate) is bool and elapsed(gate), 'invalid gate')
    a,c = event['agent_a'],event['chat']
    p = a['polls']
    require(0<len(p)<40 and all(type(x['layer']) is type(x['rows']) is int for x in p)
            and [(x['rows'],x['layer']) for x in p]==[(2044,i+1) for i in range(len(p))],
            'not first chunk in order')
    ticks = [event['opened_ns']]+[x['at_ns'] for x in p]
    due,submit,receipt = (event[k] for k in ('due_ns','submit_ns','received_ns'))
    require(all(elapsed(t) for t in (*ticks,due,submit,receipt,c['begin_ns'],c['visible_ns'],event['value'])) and
            all(a<b for a,b in zip(ticks,ticks[1:])) and ticks[0]<due<=submit<=receipt and
            ticks[-2]<receipt<=ticks[-1]==c['begin_ns']<=c['visible_ns'] and
            due==ticks[0]+1_000_000*event['value'], 'bad receipt, earlier pickup or bad deadline')
    arrival = due if immediate else receipt
    left,right = next((x,y) for x,y in zip(ticks,ticks[1:]) if x<arrival<=y)
    service = c['visible_ns']-c['begin_ns']
    deadline = due + gate - service
    record = dict(wait=right-due+service,earlier=right<ticks[-1],fixed_miss=False,window=None)
    if right>deadline:
        if arrival>deadline:
            record['fixed_miss'] = True
        else:
            record['window'] = (Fraction(arrival-left,right-left),Fraction(deadline-left,right-left))
    return record


def prompt_falsifier(events,gate):
    require(len(events)==100, 'incomplete prompt panel')
    evidence = {}
    for immediate,name in ((False,'observed_receipt'),(True,'instant_at_due')):
        rows = [prompt_boundary(e,immediate,gate) for e in events]
        fixed = sum(r['fixed_miss'] for r in rows)
        windows = [r['window'] for r in rows if r['window'] is not None]
        misses = [fixed+min_uncovered(windows,k) for k in range(6)]
        require(misses[0]==sum(r['wait']>gate for r in rows), 'stabbing inventory')
        evidence[name] = dict(first_existing_boundary_p95_ns=rank([r['wait'] for r in rows]),
                              earlier_boundaries=sum(r['earlier'] for r in rows),fixed_misses=fixed,
                              least_scheduled_misses_by_extra_positions=misses)
    return evidence


def sensitivity(pairs, gate):
    rows = [p['busy']['ns'] for p in pairs]
    service,delay,q = [[p[k] for p in rows] for k in ('service','submission','queue')]
    return dict(scheduled_fixed_sender=cap_test([x+y for x,y in zip(service,delay)],q,gate),
                submitted=cap_test(service,q,gate),
                combined_before_service_envelope_ns=gate-rank(service),
                busy_service_p95_ns=rank(service),
                sender_over_or_equal_10ms=sum(late>=10_000_000 for late in delay),
                caveat='frozen observations only, no timing credit')


def analyze(stage, include_pairs=False):
    panel, report, items, vis, Q = H['replay'](stage)
    pairs, runs, summary = panel['pairs'],report['runs'],report['summary']
    results = {clock:clocks(pairs,clock) for clock in CLOCKS}
    gate = results['intended']['gate_ns']
    require(gate==results['submitted']['gate_ns'] and all(
        item['ratio']==panel['p95'][k]['ratio'] for k,item in results.items()), 'incorrect denominator')
    require(summary['observations_complete'] and summary['missed_target_arrivals']==0 and
            summary['target_met'] is panel['target_met'] is all(v['over_gate']<=5 for v in results.values()),
            'registered timing disagreement')
    records = [items[p['busy']['index']] for p in pairs]
    events = [r['events'][0] for r in records]
    for p,e in zip(pairs,events):
        require(e['route']=='agent_a' and e['owner_denied'] is True and e['disposition']=='served' and
                p['busy']['on_time'] and p['busy']['ns']['queue']==e['chat']['begin_ns']-e['submit_ns'] and
                p['busy']['ns']['service']==e['chat']['visible_ns']-e['chat']['begin_ns'] and
                p['busy']['ns']['submission']==e['submit_ns']-(e['due_ns'] if stage=='prompt' else e['signal_ns']),
                'lost receipt or incompatible job')
    limits = sensitivity(pairs,gate)
    if stage=='prompt':
        limits['prompt'] = prompt_falsifier(events,gate)
        measured = limits['prompt']['observed_receipt']
        require(measured['first_existing_boundary_p95_ns']==results['intended']['loaded_ns'] and
                measured['least_scheduled_misses_by_extra_positions'][0]==results['intended']['over_gate'],
                'moved original timing')
        queue = [dict(submit_to_receipt=p['busy']['ns']['to_inbox'],
                      receipt_to_eligible_poll=p['busy']['ns']['inbox_to_start']) for p in pairs]
    else:
        queue = [Q['components'](r['events'][0],r['marker']) for r in records]
        # Erase only the drain and handoff after the existing pause request.
        residual = [p['busy']['ns']['intended']-x['request_to_drain']-x['drain_to_pickup']
                    for p,x in zip(pairs,queue)]
        limits['generation'] = dict(extra_callback_count=len(queue),
            zero_after_request_p95_ns=rank(residual),zero_after_request_misses=sum(t>gate for t in residual))
    require(all(sum(q.values())==p['busy']['ns']['queue'] for q,p in zip(queue,pairs)), 'queue sum')
    for k in CLOCKS:
        results[k]['loaded_queue_ns'] = queue[results[k]['loaded_rank_pair']]
    memory = {}
    for label in ('idle','busy'):
        sub = [runs[p[label]['index']] for p in pairs]
        memory[label] = {k:max(row[k] for row in sub) for k in
                         ('sampled_peak_bytes','peak_mlx_bytes','lifetime_rss_bytes',
                          'lifetime_footprint_bytes','retention_bytes')}
        memory[label]['no_in_service_sample'] = sum(row['in_service_samples']==0 for row in sub)
    memory['kv_max_required'] = max(e[k]['admission']['required'] for e in events for k in ('agent_a','agent_b','chat'))
    roles = panel['work']['busy']['roles']
    ledger = {k:dict(jobs=x['jobs'],correct=x['exact'],ids=x['delivered_ids'],
                     enqueue_to_return_p95_ms=x['enqueue_to_return']['p95_ms']) for k,x in roles.items()}
    require([ledger[k]['correct'] for k in ('agent_a','agent_b','chat')]==[0,100,100] and
            panel['work']['busy']['all_jobs_exact_panels']==0 and
            summary['matched_active_states']==vis['checked_jobs']==400, 'quality mismatch')
    result = dict(profile=stage, pins=H['PINS'][stage], binary=panel['eligibility']['binary'],
        ring=panel['eligibility']['ring'],p95=results, timing_met=panel['target_met'],
        release_qualified=False, authority=False, budget_sensitivity=limits, memory=memory,
        quality=dict(loaded=ledger, loaded_all_correct_panels=0, matched_states=400,
                            exact_loaded_per_minute=summary['correct_per_minute'],
                            cancellations=vis['cancelled_jobs'],deferrals=vis['deferred_jobs']),
        within_child_swapouts=summary['swapouts'], missed_samples=summary['missed_polls'],
        process_gaps=Q['gaps'](items),
        mean_components_ns={k:mean(p['busy']['ns'][k] for p in pairs) for k in PARTS},
        mean_matched_deltas_ns={k:mean(p['busy']['ns'][k]-p['idle']['ns'][k] for p in pairs) for k in PARTS},
        queue_share={k:sum(q[k] for q in queue)/sum(p['busy']['ns']['queue'] for p in pairs)
                     for k in queue[0]})
    if include_pairs:
        # Only registered pair indices, timings and outcomes. No prompts or predictions.
        result['pairs']=[dict(pair=p['pair'],order=p['order'],value=p['busy']['value'],
            busy_index=p['busy']['index'],idle_index=p['idle']['index'],queue_parts_ns=queue[i],
            loaded_work=p['busy']['work'],idle_work=p['idle']['work'],
            idle=p['idle']['ns'],busy=p['busy']['ns'],loaded_ns=p['busy']['elapsed'],
            idle_ns=p['idle']['elapsed'])
            for i,p in enumerate(pairs)]
    return result


def audit(include_pairs=False):
    reports = {s:analyze(s,include_pairs) for s in ('prompt','generation')}
    require(reports['prompt']['binary']==reports['generation']['binary'] and
            [r['ring'] for r in reports.values()]==['two','one'], 'different binary or ring')
    return dict(schema=1, screen=H['PINS']['screen'], tails=reports, admission=False)


if __name__=='__main__':
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--pairs',action='store_true')
    print(json.dumps(audit(arg.parse_args().pairs),sort_keys=True,separators=(',',':'),allow_nan=False))
