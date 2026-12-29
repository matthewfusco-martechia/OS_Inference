"""Additional accounting on the previously verified native cache-width comparison.

Use only after ProjectNativeWidthCheck and the catalog have replayed the same
sealed report. This check receives the original grades, never tokenizes or
rescales answers, and makes no decision about production dispatch.
"""
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

PIN = 'bc6fe5349a7e3826327ad4f790cc3e55099ecb146be76d628f603977a4fcee29'
INDEX = '393c064878c8365e5626ca54cf70de7e1142b0b175641dafc766ddbeae93823d'
ARMS = ('g64','k32')
NAMES = ('baseline','agent_b','held_out_dictionary','held_out_logbook',
         'archive_dictionary','archive_logbook','agent_a','chat')
ORDER = ('k32','g64','g64','k32','k32','g64','g64','k32')
FIELDS = (4,4,8,8,8,8,4,4)
BYTES = {'g64':46080,'k32':48640}
CAP = 12 << 30
PACKAGE = Path(__file__).resolve().parents[2]/'Review/docs/prefill/project-cycle2/evidence/widths-01'


def need(valid, reason):
    if not valid:
        raise ValueError(reason)


def hash_bytes(b):
    return sha256(b).hexdigest()


def body(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def file(path, pin):
    need(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<8<<20,'file')
    b=path.read_bytes()
    need(hash_bytes(b)==pin,'unverified file')
    return json.loads(b)


def positive(x):
    return type(x) in (int,float) and isfinite(x) and x>0


def read(root=PACKAGE):
    idx=file(root/'index.json',INDEX)
    report=file(root/'verified.json',idx['report_sha256'])
    hashes=idx['files']
    need(idx['study']['pin']==PIN and idx['study']['stopped'] is False and
         idx['study']['evidence']==report['evidence_sha256']==hash_bytes(body(hashes)+b'\n'),
         'different evidence')
    data=root/'data'
    names={'plan.json'}|{f'{i:02}.{k}.json' for i in range(16) for k in ('attempt','trace','result')}
    need(names==set(hashes)=={f.name for f in data.iterdir()},'incomplete group')
    return report,hashes,{n:file(data/n,hashes[n]) for n in names}


def verify(report,hashes,data):
    need(report['complete'] is True and report['partial'] is False and
         report['attempts']==report['processes']==len(report['rows'])==16 and
         report['plan_sha256']==hashes['plan.json']==PIN and
         len(report['pairs'])==8 and not report['failures'] and
         report['release_qualified'] is False and report['matched_through_stop']==16 and
         report['matched_ids']==report['compared_ids']==1024,'incomplete or changed study')
    return verify_rows(report['rows'],hashes,data)


def verify_rows(rows,hashes,data):
    plan=data['plan.json']
    need(len(plan['jobs'])==16,'wrong schedule')
    prev=PIN
    prev_end=0
    for i,r in enumerate(rows):
        j=plan['jobs'][i]
        case=NAMES[i//2]
        arm=ORDER[i//2]
        if i%2:arm=ARMS[1-ARMS.index(arm)]
        key=32 if arm=='k32' else 64
        n=f'{i:02}'
        t=data[n+'.trace.json']
        o=data[n+'.result.json']
        q=t['route']
        need(data[n+'.attempt.json']==dict(index=i,plan=PIN,previous=prev) and
             t['previous_sha256']==prev and i==j['index']==r['index']==t['index']
             and r['arm']==j['arm']==q['profile']==arm and j['name']==r['case']==case and
             t['binary_sha256']==plan['registered_cli'][arm] and
             t['checkpoint_sha256']==plan['checkpoint'] and
             j['prompt_file_sha256']==q['prompt_sha256'],'wrong process')
        prev=hashes[n+'.trace.json']
        need(q['arm']=='native' and q['audit'] is False and q['active_kv'] is None and
             q['n']==32704 and q['limit']==64 and q['reused']==o['reused_tokens']==0 and
             q['pitch']==33792 and q['kg']==key and q['vg']==64 and
             o['kv_group_size']==(64 if arm=='g64' else dict(key=32,value=64)) and
             q['pitch']*BYTES[arm]==j['allocated']==o['kv_allocated_bytes']==r['allocation_bytes'],
             'route drift')
        ids=o['token_ids']
        v=r['visible_ids']
        need(o['text'] is None and o['prompt_ids'] is None and len(ids)==64 and
             type(v) is int and 0<=v<=64 and r['stop_id']==(ids[v] if v<64 else None) and
             hash_bytes(body(ids))==r['ids_sha256'] and
             hash_bytes(body(ids[:v+1]))==r['through_stop_sha256'] and
             r['matched_anchor'] is True and r['matched_through_stop'] is True and
             r['matching_ids']==64 and r['first_changed_index'] is None and
             not r['failures'] and r['foreign_marker'] is False,'unverified output')
        f=r['fields']
        need(type(r['strict']) is bool and len(f)==FIELDS[i//2] and
             all(type(b) is bool for b in f.values()) and sum(f.values())==r['correct'] and
             (not r['strict'] or (r['visible'] and v<64 and r['format_ok'] and all(f.values()))),
             'score drift')
        need(t['exit_code']==0 and t['power_start']==t['power_end']=='AC Power' and
             t['swapouts']==0 and len(t['samples'])==r['samples']>0 and
             len(t['missed'])==r['confirmed_exit_misses']==int(t['exit_poll']) and
             0<t['sampled_peak_bytes']==r['sampled_peak_bytes']<CAP,'resource stop')
        need(all(positive(r[k]) and r[k]==o[k] for k in ('ttft_s','first_text_s','decode_tps'))
             and t['spawn_ns']==r['spawn_ns']>prev_end and t['elapsed_s']==r['elapsed_s'] and
             isclose((r['end_ns']-r['spawn_ns'])*1e-9,t['wall_s'],abs_tol=1e-6) and
             isclose(r['forced_completion_s'],r['ttft_s']+63/r['decode_tps'],abs_tol=1e-6) and
             r['ttft_s']<=r['first_text_s']<=r['forced_completion_s']<=r['elapsed_s'],'clock drift')
        prev_end=r['end_ns']
    return rows


def arm_cost(part):
    complete=sum(r['strict'] for r in part)
    seconds={k:sum(r[k] for r in part) for k in ('elapsed_s','forced_completion_s')}
    return dict(requests=len(part),correct=complete,wrong=len(part)-complete,
                correct_fields=sum(r['correct'] for r in part),
                possible_fields=sum(len(r['fields']) for r in part),
                stopped=sum(r['stop_id'] is not None for r in part),
                ttft_mean_s=sum(r['ttft_s'] for r in part)/len(part),
                text_mean_s=sum(r['first_text_s'] for r in part)/len(part),
                forced_median_s=median(r['forced_completion_s'] for r in part),
                clocks_s=seconds,
                wrong_process_s=sum(r['elapsed_s'] for r in part if not r['strict']),
                correct_per_min={k:60*complete/s for k,s in seconds.items()},
                peak_sample=max(r['sampled_peak_bytes'] for r in part),
                exit_polls=sum(r['confirmed_exit_misses'] for r in part),
                allocation=max(r['allocation_bytes'] for r in part))


def summary(rows):
    need(len(rows)>=2 and len(rows)%2==0,'unpaired')
    for left,right in zip(rows[::2],rows[1::2]):
        need({left['arm'],right['arm']}==set(ARMS) and left['case']==right['case'] and
             set(left['fields'])==set(right['fields']),'unmatched')
    return {k:arm_cost([r for r in rows if r['arm']==k]) for k in ARMS}


def accounting(report,hashes,data):
    rows=verify(report,hashes,data)
    arms=summary(rows)
    for k,values in arms.items():
        parent=report['profiles'][k]
        need(values['correct']==parent['strict'] and values['correct_fields']==parent['correct'] and
             values['possible_fields']==parent['fields'] and values['stopped']==parent['stops']
             and values['exit_polls']==parent['exit_misses'] and values['peak_sample']==parent['sampled_peak_bytes']
             and values['allocation']==parent['allocation_bytes'],'aggregate drift')
    changes={}
    for i,case in enumerate(NAMES):
        by_arm={r['arm']:r for r in rows[2*i:2*i+2]}
        a,b=(by_arm[k] for k in ARMS)
        changes[case]=dict(
            gained=sorted(k for k,v in a['fields'].items() if not v and b['fields'][k]),
            lost=sorted(k for k,v in a['fields'].items() if v and not b['fields'][k]),
            strict_change=int(b['strict'])-int(a['strict']),
            time_change_s=b['elapsed_s']-a['elapsed_s'],
            sampled_difference=b['sampled_peak_bytes']-a['sampled_peak_bytes'])
    # Never infer an independent document count from prompt permutations.
    groups={k:[i for i,x in enumerate(ORDER) if x==k] for k in ARMS}
    groups.update({'omit_'+name:[i for i in range(8) if i!=j] for j,name in enumerate(NAMES)})
    groups['all']=list(range(8))
    scenarios={}
    for name,indices in groups.items():
        part=summary([r for i in indices for r in rows[2*i:2*i+2]])
        a,b=(part[k] for k in ARMS)
        scenarios[name]=dict(
            correct_delta_per_process_minute=b['correct_per_min']['elapsed_s']-a['correct_per_min']['elapsed_s'],
            ttft_mean_delta_s=b['ttft_mean_s']-a['ttft_mean_s'],
            forced_mean_delta_s=(b['clocks_s']['forced_completion_s']-a['clocks_s']['forced_completion_s'])/len(indices))
    passed=all(v['ttft_mean_delta_s']<=0 and v['forced_mean_delta_s']<=0 for v in scenarios.values())
    need(report['no_mean_loss'] is passed,'different timing decision')
    return dict(plan=PIN,evidence=report['evidence_sha256'],profiles=arms,
                paired_changes=changes,first_arm_and_omissions=scenarios,
                original_timing_gate=passed,ceiling_bytes=CAP,
                clock_scope='summed forced work, including wrong answers, without queue waits',
                independent_document_count=None,natural_answer_latency=None,
                simultaneous_service=None,active_state_comparison=False,eligible_for_selection=False)


if __name__=='__main__':
    print(json.dumps(accounting(*read()),sort_keys=True,indent=2,allow_nan=False))
