"""Audit the published control summary. No access to private trial data or device controls."""
from pathlib import Path
import json

SIZE = 261_101_056
LIMIT = 12 << 30


def need(ok, message):
    if not ok:
        raise ValueError(message)


def number(x, lo=0, hi=2**63-1):
    return type(x) is int and lo <= x <= hi


def classify(row):
    """Return a diagnostic label. Even a clean control cannot establish parity."""
    need(set(row) == {'attempt','teardown_before_done','bounded_reads','power','cpu','gpu',
                      'swap_delta','sample_count','sample_high_bytes','bytes_written',
                      'eof_ns','exit_ns','reap_ns','child','reap','supervisor','wrapper',
                      'containment','reviewer','final_guard','decision'}, 'fields')
    need(number(row['attempt'],1) and row['power']=='AC' and row['containment'] is True, 'identity')
    need(type(row['teardown_before_done']) is type(row['bounded_reads']) is bool, 'scope')
    need(len(row['cpu']) == len(row['gpu']) == 4 and
         all(len(p)==2 and all(number(v,65,100) for v in p) for p in row['cpu']) and
         all(number(v,0,15) for v in row['gpu']), 'load')
    delta = row['swap_delta']
    need(type(delta) is list and len(delta)==2 and all(number(d) for d in delta), 'swap counters')
    need(number(row['sample_high_bytes'],1,LIMIT-1) and number(row['sample_count'],2) and
         row['bytes_written']==SIZE and type(row['bytes_written']) is int, 'observation')
    need(number(row['reviewer'],0,0), 'review process')
    status = row['wrapper']
    need(number(status,0,1) and number(row['supervisor'],status,status), 'supervisor')
    t = [row[k] for k in ('eof_ns','exit_ns','reap_ns')]
    if row['final_guard']=='absent':
        need(status==1 and row['reap'] is None and row['child']==-15 and type(row['child']) is int and
             t==[None]*3 and delta==[0,0], 'incomplete transport')
        return 'hold_eof'
    need(all(number(v,1,10**9) for v in t) and t[0]<t[1]<t[2] and
         number(row['child'],0,0) and number(row['reap'],0,0), 'shutdown')
    if row['final_guard']=='swap':
        need(status==1 and any(delta), 'missing guard failure')
        return 'hold_paging'
    need(row['final_guard']=='verified' and status==0 and delta==[0,0], 'unconfirmed')
    return 'control_only'


def audit(data):
    need(set(data)=={'revision','device','layers','chunks','schedule','attempts','claims'} and
         data['revision']==1 and type(data['revision']) is int and
         data['device']=='M5 Pro 48 GiB' and number(data['layers'],2,2) and
         data['chunks']==[2048,2048] and data['schedule']==[0,2,1,3] and
         all(number(n) for n in data['chunks']+data['schedule']), 'fixture')
    need(set(data['claims'])=={'mlx_equivalent','hidden_verified','timing','quality','promotion'} and
         all(v is False for v in data['claims'].values()), 'unsupported')
    rows = data['attempts']
    need(type(rows) is list and len(rows)==3, 'history')
    seen = set()
    result = []
    for row in rows:
        label = classify(row)
        n = row['attempt']
        need(n not in seen and n > max(seen,default=0) and 'control_only' not in result, 'order')
        need(label==row['decision'], 'outcome')
        seen.add(n)
        result.append(label)
    need([r['attempt'] for r in rows]==[104,113,117] and
         result==['hold_eof','hold_paging','control_only'] and
         rows[1]['swap_delta']==[12,0], 'lost interruption')
    for i,r in enumerate(rows):
        need(r['teardown_before_done']==(i>=1) and r['bounded_reads']==(i>=2), 'version')
    return dict(decisions=result, comparable_requests=0, qualified_for_release=False)


if __name__=='__main__':
    print(json.dumps(audit(json.loads(Path(__file__).with_name('observed.json').read_bytes()))))
