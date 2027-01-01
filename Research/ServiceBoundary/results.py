"""Recompute aggregate decisions for the independently observed layer boundaries."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

HERE = Path(__file__).resolve().parent
module = HERE/'boundary.py'
if sha256(module.read_bytes()).hexdigest()!='2136706bb5ef03a0d9dacbd953d6e7cf50e529c8ce68d25f2b3c4df5b7ad556a':
    raise ValueError('layout drift')
boundary = runpy.run_path(str(module))
base = runpy.run_path(str(HERE/'audit.py'))
need, number = base['need'], base['number']
LAYOUT = {(chunk,name):(start,size) for chunk,name,start,size,_,_ in boundary['layout']()}


def evaluate(results):
    """Read aggregate data only. The public summary is not launch authority."""
    need(type(results) is list and 1 <= len(results) <= 2, 'coverage')
    verdict = []
    seen = set()
    for i, obs in enumerate(results):
        need(type(obs) is dict and set(obs)=={'layer','blocks','bytes','input_bytes','samples','sample_high_bytes',
             'cpu','gpu','swap_delta','statuses','changes','input','expected','observed','decision'}, 'schema')
        need(number(obs['layer'],i,i) and number(obs['blocks'],24,24) and
             number(obs['input_bytes'],58_720_256,58_720_256) and
             number(obs['bytes'],148_242_432,148_242_432), 'size')
        need(number(obs['samples'],2) and number(obs['sample_high_bytes'],1,(12<<30)-1), 'footprint')
        need(len(obs['cpu'])==len(obs['gpu'])==4 and
             all(len(p)==2 and all(number(x,65,100) for x in p) for p in obs['cpu']) and
             all(number(x,0,15) for x in obs['gpu']), 'admission')
        need(set(obs['statuses'])=={'child','reap','supervisor','wrapper','review','scoring'} and
             all(number(v,0,0) for v in obs['statuses'].values()) and
             len(obs['swap_delta'])==2 and all(number(d,0,0) for d in obs['swap_delta']), 'eligibility')
        raw, expected, actual = (obs[k] for k in ('input','expected','observed'))
        need(all(boundary['token'](h) for h in (raw,expected,actual)) and
             raw not in (expected,actual) and raw not in seen, 'provenance')
        seen.add(raw)
        changed = obs['changes']
        need(type(changed) is list and (expected==actual)==(len(changed)==0), 'agreement')
        end = 0
        for item in changed:
            need(set(item)=={'chunk','field','byte','wire_byte'} and number(item['chunk'],0,1), 'change')
            key = (item['chunk'],item['field'])
            need(key in LAYOUT, 'field')
            start, width = LAYOUT[key]
            need(start>=end and number(item['byte'],0,width-1) and
                 number(item['wire_byte'],start,start+width-1) and
                 item['wire_byte']==start+item['byte'], 'coordinates')
            end = start+width
        decision = 'hold_divergence' if changed else 'exact_boundary'
        need(obs['decision']==decision and (not changed or i==len(results)-1), 'stop rule')
        verdict.append(dict(layer=i, matched_blocks=24-len(changed), decision=decision))
    return dict(layers=verdict, comparable_requests=0, timing=False, hidden_verified=False,
                standard_qualified=False, promotion=False)


if __name__=='__main__':
    print(json.dumps(evaluate(json.loads((HERE/'comparison.json').read_bytes()))))
