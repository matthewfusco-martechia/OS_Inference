"""Public control 06 and receipt consistency. No private inputs or execution authority."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT/'Review/docs/prefill/project-cycle2/evidence/c-screen-8192-02'
SUMMARY = '9e74922982e9cdbf3004a06b39a9e8b4d8d9362fb834131fa64756731ba05332'
RULES = 'ae81886a97af0bb6f35feecfa17444e460055cf3ef8809793ad4f2f80de2d4b0'
MODES = ("fresh","auto","auto","fresh")
ROW = 46080


def require(ok):
    if not ok:
        raise ValueError("disabled or inconsistent position")


def _canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def _pin(value):
    require(type(value) is str and len(value)==64 and value!="0"*64 and
            all(c in "0123456789abcdef" for c in value))
    return value


def _open(pair):
    require(type(pair) is tuple and len(pair)==2)
    pin,raw = pair
    require(type(raw) is bytes and len(raw)<=16384 and sha256(raw).hexdigest()==_pin(pin))
    value = json.loads(raw.decode("utf8"))
    require(type(value) is dict and raw==_canonical(value))
    return value


def _cost(slot):
    require(type(slot) is int and 0<=slot<4)
    hit = 6144 if MODES[slot]=="auto" else 0
    return dict(mode=MODES[slot],reused=hit,processed=8192-hit,selected=hit*ROW,
                held=6144*ROW,private=(8704-hit)*ROW,protected=2560*ROW,
                reserved=(6144+8704-hit+2560)*ROW)


def check_history(grant, slot, enrollment, previous):
    # This checks structure only. Synthetic records can pass. No authorization is issued.
    _cost(slot)
    require(type(grant["slot"]) is int and slot==grant["slot"] and
            type(previous) is tuple and len(previous)==slot)
    plan = _open(enrollment)
    require(enrollment[0]==grant["enrollment"])
    common = {k:v for k,v in grant.items() if k not in ("enrollment","attempt","slot","prior")}
    attempts = plan["attempts"]
    require(type(attempts) is list and len(attempts)==4 and
            len(set(_pin(a) for a in attempts))==4 and attempts[slot]==grant["attempt"])
    require(_canonical(plan)==_canonical(dict(version=1,common=common,attempts=attempts,modes=list(MODES))))
    chain,donor,end = [],None,0
    seen = set()
    for i,pair in enumerate(previous):
        r = _open(pair)
        donor = donor or _pin(r["donor"])
        start,finish = r["startNS"],r["reapNS"]
        require(type(start) is type(finish) is int and end<start<finish<2**64)
        end = finish
        expected = dict(version=1,enrollment=enrollment[0],attempt=attempts[i],slot=i,
                        prior=chain,donor=donor,startNS=start,reapNS=finish,**_cost(i),
                        observer=_pin(r["observer"]),terminal=_pin(r["terminal"]),
                        review=_pin(r["review"]),workerExit=0,supervisorExit=0,verifierExit=0,
                        reaped=True,contained=True,accepted=True,guards=True,isolated=True,
                        exact=True,memoryVerified=True,retired=True)
        require(_canonical(r)==_canonical(expected) and pair[0] not in chain)
        links = {pair[0],r["observer"],r["terminal"],r["review"]}
        require(len(links)==4 and not links.intersection(seen))
        seen.update(links)
        chain.append(pair[0])
    require(type(grant["prior"]) is list and chain==grant["prior"])
    return dict(position=slot, donor=donor, authorized=False, launch=False, cost=_cost(slot))



def read(path, digest):
    raw=path.read_bytes()
    require(path.resolve(strict=True)==path and sha256(raw).hexdigest()==_pin(digest))
    return raw


def historical():
    read(HERE/'policy.py',RULES)
    p=runpy.run_path(str(HERE/'policy.py'))
    for name,k in (('scripts/project/verify.py','COMPARATOR'),
                   ('scripts/project/workload.py','WORKLOAD'),
                   ('Research/PrefixWorker/review.py','ASSESSOR')):
        read(ROOT/name,p[k])
    index=json.loads(read(DOC/'index.json',p['INDEX']))['files']
    spec,report,record=[json.loads(read(DOC/'data'/k,index[k]))
                        for k in ('plan.json','verified.json','06.json')]
    require(spec['checkpoint_sha256']==p['CHECKPOINT'] and
            spec['fixture_hashes']['manifest.json']==p['MANIFEST'])
    run=report['runs'][6]
    event,=record['events']
    require(record['index']==6 and report['complete'] is True
            and type(report['verified']) is int
            and report['verified']==len(spec['commands'])==len(report['runs'])==42
            and record['pin']==report['pin']==index['plan.json'] and report['profile']=='screen' and
            run['command'][2:]==['natural','0','0','alone','agent_b'] and
            run['count']==run['exact']==1 and run['loaded'] is False)
    require(spec['n']==event['length']==event['size']==run['processed']==8192
            and event['case']=='agent_b' and event['slot']==1
            and event['prompt_sha256']==spec['fixture_hashes']['8192/agent_b.json']
            and run['forced'] is event['forced'] is event['reuse_enabled'] is False
            and event['reused']==0 and event['allocated_bytes']==8704*ROW)
    _pin(event['cache_sha256'])
    ids=event['ids']
    stop=spec['stop_inclusive']
    require(len(ids)==run['emitted']==28 and ids[-1] in stop and not set(ids[:-1]).intersection(stop)
            and all(type(i) is int and 0<=i<151936 for i in ids)
            and event['active_tokens']==8192+len(ids)-1==8219)
    require(spec['reserve']==2560*ROW and spec['limit']==2560<<20
            and spec['resident_limit_exclusive']==12<<30)
    return dict(length=8192,control=6,processed=8192,reused=0,predictions=len(ids),
                active_rows=event['active_tokens'],exact=True,natural_stop=True)


def verify(record):
    h=record['historical']
    ref=historical()
    require(_canonical({k:h[k] for k in ref})==_canonical(ref))
    require(h['authority_proven'] is h['checkpoint_loaded'] is h['launch'] is h['model_replayed']
            is h['foreign_detected'] is record['usable_for_timing'] is False
            and h['historical_state_matched'] is True and h['authenticated_files']==37
            and _canonical([record['model_positions_run'],record['automatic_hits_measured']])==b'[0,0]\n')
    _pin(h['package'])
    rows=[_cost(i) for i in range(4)]
    for key,values in [('synthetic_slot_order',[r['mode'] for r in rows]),
                       ('private_row_capacity',[r['private']//ROW for r in rows]),
                       ('reserved_including_donor_and_chat_bytes',[r['reserved'] for r in rows])]:
        require(_canonical(record[key])==_canonical(values))
    require(all(r['reserved']==r['held']+r['private']+r['protected']<=2560<<20 and
                r['reused']+r['processed']==8192 for r in rows))
    return dict(control=ref,planned=rows,authorized=False,launch=False,timing=False)


if __name__=='__main__':
    print(json.dumps(verify(json.loads(read(HERE/'observed.json',SUMMARY))),sort_keys=True))
