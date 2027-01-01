"""Metadata consistency only. Synthetic scope has no privilege."""
from hashlib import sha256
import re

INDEX='a561472a7f4b894825c6bf0a6a72b280bab48e1ddfeb8d964e422163e0c876d2'
MANIFEST='87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7'
CHECKPOINT='19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754'
WORKLOAD='b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841'
COMPARATOR='f9bc231eddc25c3961ede3b296646b96e2eeaf078a12aabd38272bfe3257c64b'
ASSESSOR='977b81b97dc33a73626c6a659220d975a18b233ca31a856930db0efbbd8c23ae'


def need(v,reason):
    if not v:raise ValueError(reason)

def pin(value):
    need(type(value) is str and re.fullmatch('[0-9a-f]{64}',value) and value!='0'*64,'identity')
    return value

PROFILE='qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1'
def identity():
    def frame(*args):
        return sha256(b''.join(len(x).to_bytes(4,'big')+x for x in args)).digest()
    owner=frame(b'synthetic',b'orchard')
    return owner.hex(),frame(b'oscilla-research-prefix-v1',owner,bytes.fromhex(CHECKPOINT),PROFILE.encode()).hex()

def compare_projection(grant,source):
    """Offline metadata cross-check. Both inputs require independent host authentication."""
    need(type(grant) is type(source) is dict,'projection')
    for k,expected in dict(index=INDEX,manifest=MANIFEST,checkpoint=CHECKPOINT,workload=WORKLOAD,
                           comparator=COMPARATOR,assessor=ASSESSOR).items():
        need(grant[k]==source[k]==expected,'source')
    for k in ('tokenizer','controlEvent','controlReport','binary','enrollment','attempt','scope','binding'):
        need(pin(grant[k])==pin(source[k]),'independent identity')
    need((grant['scope'],grant['binding'])==identity() and grant['execution']==source['execution']==PROFILE,'owner identity')
    slot=grant['slot']
    need(type(slot) is type(source['slot']) is int and slot==source['slot'] and 0<=slot<=3 and
         type(grant['epoch']) is type(source['epoch']) is int and 0<=grant['epoch']==source['epoch']<2**64,'position')
    need(grant['prior']==source['prior'] and type(grant['prior']) is list and
         len(set(pin(v) for v in grant['prior']))==len(grant['prior'])==slot,'chain')
    for x in (grant,source):
        need(x['account']=='synthetic' and x['project']=='orchard' and
             type(x['controlNumber']) is int and x['controlNumber']==6,'scope')
        for key,name,session in [('receiver','agent_b','agent_b'),('donor','baseline','owner')]:
            item=x[key]
            expected=dict(name=name,session=session,project='orchard',size=8192,length=8192,
                          project_tokens=6144,path='8192/'+name+'.json',sha256=pin(source[key]['sha256']))
            need(item==expected and all(type(item[k]) is type(v) for k,v in expected.items()),'role')
    need(grant['receiver']['sha256']!=grant['donor']['sha256'] and
         source['controlPrompt']==grant['receiver']['sha256'] and source['controlRole']=='agent_b'
         and source['controlExact'] is True and source['controlForced'] is False and
         type(source['controlReused']) is int and source['controlReused']==0,'control')
    return dict(slot=slot,mode='auto' if slot in (1,2) else 'fresh',metadata_consistent=True,
                authority_proven=False,ready=False,launch=False)
