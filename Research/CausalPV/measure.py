"""Classify all returned words. A difference rejects exact arithmetic, including signed zero."""
import hashlib
from pathlib import Path
import runpy,sys
O='0b99cfe50f79dc2f2eaf25ee82ea5aedfe0a3acb21a812195f702c252767705e'

def need(value,name):
    if not value:raise ValueError(name)

def sha(data):return hashlib.sha256(data).hexdigest()
def oracle():
    path=Path(__file__).resolve().with_name('oracle.py')
    need(path.resolve(strict=True)==path and sha(path.read_bytes())==O,'oracle')
    return runpy.run_path(str(path))

NAMES=(('metadata',0,8),('max_before',8,9),('max_after',9,10),
       ('factor',10,11),('sum_before',11,12),('sum_scaled',12,13),('sum_after',13,14),
       ('reciprocal',14,15),('score_scale',15,16),
       ('dot',16,48),('masked',48,80),('probability',80,112),
       ('carry_before',112,240),('carry_scaled',240,368),('pv_first16',368,496),
       ('pv_last16',496,624),('normalized',624,752),('padding',752,768))

def record_stats():
    return dict(words=0,different=0,zero_sign=0,nonfinite=0,absent=0,max_ulp=0,first=None)

def measure(t,actual,gold,key,width,*,data=True,dead=False):
    need(len(gold)==len(actual),'range')
    t['words']+=len(gold)
    if actual==gold:return
    sign=1<<(width-1)
    poison=2*sign-1
    exp=0xff<<(width-9)
    def ordinal(a):
        return (sign-(a^sign)) if a&sign else sign+a
    for i,(got,want) in enumerate(zip(actual,gold)):
        if got==want:continue
        t['different']+=1
        if t['first'] is None:t['first']=[*key,i,got,want]
        if dead or not data:continue
        if (got|want)==sign:t['zero_sign']+=1
        if got&exp==exp:
            t['nonfinite']+=1
            if got==poison:t['absent']+=1
        else:t['max_ulp']=max(t['max_ulp'],abs(ordinal(got)-ordinal(want)))

def inspect(inputs,raw):
    a=oracle()
    need(sys.byteorder=='little' and type(raw) is bytes and type(inputs) is bytes,'layout')
    need(len(raw)==93323264==a['OUTPUT'] and len(inputs)==67108864 and sha(inputs)==a['INPUT_SHA'],'identity')
    view=memoryview(raw)
    result={}
    def tracker(name):
        if name not in result:result[name]=record_stats()
        return result[name]
    for absolute in range(4096):
        want=memoryview(a['context'](absolute)).cast('H')
        left=absolute*10240
        for role,start in (('service',left),('instrumented',left+41943040)):
            measure(tracker(role),view[start:start+10240].cast('H'),want,[absolute],16)
    start=83886080
    holes=0
    for key,gold in a['records']():
        actual=view[start:start+3072].cast('I')
        want=memoryview(gold).cast('I')
        start+=3072
        if gold==a['POISON']:
            holes+=1
            measure(tracker('absent_slab'),actual,want,key,32,dead=True)
        else:
            for name,i,j in NAMES:
                dead=name=='padding' or (name in ('reciprocal','normalized') and key[4]!=2)
                measure(tracker('preserved_'+name if dead else name),actual[i:j],want[i:j],key,32,data=name!='metadata',dead=dead)
    need(start==len(raw) and holes==256,'trace coverage')
    need(sum(v['words']*(2 if k in ('service','instrumented') else 4) for k,v in result.items())==len(raw),'total coverage')
    passed=all(not v['different'] for v in result.values())
    try:
        simple=a['score'](inputs,raw)
    except ValueError as e:
        need(not passed,'contradiction')
        simple={'rejected':str(e)}
    else:
        need(passed,'score contradiction')
    need(passed==(sha(raw)==a['GOLD_SHA']),'unaccounted difference')
    return dict(exact=passed,paired=view[:41943040]==view[41943040:83886080],total_words=sum(x['words'] for x in result.values()),
        output=sha(raw),direct=simple,stages=result,mlx=False,model=False,timing=False)
