"""Offline source checks, physical byte ledger and the published-report cross-check.

No launch or engine import. The only generated sources are inert CPU unit inputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
R = DEV/'Review/Research'
E = DEV/'Review/docs/prefill/project-cycle2/evidence'
ENGINE = DEV/'Sources/OscillaEngine'
TRIAL = ('fit-trial-01','3705ead46f1c07780fe3599233f044055b3c35bf343f273ffd85d06f80f0c100',
         'de3955ca7be3aa860f3e4dc796cc0adfee4e3dc93b13ef97ac860442c17ef7b3',
         'e9381e8d585774d70da6b5b6df7c48a3d0be321fa2ec4455b8fb2ca6d05e30ef')
OPERAND = ('fit-operand-02','e57e89fc6f7ad7f2c305d038252d111c213708d9ffcb45f94bff3ea422a8fb4f',
           'cae2a10104eb8e23a94d2cdf46dc1b63a6316afda3546eed2186e8959ddd60a7',
           '2410489f13f92ea83afea34165d226cf98ac45a67232a84cc1fb2537d83733b6')
STAGE = 'fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8'
OP_STAGE = '0df9b4e8acfdce5732954097950fcc3e9904f5bb43045581136da3b87a25bcb8'
CHECKPOINT = '19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754'
BASE = '82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637'
PINS = {
    'ProjectFitTrial/study.py':'a08adc512425fab1eb92d52d6c04a2ce37bfd16a9b2a32bc52de7d932b994d7e',
    'ProjectFitTrial/review.py':'a3d0cdc393d11519a7b8a3c3ccdb6115f041d6b06ad8015f0f8225abfd3856b7',
    'ProjectFitRead/stage.py':'d77c94d42da4e71c1c67bed565bdc7524c681ca87f0b3c645a74d4396f6db466',
    'ProjectFitRead/Fit.swift.in':'58cde6026b2434cba52ba15c907178eefbc1328b1531c0acd1232a1165ec2e2b',
    'ProjectFitOperand/Fit.metal':'d06c4a2f49121c10d65495c6fd4d332d81a641303ee78a3e5dfe10f17b122cdf',
    'ProjectFitOperand/Probe.swift.in':'5a5cbcd1207440b22420242ce1d8cb3163a2b6eb01efd434a1353864a3817ad6',
    'ProjectActiveKV/ActiveKV.swift':'bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6',
    'ProjectActiveKV/logical.py':'107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634',
    'ProjectRecoveryCriteria/criteria.py':'7f5e1d91ad7b8574299cc9b2acb6bb656de074966e980620f95d8ef260518e54',
    'ProjectRecoveryCriteria/fit.py':'86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa',
    'ProjectPrecisionCrossover/review.py':'6c0a3a8743610dfb3e70313a81ee43f6340e69d11aebd92684bd683ab5fc8689',
    'ProjectWidthAdmission/check.py':'0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db',
}
NAMES=('sham','dictionary','original','exchange')
MODES=('off','shadow','fit')
PROMPTS=(
    '12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af',
    'e966a29d56aca4218969d73f18f3ec1a5ab9b9998355c6e97b47bea2a33d906c',
    '229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8',
    '72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1')
ORDER='prefill_one_round'
G=2044*8*4
GROUPS=32703*40*8*4
ROW=40*8*sum((64,8,8,64,4,4))
M=1<<20


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def signed(text):
    require(type(text) is str and re.fullmatch('[a-f0-9]{64}',text) and text!='0'*64,'identity')
    return text


def fields(obj,**expected):
    require(encode({k:obj[k] for k in expected})==encode(expected),'inconsistent fields')


def checked(f,h):
    require(f.resolve(strict=True)==f and f.is_file(),'aliased source')
    b=f.read_bytes()
    require(sha256(b).hexdigest()==signed(h),'pin mismatch: '+f.name)
    return b


def source():
    for f,h in PINS.items():
        checked(R/f,h)
    w=runpy.run_path(str(R/'ProjectWidthAdmission/check.py'))
    for f,h in w['PIN'].items():
        if f.parent.name in ('ProjectAdmissionMetrics','ProjectMemoryEnvelope'):
            checked(f,h)
    checked(ENGINE/'include/OscillaProjectBudget.h',w['API'])
    return w['budget'](checked(ENGINE/'ProjectBudget.cpp',w['STOCK']))


def ledger():
    cap,base,full,reserve=2560*M,32768*ROW,33792*ROW,2560*ROW
    active=32767*ROW
    # Under the registered 16 KiB page size each individual K/V plane
    # has an exact multiple of page bytes for every quoted *capacity*.
    widths=(64,8,8,64,4,4)
    for n in (2048,2560,30720,32768,33792):
        require(all(n*8*w%16384==0 for w in widths),'padding')
    copies=(84+92)*G
    fixed=32768+40*128*12
    fit=fixed+copies+8*M+4*GROUPS
    return dict(row=ROW,prefill=32704*ROW,final=active,unused_held=full-active,
                logical_project=base,actual=full,delta=full-base,reserve=reserve,
                cap=cap,project_required=base+reserve,required=full+reserve,
                headroom=cap-full-reserve,overlap=2*full+reserve,
                overlap_short=2*full+reserve-cap,serial_max=full+reserve,
                serial_allocations=2*full,shared_only_with_turnover=(30720+max(2048,2560)+2560)*ROW,
                shared_if_simultaneous=(30720+2048+2560+2560)*ROW,
                metal_payload_and_guards=92*G+7*512,allowed_metal=8*M,
                swift_copy_payload=copies,witness_and_taps=fixed,
                all_coefficients=4*GROUPS,logical_fit_traffic=88*GROUPS,
                scratch_components=dict(off=fixed+20*G,shadow=fixed+copies+8*M,fit=fit),
                denied_if_unknown=True,dispatch=False)


def package(triple,kind,with_plan=False):
    name,pin,evidence,index=triple
    path=E/name
    idx=json.loads(checked(path/'index.json',index))
    fields(idx['study'],kind=kind,pin=pin,evidence=evidence,stopped=False)
    require(idx['files']['plan.json']==pin,'plan link')
    report=json.loads(checked(path/'verified.json',idx['report_sha256']))
    if with_plan:
        # Public registration metadata only. No attempt, result, or prompt file.
        return report,json.loads(checked(path/'data/plan.json',pin))
    return report


def prerequisite():
    op=package(OPERAND,'fit-operand')
    fields(op,pin=OPERAND[1],evidence=OPERAND[2],stage=OP_STAGE,prefill_order=ORDER,
           accepted_groups=31,groups_per_mode=64,verified_synthetic_operands=True,
           model_executed=False,changed_nibbles=0,changed_shadow_coefficients=0,
           compared_native_key_words=12288,compared_mlx_key_words=6144,
           modes=list(MODES),timing_eligible=False,release_qualified=False)
    return op


def grade(row,job):
    # Same deterministic public station ordering, reconstructed without
    # prompt text, a tokenizer, model inputs or the original capture.
    path='ProjectPrecisionCrossover/review.py'
    checked(R/path,PINS[path])
    c=runpy.run_path(str(R/path))
    dictionary=job['name']=='dictionary'
    labels=c['STATIONS']
    seq=job['order']
    require(len(seq)==8 and sorted(seq)==list(range(8)) and
            all(type(x) is int for x in seq),'field order')
    values=c['target']('held_out_dictionary' if dictionary else 'archive_logbook',{})
    gold={labels[j]:values[labels[j]] for j in seq}
    if dictionary:
        require(list(values)==list(gold),'dictionary order')
    ids=row['token_ids']
    g=c['grade'](ids,gold)
    fields(row,exact=g['exact'],visible_ids=g['visible_ids'],stop=g['stop_id'],
           correct_positions=g['correct_positions'],predictions_sha256=digest(ids))
    text=''.join(str(x-15) if 15<=x<=24 else ' ' if x==220 else '#' for x in ids[:g['visible_ids']])
    runs=re.findall('[0-9]+',text)
    require('#' not in text and g['stop_id']==151645,'numeric visible grammar')
    require(set(row['slots'])==set(gold),'field coverage')
    for j,(label,code) in enumerate(gold.items()):
        fields(row['slots'][label],official=g['fields'][label],raw_slot=runs[j:j+1]==[code],
               anywhere=code in runs)
    return g


def summary(doc,plan,op):
    """Validate only the externally pinned *published* report, never raw captures."""
    fields(plan,study='fit-trial',runner=PINS['ProjectFitTrial/study.py'],
           review=PINS['ProjectFitTrial/review.py'],stager=PINS['ProjectFitRead/stage.py'],
           swift=PINS['ProjectFitRead/Fit.swift.in'],stage=STAGE,k32_stage=BASE,
           checkpoint=CHECKPOINT,operand=op,assisted=False,supplied_history=False,
           timing_eligible=False,release_qualified=False,eligible_for_unseen=False,
           halt_on_first_failure=True,control_64_ids_and_all_planes=True)
    fields(plan['budget'],multirow_groups=GROUPS,extra_dispatches_separate=640,
           extra_logical_transfer_bytes=88*GROUPS,one_chunk_coefficient_bytes=G*4,
           all_coefficient_bytes=4*GROUPS,all_source_bytes=64*GROUPS,
           cache_bytes=33792*ROW,with_chat_reserve=(33792+2560)*ROW,
           sampled_ceiling_exclusive=12<<30,actual_peak=None,extra_persistent_bytes=0)
    fields(doc,plan_sha256=TRIAL[1],evidence_sha256=TRIAL[2],stage=STAGE,operand=op,
           complete=True,verdict='complete',first_failure=None,pending=[],failures=[],
           original_gate_unchanged=True,timing_eligible=False,eligible_for_unseen=False,release_qualified=False,
           questions_planned=4,documents_planned=2,assisted=False,supplied_history=False)
    fields(doc['strict_gate'],status='complete',first_failure=None,pending=[])
    require(len(doc['cases'])==len(plan['jobs'])==len(doc['strict_gate']['verified'])==12 and
            len(doc['triplets'])==4 and set(plan['registered_cli'])=={'k32'},'scope')
    binary=signed(plan['registered_cli']['k32'])
    require(binary!=op['binary'],'wrong executable')
    roots=[]
    for i,(r,j) in enumerate(zip(doc['cases'],plan['jobs'])):
        a,b=divmod(i,3)
        name,mode=NAMES[a],MODES[b]
        active,fit=b>0,b==2
        fields(j,index=i,name=name,mode=mode,n=32704,group='k32',allocated=33792*ROW,
               prompt_file_sha256=PROMPTS[a],command=['probe',name+'.ids.json','--kv-bits','4','--max-tokens','64'])
        fields(j,order=plan['jobs'][i-b]['order'])
        fields(r,index=i,name=name,mode=mode,failures=[],power='AC Power',swapouts=0)
        g=grade(r,j)
        score=8 if fit else (6,8,7,8)[a]
        stop=55 if score==8 else 48
        require(g['correct_positions']==score and g['visible_ids']==stop and g['exact']==(score==8),
                'score or stop')
        fields(doc['strict_gate']['verified'][i],index=i,name=name,mode=mode,fields=score,
               exact_stop=(score==8),stop_index=stop)
        s=r['state']
        fields(s,prompt_rows=32704,final_rows=32767,active_bytes=32767*ROW,order=ORDER,
               guards=4480 if active else 0,checked_prefill=5120,checked_decode=5120,
               witness_bytes=32768,stop_id=151645,stop_index=stop,predictions_sha256=digest(r['token_ids']))
        for x in ('peak_bytes','resident_bytes','phys_footprint_peak_bytes'):
            require(type(r[x]) is int and 0<r[x]<12<<30,'external high water')
        require(0<s['mlx_peak_bytes']<12<<30 and
                (92*G+3584<=s['metal_high']<=8*M if active else s['metal_high']==0),'internal high water')
        require(len(s['outcomes'])==6 and s['outcomes'][0]==0 and
                all(type(x) is int and x>=0 for x in s['outcomes']) and
                sum(s['outcomes'])==(GROUPS if active else 0) and s['proposals']==s['outcomes'][1]
                and bool(s['proposals'])==active and s['selected']==(s['proposals'] if fit else 0),'fit counts')
        for key in ('changed_history','changed_decode'):
            require(type(s[key]) is int and 0<=s[key]<=min(5120,s['selected']*32) and
                    bool(s[key])==fit,'reader witness')
        ids=r['token_ids']
        off=doc['cases'][i-b]
        pre,final=(signed(s[key]) for key in ('prefill_sha256','final_sha256'))
        require(pre!=final and digest(off['token_ids'])==j['anchor_sha256'],'control anchor')
        first=next((k for k,(x,y) in enumerate(zip(off['token_ids'],ids)) if x!=y),None)
        target=(42,None,48,60)[a] if fit else None
        differences=[k for k in range(64) if ids[k]!=off['token_ids'][k]]
        fields(s,first_difference=first,differences_vs_anchor=differences,
               prior_ids_sha256=digest(off['token_ids']))
        fields(r,first_difference_through_stop=first if first is not None and
               first<=min(off['visible_ids'],stop) else None)
        require(first==target,'changed full feedback sequence')
        if b:
            comp=r['comparison']
            fields(comp,state_holds=[],same_64_ids=(target is None))
            for k,h in (('prefill',pre),('final',final)):
                require((h!=off['state'][k+'_sha256'])==fit and
                        (0<comp[k]['different_planes']<=240 if fit else comp[k]['different_planes']==0),
                        'state comparison')
        if fit:
            fields(doc['triplets'][a],name=name,indices=[i-2,i-1,i],controls_match=True,accepted=True)
            require(r['format_ok'] is True and not any(v['lost'] for v in r['quality']['changes'].values()),
                    'lost earlier field')
        roots.append((pre,final,digest(ids),s['proposals'],s['changed_history'],s['changed_decode']))
    return dict(binary=binary,roots=roots,correct=[2,2,4],fields=[29,29,32],
                first_difference=[42,None,48,60],different_both=4)


def profile(binary,mode,op,synthetic):
    require(mode in MODES and op['prefill_order']==ORDER,'unsupported profile')
    return digest(dict(schema='fit-custody-v1',fixture=synthetic,mode=mode,program=signed(binary),
        source=STAGE,engine='oscilla-cpp-metal',prefill='mlx',checkpoint=CHECKPOINT,
        order=ORDER,width=2044,chunk_rows=[2044]*15+[2043,1],key=32,value=64,bits=4,
        prompt_writes=680,multirow=640,fixed_predictions=64,pitch=33792,trial=TRIAL,
        witness=OPERAND,operand=signed(digest(op)),sources=PINS))


def fixture():
    rows=[]
    for i in range(4):
        for j in range(3):
            sig=[digest([i,k,j==2]) for k in ('pre','final','ids')]
            if i==1:
                sig[2]=digest([i,'ids',False])
            rows.append((*sig,17 if j else 0,3 if j==2 else 0,2 if j==2 else 0))
    return dict(binary=digest('synthetic only'),roots=rows)


def header(data,op,synthetic):
    def h(d):
        return 'Hash{'+','.join('0x'+signed(d)[j:j+16]+'ULL' for j in range(0,64,16))+'}'
    def block(i):
        x=data['roots'][i]
        require(len(x)==6 and all(type(v) is int and 0<=v<=GROUPS for v in x[3:]),'native root')
        return 'Roots{'+','.join([h(v) for v in x[:3]]+list(map(str,x[3:])))+'}'
    profiles=[profile(data['binary'],m,op,synthetic) for m in MODES]
    roots=',\n'.join('  {'+', '.join(block(3*i+j) for j in range(3))+'}' for i in range(4))
    return ('// CPU inputs only. No dispatch or cache credentials.\n'
            +'inline constexpr bool synthetic = '+str(synthetic).lower()+';\n'
            +'inline constexpr Hash checkpoint = '+h(CHECKPOINT)+';\n'
            +'inline constexpr Hash probe = '+h(data['binary'])+';\n'
            +'inline constexpr Hash profiles[] = {'+', '.join(map(h,profiles))+'};\n'
            +'inline constexpr Hash prompts[] = {'+', '.join(map(h,PROMPTS))+'};\n'
            +'inline constexpr Roots answers[4][3] = {\n'+roots+'\n};\n').encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--synthetic',action='store_true')
    choice.add_argument('--published',action='store_true')
    p.add_argument('--emit',type=Path,help='New private child directory for portable unit inputs only')
    args=p.parse_args()
    kernel=source()
    op=prerequisite()
    if args.published:
        result=summary(*package(TRIAL,'fit-trial',True),op)
    else:
        result=fixture()
    pins=header(result,op,args.synthetic)
    if args.emit:
        out=args.emit.absolute()
        require(out.parent==HERE and out.name not in ('.','..') and not out.is_symlink(),'new local folder only')
        out.mkdir(mode=0o700)
        for name,raw in [('FitPins.inc',pins),('K32.cpp',kernel)]:
            with (out/name).open('xb') as f:
                f.write(raw)
    print(encode(dict(synthetic=args.synthetic,summary={k:v for k,v in result.items() if k!='roots'},
                     native_inputs=sha256(pins).hexdigest(),profile_stage=STAGE,
                     budget=ledger(),eligible=False)).decode())


if __name__=='__main__':
    main()
