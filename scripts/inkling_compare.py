"""Compare the same standalone text checkpoint in alternating fresh processes."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess as sp
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkling_profiles import environment, variant

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT/'.build-inkling/runtime/InklingBench'
LOCK = '/private/tmp/oscilla-heavy-inference.lock'

def check(ok, why):
    if not ok:
        raise ValueError(why)

def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def model_info(model):
    cfg=json.loads((model/'config.json').read_text())
    c=cfg['text_config']
    check(cfg['model_type']=='inkling2_loop' and not (model/'mtp.safetensors').exists()
          and not cfg.get('mtp_config') and not c.get('mtp_config'), 'expected standalone Inkling')
    for key,val in dict(hidden_size=2304,num_hidden_layers=24,n_routed_experts=128,
                        num_experts_per_tok=8,intermediate_size=1152).items():
        check(c[key]==val,'unexpected '+key)
    loop=c['loop_config']
    check((loop['core_start'],loop['core_end'],loop['num_passes'])==(6,18,3),'loop')
    count=collections.Counter()
    for layer in range(24):
        for suffix in ['gate_up_proj','down_proj']:
            q=cfg['quantization'][f'model.language_model.layers.{layer}.mlp.experts.{suffix}']
            check(q['bits'] in (2,3) and q['group_size']==128 and q['mode']=='affine','format')
            count[f"{suffix}.{q['bits']}"]+=3 if 6<=layer<18 else 1
    shards=sorted(model.glob('*.safetensors'))
    size=sum(f.stat().st_size for f in shards)
    check(len(shards)==2 and size==8900222485,'expected original 8.90 GB model')
    return dict(bytes=size,config=fingerprint(model/'config.json'),visits=dict(count))

def sample():
    vm=sp.check_output(['/usr/bin/vm_stat'],text=True)
    gpu=sp.check_output(['/usr/sbin/ioreg','-r','-c','AGXAccelerator','-d','1'],text=True,errors='replace')
    return dict(unix=time.time(),swapout_pages=int(re.search(r'^Swapouts:\s+(\d+)',vm,re.M)[1]),
                gpu_pct=max(map(int,re.findall(r'"Device Utilization %"=(\d+)',gpu)),default=None))

def score(rows):
    n=sum(len(r['tokens']) for r in rows)
    elapsed=sum(r['seconds'] for r in rows)
    decode=elapsed-sum(r['first'] for r in rows)
    visible=[r['visible'] for r in rows if 'visible' in r]
    return dict(tasks=len(rows),tokens=n,seconds=elapsed,decode_tps=(n-len(rows))/decode,
                median_first_s=statistics.median(r['first'] for r in rows),
                median_visible_s=statistics.median(visible) if visible else None,
                median_end_s=statistics.median(r['seconds'] for r in rows),
                peak_mlx_bytes=max(r['peak'] for r in rows),
                native_blocks=sum(r['nativeBlocks'] for r in rows))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--pairs',type=int,default=1)
    p.add_argument('--native-first',action='store_true')
    p.add_argument('--reference',type=Path)
    args=p.parse_args()
    check(1<=args.pairs<=10,'pair count')
    model=Path(os.environ['OSCILLA_MODEL_DIR'])
    tasks=json.loads(args.suite.read_text())
    names=[t['name'] for t in tasks]
    check(names[0]=='warm' and len(set(names))==len(names)>1,'need warm and unique cases')
    meta=dict(model=model_info(model),binary=fingerprint(BINARY),suite=fingerprint(args.suite),
              pairs=args.pairs,results=[],mismatches=[])
    if os.environ.get('OSCILLA_SUITE_LOCK')!=LOCK:
        os.execv('/usr/bin/lockf',['lockf','-k',LOCK,'/usr/bin/env','OSCILLA_SUITE_LOCK='+LOCK,
                                  sys.executable,'-I',*sys.argv])
    args.output.mkdir(parents=True)
    expected={}
    if args.reference:
        expected={r['name']:r['tokens'] for r in map(json.loads,args.reference.read_text().splitlines())}
        check(set(names)<=expected.keys(),'missing archived case')
    for i in range(args.pairs):
        for mode in (['mlx','oscilla-hybrid'] if i%2==int(args.native_first) else ['oscilla-hybrid','mlx']):
            stem=args.output/f'{i}-{mode}'
            env=environment(variant('mlx' if mode=='mlx' else 'control'))
            before=sample()
            with open(stem.with_suffix('.jsonl'),'x') as out,open(stem.with_suffix('.err'),'x') as err:
                sp.run([BINARY,model,args.suite],stdout=out,stderr=err,check=True,env=env)
            after=sample()
            rows=[json.loads(s) for s in stem.with_suffix('.jsonl').read_text().splitlines() if s.startswith('{')]
            check([r['name'] for r in rows]==names,'missing output')
            for t,r in zip(tasks,rows):
                tokens=r['tokens']
                steps=min(t['limit']-1,len(tokens))
                check(r['mode']==mode and r['nativeBlocks']==(48*steps if mode!='mlx' else 0),'wrong execution path')
                check(tokens and (tokens[-1]==200006 or len(tokens)==t['limit']),'short decode')
                ref=expected.setdefault(t['name'],tokens)
                if ref!=tokens:
                    first=next((j for j,(a,b) in enumerate(zip(ref,tokens)) if a!=b),min(len(ref),len(tokens)))
                    meta['mismatches'].append([i,mode,t['name'],first+1])
            run=dict(pair=i,mode=mode,before=before,after=after,
                     swapout_bytes=(after['swapout_pages']-before['swapout_pages'])*os.sysconf('SC_PAGE_SIZE'),
                     **score(rows[1:]))
            meta['results'].append(run)
            print(i,mode,run['tokens'],round(run['decode_tps'],2),run['native_blocks'],len(meta['mismatches']),flush=True)
            (args.output/'report.json').write_text(json.dumps(meta,indent=2)+'\n')
    check(not meta['mismatches'],'token mismatch, see report.json')

if __name__=='__main__':
    main()
