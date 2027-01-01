"""Verify aggregate, dependencies and optional raw streams without executing the host."""
import json
import runpy
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
PIN='40cafe3892e67eda3837244454494bdb84caade9a0f1a293017c185d3e16b408'
PINS=[
    "1789a956bc133e28b083f276e0502850c4b2e664c68d4540a43d3226fb9ee793",
    "a10a65837d597eba6c7f46b2d20574339645e653565c8c7ee054d28416ccb6d8",
    "e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4",
    "179ff6884d0a38614b8fed26d2f2a28c3143533824deb17667a00dd95aac63fe",
    "865964e2f087864650da7836c0db3012b79a9358b168ea7c86b4d8ad1d64ec08"
]

def need(ok,why):
    if not ok: raise ValueError(why)

def checked(path,pin):
    need(path.is_file() and path.resolve()==path,'path')
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==pin,path.name)
    return raw

def module(p,pin):
    checked(p,pin)
    return runpy.run_path(str(p))

def dependencies():
    s=module(HERE/'check.py','d1d81c074694dc60af95384c6d1d214d6d2ca60a79c06fc6b5439b7955ed1813')
    m=module(HERE/'render.py','7f08ed672d9deb75d57c422dda2e57900256ef6f28b1368ed21d25c1771f85b4')
    old=module(HERE.parent/'ProjectionControl/score.py','c09c2c985654beb27b7d00320a84256093b2acfd40c742d3e97aea3c5812397b')
    a=module(HERE.parent/'ActivationCast/compare.py','aa3d25780bb7ce2ac50e90f78f40440dcade13e22f8794c0f367e1ebd23d5591')
    proj=old['recorded']()
    cast=a['recorded']()
    p=cast['result']
    b=cast['build']
    need(old['previous_failure']()['completed_roles']==0 and proj['dispatches']==65
         and proj['decision']=='bounded_host_match' and cast['decision']=='pass_bounded','sequence')
    need(PINS[0]!=proj['files']['host_sha256'] and PINS[1]==proj['files']['candidate_sha256'] and
         PINS[2]==proj['files']['control_sha256']==b['original_control_sha256'] and
         PINS[3]==b['frozen_library_sha256'] and PINS[4]==b['cast_library_sha256'],'binary reuse')
    a['source']()
    ids=a['planes'](p['plane_sha256'],a['CURRENT'])
    need(s['verify_plane_ids'](''.join(ids),a['CURRENT'])==ids,'activation')
    return m,s,proj,a['CURRENT']

def validate(r):
    m,s,base,pin=dependencies()
    need(r['study']=='corrected-down-v1' and r['decision']=='pass_bounded' and
         r['device']=='Apple M5 Pro' and r['memory_gib']==48 and
         all(r[k] is False for k in ('attention','service','timing','model','full_mlx')),'scope')
    need(set(r['exits'])=={'wrapper','child','supervisor','reap','build_supervisor','build_wrapper','review','independent'}
         and all(type(x) is int and x==0 for x in r['exits'].values()),'exits')
    b=r['build']
    need([b[k+'_sha256'] for k in ('host','projection','reference','frozen','cast')]==PINS
         and sha256(m['source']()).hexdigest()==b['host_source_sha256']==m['HOST']
         and b['compiler']=='Xcode 27.2' and b['commands']==1 and b['guards']==9
         and type(b['shader_rebuilds']) is int and b['shader_rebuilds']==0,'host build')
    counts,markers,_,_=s['derive'](pin)
    audit=s['score_record'](r['summary'],markers,pin,PINS)
    wire=b'R'+json.dumps(counts,separators=(',',':')).encode()+b'\n'
    need(all(counts[k]==v for k,v in base['counts'].items()) and r['markers']==len(markers.splitlines())==35
         and r['markers_sha256']==base['files']['stderr_sha256']==audit['markers_sha256']
         and r['stdout_sha256']==sha256(wire).hexdigest() and r['schedule_sha256']==audit['schedule_sha256'],'coverage')
    g=r['guards']
    for label in ('','build_'):
        cpu,gpu=g[label+'idle_pct'],g[label+'gpu_pct']
        need(len(cpu)==len(gpu)==4 and all(len(z)==2 and all(type(i) is int and 65<=i<=100 for i in z) for z in cpu)
             and all(type(i) is int and 0<=i<=15 for i in gpu),'admission')
    stamps=g['sample_offset_s']
    size=g['process_bytes']
    need(len(stamps)==len(size)==8 and all(type(n) is int and 0<n<12<<30 for n in size)
         and max(size)==g['peak_sampled_bytes'] and all(type(n) is float and 0<n<60 for n in stamps)
         and all(0<b-a<=1.5 for a,b in zip([0]+stamps,stamps))
         and all(type(g[k]) is int and g[k]==0 for k in ('swapins_delta','swapouts_delta')),'coverage')
    return r

def recorded():
    return validate(json.loads(checked(HERE/'observed.json',PIN)))

def replay(out,err,*,observed_pins):
    r=recorded()
    _,s,_,pin=dependencies()
    need(type(observed_pins) in (list,tuple) and list(observed_pins)==PINS,'observed artifacts')
    result=s['score'](out,err,pin,PINS,observed_pins=observed_pins)
    need(result['summary']==r['summary'] and result['stdout_sha256']==r['stdout_sha256'] and
         result['markers_sha256']==r['markers_sha256'],'wire')
    return result
