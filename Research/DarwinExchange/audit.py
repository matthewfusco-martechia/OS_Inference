"""Strict synthetic transcript consistency check. No authority or system interfaces."""
import json,re
from hashlib import sha256
SWIFT='76279f5642d0dfbf2167b229c96610a38c9c6f04cc6e04362a03773af11c65ae'
EVENTS='0a9ffbc94e2a0bd7104b83b58da9a5c9a306242c60a28931d736afbbf30bfe0f'
RX='fded694a0294804d58df1ff5e124d5421b52119c5c7944d42ca5ee1bfa9135a9'
OUT=b'{}\n'
FRAME=b'FITEND01'+bytes([90])*32+sha256(OUT).digest()+bytes(1304)
ACK=b'FITACK01'+sha256(FRAME).digest()
ORDER='handoff registered frame_eof readback armed before_ack_close vnode stdout exit_note direct_exit reap clear closed'.split()
NS=10**9

def need(ok,reason):
    if not ok:raise ValueError(reason)

def sha(raw):return sha256(raw).hexdigest()

def enc(obj):return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()

def check(*,ticket,trial,swiftc,sdk,commands,binary,begin,rows,log,transcript,retained,stdout,stderr,
          adoption,adoption_sha256):
    need(type(adoption) is bytes and 0<len(adoption)<=2048 and sha(adoption)==adoption_sha256,'adoption')
    side=json.loads(adoption)
    observed_pid,observed_generation=side['pid'],side['generation']
    need(type(begin) is int and begin>0 and type(observed_pid) is int and observed_pid>1
         and len({ticket,binary,observed_generation})==3 and all(type(h) is str and
         re.fullmatch('[0-9a-f]{64}',h) and int(h,16) for h in (ticket,binary,observed_generation)),'identity')
    need(all(type(x) is str and x.startswith('/') and not x.endswith('/') and '\0' not in x and
             all(part not in ('','.','..') for part in x[1:].split('/')) for x in (trial,swiftc,sdk)),'path')
    exe=trial+'/out/exchange'
    expected=[dict(argv=[swiftc,'-parse-as-library','-Onone','-j1','-sdk',sdk,'-module-cache-path',
        trial+'/Modules',trial+'/src/Exchange.swift','-o',exe],cwd=trial,products=['out/exchange'],limit=45),
        dict(argv=[exe],cwd=trial,products=[],limit=5)]
    need(enc(commands)==enc(expected),'recipe')
    need(all(type(x) is bytes for x in (transcript,retained,stdout,stderr,log)) and
         0<len(transcript)<=4096 and log==b'' and retained==FRAME+ACK and stdout==OUT and stderr==b'','retention')
    run=sha(enc(commands[1]))
    facts=[dict(index=0,command=sha(enc(commands[0]))),dict(index=0,status=0,log=sha(log),
        products={'out/exchange':binary}),dict(index=1,command=run),dict(index=1,status=0,
        log=sha(transcript),products={})]
    need(len(rows)==4,'journal extent')
    for row,name,fact in zip(rows,['start','exit']*2,facts,strict=True):
        need(set(row)=={'ns','utc','kind','data'} and all(type(row[k]) is int and row[k]>0 for k in ('ns','utc'))
             and row['kind']==name and enc(row['data'])==enc(fact),'journal')
    for a,b in zip(rows,rows[1:]):
        need(a['ns']<=b['ns'] and a['utc']<=b['utc'] and
             abs((b['utc']-a['utc'])-(b['ns']-a['ns']))<NS,'clock')
    opening,built,start,end=(r['ns'] for r in rows)
    need(begin<=opening and built-opening<=45*NS and end<=min(begin+60*NS,start+5*NS),'limits')
    doc=json.loads(transcript)
    t,actions=doc['times'],doc['actions']
    need(set(t)==set(ORDER)|{'deadline'} and all(type(n) is int and n>0 for n in t.values()),'times')
    need(start<=t['handoff'] and all(t[x]<=t[y] for x,y in zip(ORDER,ORDER[1:]))
         and t['closed']<=end and t['closed']<t['deadline']==min(t['handoff']+2*NS,
         t['stdout']+250_000_000,begin+60*NS,start+5*NS),'deadline or order')
    need(type(actions) is list and len(actions)==5 and all(type(src) is int and src>=5 and
         type(dst) is int and dst==i for i,(src,dst) in enumerate(actions)) and
         len(set(a for a,b in actions))==5,'actions')
    need(observed_generation==sha(enc([ticket,binary,observed_pid,t['handoff']])),'generation')
    need(adoption==enc(dict(ticket=ticket,binary=binary,pid=observed_pid,group=observed_pid,
         session=observed_pid,generation=observed_generation,handoff=t['handoff'],
         registered=t['registered'],actions=actions)),'adoption binding')
    need(transcript==enc(dict(schema='darwin-smoke-279',ticket=ticket,command=run,source=SWIFT,
        receiver=RX,events=EVENTS,binary=binary,times=t,frame_ack=sha(retained),stdout=sha(stdout),
        stderr=sha(stderr),pid=observed_pid,generation=observed_generation,session=observed_pid,
        group=observed_pid,actions=actions,flags=0x4400,direct=0,reaped=0,group_live=False,
        cancelled=False,closed=True)),'report')
    return dict(consistent=True,launch_allowed=False,credit=False)
