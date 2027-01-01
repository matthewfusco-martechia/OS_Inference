"""Rebuild the isolated host source, audit the summary and optionally replay both packets."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import struct

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'ActivationControl'
NAMES=('gate','up','silu','product','frozen')
PIN='1c60ec33f4557bcca0e83c410adbc4646ba21e2076f4feee9ccf50f118ab064f'
BASE='2e36f9560e5c43d729493f6beedb4160edcfc154e1b11e600d78f33c526c0827'
CURRENT='7b5c2426fee8e5b72095426e17c1d6e96b3c18e31b7fb27dae247cf15487b7ca'
HOST='40a942049da2ef8f713b567bcde50f3508e1b308412c024418ac9660a7ea8f56'
METAL='aee6c3f04cc5d9d4df17ded605793c53ed4e3ea9c2144665be2aef0d2a814de9'
OLD=b'auto act=load(d,original,@"activate",128);'
NEW=b'auto candidate=library(@"cast37.metallib");\n    auto act=load(d,candidate,@"activate",128);'

def need(ok,why):
    if not ok:
        raise ValueError(why)

def digest(raw):
    return sha256(raw).hexdigest()

def checked(p,pin):
    need(p.resolve()==p and p.is_file(),'path')
    data=p.read_bytes()
    need(digest(data)==pin,p.name)
    return data

def module(name,pin):
    path=PREVIOUS/name
    checked(path,pin)
    return runpy.run_path(str(path))

def originals():
    checked(PREVIOUS/'scalar.py','44531abb954b469d0fa81328759b32d08ca68c3ce14b652cd9d8a9a4ff4fb2d3')
    return module('reader.py','b8f6d2a7f65d64dd62f3a73cb21ad6dbe7023589c238dd2b519c89e4f7d7b97c')

def source():
    host,body=module('render.py','2e5f73abdba4fda6a661f41c974b6c5ad672d1d01fccda471d66a001b38376fe')['probe']()
    need(digest(host)=='47285b49f172bf04aac17dd2cf666104e7b31ec97227643f23eb0ebee7695e81' and host.count(OLD)==1,'host')
    need(digest(body)=='9665f1ee9b992ce6c8a2a9d3e4d4a1cbd19e1ba18a132cd1d522bacc19920ea4','peer')
    updated=host.replace(OLD,NEW)
    need(digest(updated)==HOST and updated.replace(NEW,OLD)==host,'candidate binding')
    return updated,checked(HERE/'cast37.metal',METAL)

def planes(row,pin):
    need(set(row)==set(NAMES),'names')
    seq=[row[k] for k in NAMES]
    need(all(type(s) is str and len(s)==64 and s==s.lower() for s in seq)
         and digest(bytes.fromhex(''.join(seq)))==pin,'planes')
    return seq

def validate(report):
    old=originals()['recorded']()
    need(report['decision']=='pass_bounded' and old['decision']=='reject_timing' and
         all(report[k] is False for k in ('service','timing','model','full_mlx')),'scope')
    need(report['geometry']==old['geometry'] and report['device']==old['device']
         and report['memory_gib']==old['memory_gib'],'host')
    exits=report['exits']
    need(set(exits)=={'build_supervisor','build_wrapper','child','reap','supervisor','wrapper','review','independent'}
         and all(type(x) is int and x==0 for x in exits.values()),'exits')
    a=old['inputs']
    b=report['build']
    need(all(b[k]==a[k] for k in ('compiler','msl','deployment','fast_math'))
         and b['commands']==3 and b['guards']==17 and b['host_source_sha256']==HOST and
         b['cast_source_sha256']==METAL and a['host_sha256']!=b['host_sha256'] and
         a['packet_sha256']==b['input_sha256'] and a['peer_library_sha256']==b['frozen_library_sha256'] and
         a['control_library_sha256']==b['original_control_sha256'] and
         len({b['frozen_library_sha256'],b['original_control_sha256'],b['cast_library_sha256']})==3,'programs')
    before=old['comparison']
    actual=report['result']
    need(actual['prior_planes_sha256']==BASE and actual['planes_sha256']==CURRENT and
         before['sha256']==actual['prior_packet_sha256']!=actual['packet_sha256'],'packet')
    l=planes(before['plane_sha256'],BASE)
    r=planes(actual['plane_sha256'],CURRENT)
    need(l[:2]==r[:2] and l[2]!=r[2] and l[3]!=r[3]==l[4]==r[4],'controls')
    need(actual['positions']==before['positions']==35651584 and
         actual['distinct_gate_words']==before['distinct_gate_words']==4657 and
         actual['prior_products_different']==before['frozen_product_differences']==10868729 and
         actual['silu_keys_changed_from_scalar']==841 and actual['silu_positions_changed_from_scalar']==11739595,'counts')
    zeros=('products_different_from_frozen','bf16_intermediate_bad_positions','nonfinite_positions',
           'product_cast_errors','unstable_silu_positions')
    need(all(type(actual[k]) is int and actual[k]==0 for k in zeros),'arithmetic')
    g=report['guards']
    need(g['external_power'] is True and g['swapins_delta']==g['swapouts_delta']==0,'power or swap')
    for prefix in ('build_',''):
        idle=g[prefix+'idle_pct']
        gpu=g[prefix+'gpu_pct']
        need(len(idle)==len(gpu)==4 and all(len(row)==2 and all(65<=x<=100 for x in row) for row in idle)
             and all(0<=x<=15 for x in gpu),'load')
    times=g['sample_offset_s']
    values=g['process_bytes']
    need(len(values)==len(times)>=2 and min(values)>0 and
         all(0<y-x<=1.5 for x,y in zip([0]+times[:-1],times)) and
         max(values)==g['peak_sampled_bytes']<12<<30 and
         g['peak_buffer_bytes']==727519744 and g['final_buffer_bytes']==427822080,'footprint')
    return report

def recorded():
    return validate(json.loads(checked(HERE/'observed.json',PIN)))

def replay(before,now):
    """Verify the full retained pair. A packet alone cannot authenticate a physical run."""
    expected=recorded()['result']
    reader=originals()
    prior=reader['replay'](before)
    need(type(now) is bytes and digest(now)==expected['packet_sha256'],'retained candidate')
    current=reader['score'](now)
    need(planes(expected['plane_sha256'],CURRENT)==current['digests'] and
         prior['digests'][4]==current['digests'][3]==current['digests'][4],'product')
    need(not any(current[k] for k in ('host_nonfinite_rows','host_cast_differences','changed_rows',
         'frozen_product_differences','off_grid_gate_rows','off_grid_up_examples','off_grid_first_failure_up',
         'digest_hold')),'hold')
    # reader.score checks the original FP32 hypothesis. Keep that distance explicit.
    rounding=module('rounding.py','9656c53f103989de28c445afb286fa00807d8950df95483173e3b99a95ea0155')
    distinct=total=keys=positions=0
    def bins(block):
        return struct.iter_unpack('<IHH',memoryview(block)[288:])
    for gate,(left,right) in enumerate(zip(bins(before),bins(now),strict=True)):
        count,y,u=right
        need(count==left[0] and u==left[2],'same input examples')
        if count:
            distinct+=1
            total+=count
            need(y==rounding['stages'](gate,u,'BBB')[1],'SiLU')
            if left[1]!=y:
                keys+=1
                positions+=count
    need(distinct==expected['distinct_gate_words'] and total==expected['positions'] and
         keys==expected['silu_keys_changed_from_scalar']==current['representative_bad_keys'] and
         positions==expected['silu_positions_changed_from_scalar']==current['cpu_bad_rows'],'activation coverage')
    return expected
