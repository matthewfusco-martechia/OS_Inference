"""Offline checks for the synthetic row-major reference. No launcher or model support."""
from collections import Counter
from pathlib import Path
import json, hashlib, runpy, re

HERE = Path(__file__).resolve().parent
PRE = HERE.parent/'ReferenceControl'/'reference.py'
LIB0 = 'd64f1aabfad7520525dfdb8ebb91c1d96301095dac50f07d6990dcef343aa208'
LIB2 = 'e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
AIR0 = '10526fdbb870c83a2074de39caa91d1259e4fd79cf2cf963ab10ef786e6dcb50'
AIR2 = '1ceec0258730b28cb248771fbe8742c6ece6001d22f2778f227214ffa9a667a0'
HOST = '81fb4b940098f026c0a7b159ac25777cff42199510ed07844656a0a5709a6fbc'
ACCESS = b'__tensorops_impl_matmul2d_op_cooperative_'
PRIMITIVE = b'__tensorops_impl_matmul2d_op_run_cooperative_b16_b16_f32'
EXPLICIT = '-mmacosx-version-min=26.2'
OLD = '2a033a822c2fe00118ffae66de99baea0062ae11772c12dd0298829442aeba6b'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def equal(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def ref():
    require(PRE.resolve()==PRE and sha(PRE.read_bytes())==
            '225956bea24c0544ff32e178238b2b3b837027f05f0bb1602c4ce693c6839d01','source drift')
    return runpy.run_path(str(PRE))


def verify_binary(raw, target, kind):
    """Optional private artifact check. Expects the exact enrolled bytes."""
    require(target in ('26.0','26.2') and kind in ('air','metallib'), 'unregistered')
    pins = {'26.0':{'air':AIR0,'metallib':LIB0},'26.2':{'air':AIR2,'metallib':LIB2}}
    require(type(raw) is bytes and sha(raw)==pins[target][kind],'artifact drift')
    triple = ('air64_v28-apple-macosx'+target+'.0').encode()
    require(set(re.findall(rb'air64[_v0-9]*-apple-macosx[.0-9]+',raw))=={triple},'triple')
    require(b'fast_math_disable' in raw and PRIMITIVE in raw, 'math')
    require(((ACCESS+b'destination_tensor_get_element_pointer') in raw)==(target=='26.0')
            and ((ACCESS+b'tensor_get_element_pointer') in raw)==(target=='26.2'), 'accessor')
    return True


def sites(text, target):
    """Count static calls in the textual AIR disassembly of the reviewed function."""
    require(type(text) is bytes and target in ('26.0','26.2'),'inputs')
    triple=('air64_v28-apple-macosx'+target+'.0').encode()
    require(re.findall(rb'target triple = "([^"]+)"',text)==[triple] and
            b'fast_math_disable' in text and PRIMITIVE in text,'target or math')
    hits=Counter()
    for line in text.splitlines():
        if b'call i8* @'+ACCESS not in line or b'get_element_pointer(' not in line:
            continue
        index=re.search(ACCESS+rb'tensor_get_element_pointer\(i32 noundef ([012]),',line)
        if index:
            hits[('left','right','destination')[int(index[1])]]+=1
        else:
            require(ACCESS+b'destination_tensor_get_element_pointer(' in line,'unknown accessor')
            hits['destination_only']+=1
    expected=({'destination_only':10} if target=='26.0' else {'left':2,'right':3,'destination':5})
    require(dict(hits)==expected,'unexpected sites')
    return expected


def observed(k, blob, library, host):
    """Compare retained bytes at the exact pinned shape and binary identities."""
    a=ref()
    require(library==LIB2 and host==HOST,'binary mismatch')
    inp,ideal=a['fixture'](k)
    require(sha(inp)==a['INPUT'],'input')
    return a['arithmetic'](k,blob,ideal)


EXPECTED_WIDTHS = [16,5120]
RECORD = '8e77eedf34537ead02417e5243a0b92ee9f0f73b975575ccd1a9be5747e6d4c3'

def audit(doc):
    a=ref()
    src,shader=a['sources']()
    require(set(doc)=={'device','baseline','build','holds','transport','measurements','scope'},'fields')
    require(equal(doc['device'],dict(chip='Apple M5 Pro',memory_gib=48,power='AC',m=16,n=32,threads=32)),'device')
    require(equal(doc['scope'],dict(role_qualified=False,timing=False,model=False,service=False)),'scope')
    require(equal(doc['baseline'],dict(deployment='26.0',explicit=False,air=AIR0,library=LIB0,
        sites={'destination_only':10},k=16,different_words=512,observed=OLD)),'old control')
    b=doc['build']
    require(b['shader']==sha(shader)==a['CONTROL'] and b['host_source']==sha(src)==a['HOST']
            and b['host']==HOST and b['deployment']=='26.2' and b['air']==AIR2 and b['library']==LIB2
            and b['flags']==['-std=metal4.0','-fno-fast-math',EXPLICIT]
            and equal(b['sites'],dict(left=2,right=3,destination=5))
            and equal([b[k] for k in ('commands','guards','supervisor','wrapper','verifier','swap_delta')],
                      [2,13,0,0,0,[0,0]]),'build')
    probe=doc['transport']
    require(probe['bytes']==655360 and probe['sha256']==sha(b'TRANSPORT-OK....'*40960)
            and equal([probe[k] for k in ('child','reap','supervisor','wrapper','verifier','swap_delta')],
                      [0,0,0,0,0,[0,0]]),'byte transport')
    require(equal(doc['holds'],[
        dict(stage='compiler admission',swap_delta=[98,0],commands=0,supervisor=1,wrapper=1,arithmetic=None),
        dict(stage='wide check before exclusive admission',later_swap_delta=[4,0],
             reconciliation='d714535a1659135d0fe7bdbe93774cf282ec69887aaac8c1e503b7d315afae88',supervisor=None,wrapper=1,arithmetic=None)]),'admission refusal')
    require([b['journal'],b['supervisor_record'],b['toolchain'],probe['journal']]==[
        '7d4149109c485f3860471603040041c901b5a9f463aaabc3a872b1c0f08636be',
        '2043d06404826dcdb7e1f980a8dc725142ea9a40ee1acdd1d2e6c2180d3b8630',
        'f9b7f1c06f3b440b777efaa160b15bb7b3cf01091eacb93e37551cecc2112dc7',
        '0e21e29b3d93fc3187e3e6d521313fa0f7f0c93fa91c38c7eef072e18a4aff5d'],'build and transport pins')
    prior=HERE.parent/'ReferenceSplit/diagnose.py'
    require(prior.resolve()==prior and sha(prior.read_bytes())==
            '3d49f70e7c44d78764752752e1cb72804cb8b6fe03889c974e1bc081e41165b9','historical source')
    before=runpy.run_path(str(prior))['replay']()
    require(before['output_sha256']==OLD and before['incorrect']==512,'historical split')
    items=doc['measurements']
    require([r['k'] for r in items]==EXPECTED_WIDTHS,'shape order')
    witnesses=set()
    for row in items:
        k=row['k']
        inp,ideal=a['fixture'](k)
        require(sha(inp)==a['INPUT'] and row['words']==len(ideal)//4,'operand')
        require(row['host']==HOST and row['library']==LIB2,'control identity')
        identities=[row['supervisor_record'],row['journal']]
        require(all(re.fullmatch('[0-9a-f]{64}',i) and i not in witnesses for i in identities)
                and len(set(identities))==2,'receipt')
        required={
            16:('3f8268940b538fae9cb60e376072a2317a5b8fa4679cf13bcca89e356bdf6520',
                '3ce380730d0f00999cb1fb7aae39ab99d60cd56c3d1bf2740663e7b579bc98ac'),
            5120:('5c0d337aa3b529847f888d21b36630537b289ab058af2bd657ab4b2f7e6cb02c',
                  '73b8ccd183995924306b7a52c8ce3a65b7b66161b2dc52b1a6b6966be736eb34')}
        require(tuple(identities)==required[k],'crossed attempts')
        witnesses.update(identities)
        require(equal([row[key] for key in ('child','reap','supervisor','wrapper','verifier','swap_delta')],
                      [0,0,0,0,0,[0,0]]),'custody')
        cpu,gpu,mem=row['locked_cpu_idle'],row['locked_gpu'],row['samples']
        require(len(cpu)==len(gpu)==4 and all(len(pair)==2 and all(type(x) is int and 65<=x<=100 for x in pair) for pair in cpu)
                and all(type(x) is int and 0<=x<=15 for x in gpu) and len(mem)>=2
                and all(type(x) is int and 0<x<12<<30 for x in mem),'guard')
        require(row['observed']==sha(ideal) and equal([row['different_words'],row['nonfinite_words']],[0,0]),'word evidence')
    return dict(old_mismatches=512,k16_mismatches=0,checked_shapes=EXPECTED_WIDTHS,
                sampled_max_bytes=[max(r['samples']) for r in items],eligible_for_timing=False)


def study():
    path=HERE/'observed.json'
    payload=path.read_bytes()
    require(path.resolve()==path and sha(payload)==RECORD,'record drift')
    return audit(json.loads(payload))


if __name__=='__main__':
    print(json.dumps(study(),sort_keys=True))
