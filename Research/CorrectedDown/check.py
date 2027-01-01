"""Pure arithmetic transcript checker. No files, executable code loading or device APIs."""
import hashlib, json, re

CANDIDATE='a10a65837d597eba6c7f46b2d20574339645e653565c8c7ee054d28416ccb6d8'
CONTROL='e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
# These identities must never stand in for the new host or compiled libraries.
WRONG={
    '04dc156488053a2371d65e4f1fa89aa9c545202cfb7b09bfa90a21f5030c118e',
    'd64f1aabfad7520525dfdb8ebb91c1d96301095dac50f07d6990dcef343aa208',
    'f3c4b56e4f0f0e105623aa681d4da6eb376da807e9144cdd315878b472aee950',
    'f3bdebd22288502b1eaf44c1e510b1bbe173646b9fd8d663967fd820bb5f603c',
    'aee6c3f04cc5d9d4df17ded605793c53ed4e3ea9c2144665be2aef0d2a814de9'}
JOBS=(('query',5120,5120),('key',1024,5120),('value',1024,5120),
      ('output',5120,5120),('gate',17408,5120),('up',17408,5120),('down',5120,17408))

def need(value,why):
    if not value: raise ValueError(why)

def sha(data): return hashlib.sha256(data).hexdigest()

def valid(s):
    return type(s) is str and re.fullmatch('[a-f0-9]{64}',s) and s!='0'*64

def identities(pins):
    need(type(pins) in (list,tuple) and len(pins)==5 and all(valid(k) for k in pins),'artifact pins')
    need(len(set(pins))==5 and not WRONG.intersection(pins) and
         tuple(pins[1:3])==(CANDIDATE,CONTROL),'wrong binding')
    return tuple(pins)

def verify_plane_ids(data,plane_sha):
    """Optional independent argv[5] check. No historical record lookup."""
    need(type(data) is str and re.fullmatch('[0-9a-f]{320}',data),'argument')
    ids=[data[j:j+64] for j in range(0,320,64)]
    need(all(valid(h) for h in ids) and len(set(ids[:4]))==4 and ids[3]==ids[4]
         and valid(plane_sha) and sha(bytes.fromhex(data))==plane_sha,'corrected planes')
    return ids

def derive(plane_sha):
    need(valid(plane_sha),'160-byte plane commitment')
    m=2048
    plane=m*17408
    common=[plane*2]*3
    def live(buffers): return sum(n+2*256 for n in buffers)
    phases=[]
    markers=[]
    rows=[]
    coeff=prefixes=full=peak=0
    for seed,(role,n,k) in enumerate(JOBS,1):
        nk=n*k
        size=m*n
        cols=[0,32*(1+37*seed%(n//32-2)),n-32]
        need(len(set(cols))==3 and all(0<=i<=n-32 and i%32==0 for i in cols),'coverage')
        base=common+[nk*2,nk//2,nk//32,nk//32]+[size*4,size*2]*2
        markers.append(f'role={role} control\n')
        phases.append((role,'reference',n))
        carries=weights=0
        for col in cols:
            markers.append(f'role={role} stripe={col}\n')
            phases.extend([(role,'reference stripe',col),(role,'candidate stripe',col)])
            carries+=m*32*(k//16)
            weights+=32*k
        tap=base+[4*m*32*(k//16)]*2+[2*k*32]+[4*m*32,2*m*32]*2
        role_peak=live(tap)
        markers.append(f'role={role} full\n')
        phases.extend([(role,'audit',n),(role,'compact',n)])
        if role=='up':
            phases.extend([(role,'corrected reference inputs',plane//128),
                           (role,'corrected compact inputs',plane//128),
                           (role,'frozen reference inputs',plane//1024)])
            # The third dispatch reuses the existing active output buffer.
            role_peak=max(role_peak,live(base+[plane*2]*3))
        rows.append(dict(role=role,n=n,k=k,columns=cols,coefficients=weights,
                         prefixes=carries,full_words=size,guarded_bytes=role_peak))
        coeff+=weights
        prefixes+=carries
        full+=size
        peak=max(peak,role_peak)
    need((len(markers),len(phases),peak)==(35,66,1140466688) and
         phases[-10][1]=='frozen reference inputs' and phases[-9][0]=='down','dispatch accounting')
    result=dict(ok=True,roles=len(rows),rows=m,columns_per_tap=96,prefixes=prefixes,
                coefficients=coeff,full_words=full,activation_words=2*plane,peak_buffer_bytes=peak,
                dispatches=len(phases),frozen_words=plane,activation_ids_sha256=plane_sha)
    return result,''.join(markers).encode('ascii'),rows,phases

def _check(stderr,plane_sha,pins,observed_pins):
    pins=identities(pins)
    need(plane_sha not in pins,'artifact commitment confusion')
    if observed_pins is not None:
        need(identities(observed_pins)==pins,'artifact drift')
    goal,markers,rows,phases=derive(plane_sha)
    need(type(stderr) is bytes and stderr==markers,'marker sequence')
    return dict(summary=goal,markers_sha256=sha(stderr),pins=list(pins),roles=rows,
                artifact_vectors_compared=observed_pins is not None,
                schedule_sha256=sha(json.dumps(phases,separators=(',',':')).encode()),
                raw_wire=False,custody_verified=False,raw_arrays_verified=False,timing_eligible=False)

def score(stdout,stderr,plane_sha,pins,*,observed_pins=None):
    out=_check(stderr,plane_sha,pins,observed_pins)
    # Original printf order is preserved by derive. No parse/re-encode of user input.
    target=b'R'+json.dumps(out['summary'],separators=(',',':')).encode('ascii')+b'\n'
    need(type(stdout) is bytes and stdout==target,'raw host stdout')
    return dict(out,raw_wire=True,stdout_sha256=sha(stdout))

def score_record(result,stderr,plane_sha,pins,*,observed_pins=None):
    """Only after an outside reader authenticates the ready byte and parses without duplicate keys."""
    out=_check(stderr,plane_sha,pins,observed_pins)
    target=out['summary']
    need(type(result) is dict and result.keys()==target.keys() and all(
        type(result[k]) is type(v) and result[k]==v for k,v in target.items()),'record')
    return out
