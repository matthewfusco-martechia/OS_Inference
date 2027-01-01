"""Check the seven projection host streams and redacted aggregate. No execution."""
from hashlib import sha256
from pathlib import Path
import json, os, stat

ROOT=Path(__file__).resolve().parents[2]
PINS=('04dc156488053a2371d65e4f1fa89aa9c545202cfb7b09bfa90a21f5030c118e',
      'a10a65837d597eba6c7f46b2d20574339645e653565c8c7ee054d28416ccb6d8',
      'e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4')
SOURCES={
    'Research/OrderControl/compare.py':'9ffab6405176576a4ce4b0541b7eb69b8d0b8e4bf4dbfbf81159b6cfcc749075',
    'Research/OrderControl/observed.json':'a493c74b18921e958c561cf694a864cba1006b343fd7cf211083900708e1aaf0',
    'Research/RelayRoles/roles.mm':'7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211',
    'Research/RelayRoles/fixture.hpp':'56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84',
    'Research/RelayRoles/control.py':'f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c',
    'Research/RelayPanel/relay.metal':'ed885a3de5ba369e7bd1df36c18a9b67e22b2d39e93216966ac32d98b888b92b',
    'Research/RelayWitness/source.py':'d0e8eaf8004ccc56c5ddf667cacf8c4470e436f538345501a682d5bc67e4c0cb'}
# Name, N, K, registered interior stripe. Every tap is 32 columns.
ROLES=(('query',5120,5120,1216),('key',1024,5120,480),('value',1024,5120,704),
       ('output',5120,5120,4768),('gate',17408,5120,5952),('up',17408,5120,7136),
       ('down',5120,17408,3264))

def need(ok,reason):
    if not ok: raise ValueError(reason)

def sha(b): return sha256(b).hexdigest()

def _read(path,pin,limit,private=True):
    path=Path(path)
    need(path.is_absolute() and path.resolve(strict=True)==path,'file identity')
    st=path.lstat()
    need(stat.S_ISREG(st.st_mode) and 0<st.st_size<=limit,'file bounds')
    if private:
        need(st.st_uid==os.getuid() and not st.st_mode&0o077 and st.st_nlink==1,'private evidence')
    def identity(x):
        return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        need(identity(st)==identity(os.fstat(f.fileno())),'open drift')
        raw=f.read(limit+1)
        need(identity(st)==identity(os.fstat(f.fileno()))==identity(path.lstat()),'read drift')
    need(len(raw)==st.st_size and type(pin) is str and sha(raw)==pin,'digest')
    return raw

def coverage():
    m=2048
    lines=[]
    rows=[]
    for seed,(name,n,k,middle) in enumerate(ROLES,1):
        starts=[0,middle,n-32]
        need(middle==32*(1+37*seed%(n//32-2)) and len(set(starts))==3,'stripe')
        lines.extend(f'role={name} {phase}\n' for phase in
                     ('control',*(f'stripe={c}' for c in starts),'full'))
        rows.append(dict(name=name,n=n,k=k,stripes=starts,prefixes=m*96*(k//16),
                         coefficients=k*96,full_words=m*n))
    totals={key:sum(row[key] for row in rows) for key in ('prefixes','coefficients','full_words')}
    # Largest live set occurs on down during tap. No activation temporaries then.
    k=17408
    common=3*2*m*k
    weights=5120*k*41//16
    full=12*m*5120
    tap=2*4*m*32*(k//16)+64*k+12*m*32
    peak=common+weights+full+tap+(3+4+4+7)*512
    summary=dict(ok=True,roles=len(rows),rows=m,columns_per_tap=96,**totals,
                 activation_words=2*m*k,peak_buffer_bytes=peak)
    need((len(lines),*totals.values(),peak)==(35,591396864,4620288,106954752,1140466688),'extent')
    return rows,''.join(lines).encode(),summary

def _wire(summary):
    return b'R'+json.dumps(summary,separators=(',',':'),allow_nan=False).encode()+b'\n'

def verify_record(result,err,*,stderr_sha,pins,exits):
    """For a decoded result ONLY after independent, duplicate-safe receipt replay."""
    for path,h in SOURCES.items(): _read(ROOT/path,h,65536,False)
    need(type(pins) in (list,tuple) and all(type(h) is str for h in pins)
         and tuple(pins)==PINS,'host, candidate, retargeted control')
    need(type(exits) is dict and set(exits)=={'wrapper','supervisor','child','reap'} and
         all(type(v) is int and v==0 for v in exits.values()),'external exits')
    rows,markers,expected=coverage()
    need(type(err) is bytes and type(stderr_sha) is str and sha(err)==stderr_sha,'marker digest')
    need(err==markers,'incomplete or divergent phase sequence')
    need(type(result) is dict and result.keys()==expected.keys() and
         all(type(result[k]) is type(v) and result[k]==v for k,v in expected.items()),'summary')
    return dict(scope='bounded host comparisons only',markers_sha256=stderr_sha,
                counts=expected,roles=rows,commands=65,
                withheld=['independent raw numeric replay','independent SiLU','attention and active KV',
                          'separate signed order','whole request','custody','timing'])

def verify(stdout_path,stderr_path,*,stdout_sha,stderr_sha,pins,exits):
    """Raw host stdout includes R. Never reconstruct it from a parsed journal."""
    raw=_read(stdout_path,stdout_sha,4097)
    err=_read(stderr_path,stderr_sha,65536)
    expected=coverage()[2]
    # Only the exact fixed printf wire encoding is accepted, including key order.
    need(raw==_wire(expected),'noncanonical host output')
    return verify_record(json.loads(raw[1:]),err,stderr_sha=stderr_sha,pins=pins,exits=exits)

def previous_failure():
    """Redacted historical record. No inference of the missing FP32 words."""
    raw=_read(ROOT/'Research/RelayOutcome/record.json',
              '1df8bf202154fb672d5617b1b7056ab2f300d327322e323400ac50e0711e4814',65536,False)
    record=json.loads(raw)
    r=record['roles']
    need(record['decision']=='retired' and record['timing_eligible'] is False and
         record['service_run'] is False and r['completed_roles']==0 and
         r['comparison']=='prefix' and r['complete_fp32_words_retained'] is False and
         r['child_exit'] is None and r['sampled_peak_bytes'] is None,'old closure')
    return r

def recorded():
    """Return trusted aggregate fields after format and consistency checks.

    Authenticating runs still requires the original process and sampler receipts.
    """
    raw=(Path(__file__).resolve().parent/'observed.json').read_bytes()
    need(sha(raw)=='5425ed5fb3a246d5b39a9aff56812935f1673a29c62e12834c2642c108b2dba7','record')
    r=json.loads(raw)
    for path,h in SOURCES.items():_read(ROOT/path,h,65536,False)
    old=previous_failure()
    prior=r['prerequisites']
    need(old['completed_roles']==0 and prior['previous_decision']=='retired' and
         prior['previous_control_sha256']=='d64f1aabfad7520525dfdb8ebb91c1d96301095dac50f07d6990dcef343aa208'
         and prior['first_wrapper_exit']==1 and prior['first_supervisor_exit'] is None
         and prior['first_launched'] is False,'retirement')
    order=json.loads((ROOT/'Research/OrderControl/observed.json').read_bytes())
    need(order['order']['exact'] is True and order['timing_eligible'] is False
         and order['build']['library_sha256']==PINS[2],'control')
    files=r['files']
    need(tuple(files[k+'_sha256'] for k in ('host','candidate','control'))==PINS,'products')
    roles,markers,expected=coverage()
    need(sha(_wire(expected))==files['stdout_sha256'] and sha(markers)==files['stderr_sha256']
         and r['phase_markers']==len(markers.splitlines())==35,'stream predictions')
    need(r['counts']==expected and len(roles)==r['shape']['roles']==7
         and r['dispatches']==7*(1+3*2+2)+2,'counts')
    for v in [*r['reviews'].values(),*r['exits'].values()]:
        need(type(v) is int and v==0,'completion')
    g=r['guards']
    need(g['ac'] is True and g['swapins_delta']==g['swapouts_delta']==0 and
         len(g['idle_pct'])==len(g['gpu_pct'])==4 and
         all(len(row)==2 and all(65<=n<=100 for n in row) for row in g['idle_pct']) and
         all(0<=n<=15 for n in g['gpu_pct']),'load')
    estimates=r['process_samples_bytes']
    need(len(estimates)==7 and 0<min(estimates)<=max(estimates)==r['sampled_peak_bytes']<12<<30,'memory')
    need(r['decision']=='bounded_host_match' and
         all(r[k] is False for k in ('independent_silu','independent_attention','active_kv_verified',
                                       'timing_eligible','model_run')),'scope')
    return r
