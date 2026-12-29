"""Offline activation-count replay. The supervisor owns build custody and run validity."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AC = ROOT/'docs/prefill/project-cycle2/evidence/ac-02/data/records'
REPLAY = HERE.parent/'ProjectFreshElision/elision.py'
CURRENT = {
    8192:'a2e51b1b5f8ae6aeb2b13defb4a82ed816d28272d7b654e4f6822d6db2d8aafe',
    32704:'de343a6a55c0356687364c6323e2ff78600988b68c5871870c7a53bf162916b2'}
ORIGINAL = {
    8192:'5350daef3411a68e916cf7bc653d1cd723339f792b30dbd36562e83cfa602f6e',
    32704:'ae7af0bed13d48b019a1712f761ab44fc4803f967849afc83839619293452e6b'}
DYNAMIC = {'before','binary_sha256','created_unix','decode_tps','ended_unix','first_text_s',
           'peak_gib','peak_rss_bytes','ttft_s'}
PREFIX = b'ACTIVATION_COUNTS '


def require(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path,expected):
    require(path.is_file() and not path.is_symlink(), 'missing file')
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==expected,'changed dependency '+path.name)
    return raw


pinned(REPLAY,'13f8173bfbbe2cc371ed5b148a1cbf3f14c4c63589b981b928edbbf06fe0d176')
E = runpy.run_path(str(REPLAY))


def encode(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def reference(n):
    E['shape'](n)
    current,original=[json.loads(pinned(AC/f'audit-{arm}-{n}-0.json',pins[n]))['row']
                      for arm,pins in (('current',CURRENT),('original',ORIGINAL))]
    unchanged=set(current)-DYNAMIC-{'marker','settings','arm'}
    require(all(encode(current[k])==encode(original[k]) for k in unchanged)
            and current['active_bytes']==n*46080 and len(current['token_ids'])==64
            and sha256(encode(current['token_ids'])).hexdigest()==current['tokens_sha256']
            and current['reused_tokens']==0 and current['document']=='dictionary','AC anchors')
    return current,original


def check_counts(n,counts):
    expected=E['sites'](n)
    require(type(counts) is list and len(counts)==len(expected),'incomplete census')
    for r,(key,m) in zip(counts,expected.items()):
        require(type(r) is list and len(r)==5 and all(type(v) is int for v in r)
                and tuple(r[:3])==key and r[3]==m and 1<=r[4]<=m,'site order, type or multiplicity')


def parse(stderr,n):
    """Return aggregate counts only. The original dispatch and state lines must come first."""
    anchor,_=reference(n)
    require(type(stderr) is bytes and len(stderr)<128*1024,'stderr input')
    sealed=(' '.join(anchor['marker'])+f"\nstate {n} {n*46080} {anchor['cache_sha256']}\n").encode()+PREFIX
    require(stderr.startswith(sealed) and stderr.endswith(b'\n') and stderr.count(b'\n')==3,'stderr framing')
    payload=json.loads(stderr[len(sealed):])
    require(type(payload) is list and len(payload)==2 and type(payload[0]) is int and payload[0]==n,
            'counts header')
    check_counts(n,payload[1])
    require(stderr==sealed+encode(payload)+b'\n','noncanonical stderr')
    return payload[1]


def bound(n,counts):
    check_counts(n,counts)
    def data(key):
        name=E[key].format(n)
        return json.loads(pinned(ROOT/name,E['PINS'][name]))
    trace,pair=data('GPU'), data('PAIR')
    rows=trace['rows']
    profiled=round(pair['profile_s']*1e9)
    require(trace['n']==n and E['union'](rows)==round(pair['gpu']['covered_s']*1e9)
            and pair['matched_predictions']==64 and pair['power']=='AC Power','budget anchors')
    upper={str(g):100*E['upper'](n,rows,counts,g)/profiled for g in (64,256)}
    sites={}
    for stage in (1,5,7,9):
        local=[r for r in counts if r[2]==stage]
        tiles=[E['tiles'](m,d,64) for _,_,_,m,d in local]
        sites[str(stage)]=dict(sites=len(local),live_rows=sum(r[3] for r in local),
                                possible_repeats=sum(r[3]-r[4] for r in local),
                                sites_saving_a_tile_at_most=sum(t>0 for t in tiles),
                                removable_tiles_at_most=sum(tiles))
    return dict(n=n,sites=sites,rows=len(counts),upper_pct=upper,
                below_three_pct=upper['64']<3,reuse_authorized=False)


def verify(n,row,counts):
    current,original=reference(n)
    require(type(row) is dict and set(row)==set(current),'low_run schema')
    for k in sorted(set(current)-DYNAMIC):
        require(encode(row[k])==encode(current[k]),'AC control mismatch '+k)
    binary=row['binary_sha256']
    require(type(binary) is str and len(binary)==64 and set(binary)<=set('0123456789abcdef')
            and binary not in ('0'*64,current['binary_sha256'],original['binary_sha256']),'probe binary')
    return bound(n,counts)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('n',type=int,choices=CURRENT)
    p.add_argument('report',type=Path)
    p.add_argument('stderr',type=Path)
    args=p.parse_args()
    print(encode(verify(args.n,json.loads(args.report.read_bytes()),parse(args.stderr.read_bytes(),args.n))).decode())
