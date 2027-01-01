"""Offline diagnostic of the incomplete M5 comparison. No benchmark entry point."""
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OBS = '6443a8338e5947e3c42cdf233244bbdc796246c2ff5b3601f66939ea808162b0'
PRIOR = '26f57ec774f40f0c0ceafcfc5fda0205e1c1bc6b3434d0e5dcd6e3d207f721f0'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, pin):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, 'record identity')
    return json.loads(raw)


def same(a, b):
    def pack(d):
        return json.dumps(d, allow_nan=False, sort_keys=True)
    return pack(a) == pack(b)


def labels():
    # Two layer/chunk pairs, in the order used by the serial control.
    for node in (0, 2, 1, 3):
        for k in (0, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15):
            p = 17 * node + k
            yield f'{node}:{k}' if k in (3, 8) else f'{p}->{p+1}'
        if node < 2:
            yield f'{17*node+16}->{17*node+34}'


def failed_checks(stamps):
    """Diagnostic only. Missing stamps cannot select a failed inequality."""
    if stamps is None:
        return None
    need(type(stamps) is list and len(stamps) == 4 and
         all(type(v) is int and 0 < v < 2**64 for v in stamps), 'clock tuple')
    a, b, c, d = stamps
    return [name for fails, name in ((a >= b, 'issue'), (b > c, 'order'),
                                      (c >= d, 'confirmation')) if fails]


def summarize(doc):
    old = read(ROOT.parent/'EventDependency/observed.json', PRIOR)
    need(same(doc['schema'], 1) and doc['host'] == 'AC M5 Pro 48 GiB' and
         same(doc['layers'], 2) and same(doc['chunks'], [2048, 2048]) and
         doc['order'] == ['control', 'relay', 'relay', 'control'] and
         same(doc['planned_waves'], [52, 38, 38, 52]), 'scope')
    b = doc['build']
    need(same(b['libraries'], old['setup']['libraries']) and
         b['program'] == '28150ef5b66385312fbf875a4b6b697fa7dc2068396a5cab9c44f2d11eb034bc' and
         b['source'] == '57e098cdae8d65e9311b07a439bc9a74390b0d266fe8a35877c4902af4a1e103' and
         same([b['exit'], b['resource_checks']], [0, 9]), 'build')
    need(same(doc['before'], dict(registration_exit=1, swapins_change=4,
         swapouts_change=0, ticket=False, launch=False)), 'earlier refusal')
    l = doc['admission']
    need(same(l['swap_change_until_last_sample'], [0, 0]) and
         len(l['idle_pct']) == len(l['gpu_pct']) == 4 and
         all(len(xs) == 2 and all(type(v) is int and 65 <= v <= 100 for v in xs)
             for xs in l['idle_pct']) and
         all(type(v) is int and 0 <= v <= 15 for v in l['gpu_pct']), 'guard')
    m = doc['monitor']
    ages, sizes = m['age_ns'], m['bytes']
    need(m['full'] is False and len(ages) == len(sizes) == 5 and
         all(type(v) is int and 0 < v < 20_000_000_000 for v in ages) and
         all(0 < b-a <= 1_500_000_000 for a, b in zip([0]+ages, ages)) and
         all(type(v) is int and 0 < v < 12 << 30 for v in sizes) and
         same(max(sizes), m['partial_peak_bytes']), 'partial monitoring')
    rec = doc['record']
    ref = old['trial']['reference']
    need(rec['path'] == 'control' and same([rec[k] for k in
         ['returned_lines', 'expected_lines', 'plane_matches', 'confirmations']],
         [3, 13, 86, 52]) and len(ref) == 86 and
         rec['ledger'] == sha256(''.join(ref).encode('ascii')).hexdigest(), 'first control')
    names = list(labels())
    need(len(names) == len(set(names)) == 50 and
         [row[0] for row in rec['gaps']] == names, 'edge order')
    original, added = [], []
    for key, value in rec['gaps']:
        need(type(value) is int and 0 <= value < 2**64, 'invalid gap')
        (original if ':' in key else added).append(value)
    need(len(original) == 8 and len(added) == 42 and
         same(rec['min_wave_gap_ticks'], min(original + added)), 'minimum')
    failure = doc['failure']
    need(same(failure, dict(first_missing_index=1, stderr='block clock',
         raw_stamps=None, events=['R', 'startup', 'G']+['poll']*4,
         barrier='unexpected control byte or EOF', contained=True, child_exit=2,
         supervisor=1, wrapper=1, acceptance_exit=None, diagnostic_exit=0)), 'failed child')
    need(same(doc['claims'], dict.fromkeys(['timing', 'whole_request', 'quality',
         'arithmetic', 'model', 'simultaneous_issue', 'promotion'], False)) and
         doc['decision'] == 'reject_block_clock', 'invalid acceptance')
    return dict(control_edges=50, min_original_ticks=min(original),
                min_added_ticks=min(added), first_gap_ticks=added[0],
                elapsed_comparisons=0, selected_failure=failed_checks(failure['raw_stamps']),
                decision='reject_block_clock', performance_eligible=False)


def replay():
    return summarize(read(ROOT/'observed.json', OBS))


if __name__ == '__main__':
    print(json.dumps(replay(), sort_keys=True))
