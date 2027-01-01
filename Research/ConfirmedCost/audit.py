"""Offline replay of aggregate host times, GPU intervals and memory. No model or device."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PIN = '594700def275f00766ea7f82632bdb8ce299387d9f46d5f07bec8e1355c65870'
LAST = '6443a8338e5947e3c42cdf233244bbdc796246c2ff5b3601f66939ea808162b0'
JOBS = [[13, 2], [14, 3], [6, 15], [7, 16], [8, 17], [9, 18], [19, 28],
        [20, 29], [21, 30], [22, 31], [32, 41], [33, 42], [34, 43], [35, 44]]
PHASES = set('prepare create_encode_commit wait_during_submission other_during_submission '
             'wait_after_last_submit other_sync drain'.split())
BLOCKS = set('pre qkv rotate_qk append expand attention o residual post gate_up activate down final'.split())


def need(ok, why):
    if not ok:
        raise ValueError(why)


def same(x, y):
    def pack(a):
        return json.dumps(a, sort_keys=True, allow_nan=False)
    return pack(x) == pack(y)


def read(path, pin):
    b = path.read_bytes()
    need(sha256(b).hexdigest() == pin, 'pin')
    return json.loads(b)


def numbers(xs):
    need(all(type(x) is int and x >= 0 for x in xs), 'unsigned counts')


def admission(a):
    need(len(a) == 4, 'admission length')
    for cpus, gpu in a:
        numbers([*cpus, gpu])
        need(len(cpus) == 2 and min(cpus) >= 65 and max(cpus) <= 100 and gpu <= 15, 'load')


def custody(d):
    prior = read(HERE.parent / 'ConfirmedSchedule' / 'observed.json', LAST)
    b, r, s = d['build'], d['before'], d['survey']
    need(prior['decision'] == b['previous_clock_hold'] == 'reject_block_clock', 'old veto')
    need(d['ac'] is True and d['host'] == 'M5 Pro 48 GiB' and
         same([d['schema'], d['layers'], d['chunks']], [1, 2, [2048, 2048]]) and
         same(d['order'], ['control', 'relay', 'relay', 'control']), 'scope')
    admission(b['admission'])
    admission(d['admission'])
    need(same([b['exits'], b['bytes'], b['guards'], b['revised_checks']],
              [[0] * 3, 96320, 9, 23]) and b['earlier_fixture'], 'preparation')
    need(r['decision'] == 'refused_before_registration' and
         same([r['swap_delta'], r['counter_check_exit']], [[4, 0], 1]) and
         r['registered'] is r['launched'] is r['scored'] is False, 'refusal')
    need(s['samples'] == 61 and s['steady_ns'] >= 300_000_000_000 and
         s['gpu_range'][1] <= 15 and s['free_pct'][0] >= 32 and
         same([s['swap_delta'], d['swap_delta'], d['exits']], [[0, 0], [0, 0], [0]*5]), 'admission')
    c = d['checks']
    need(same([c['matched_plane_digests'], c['dependencies'], c['commands'], c['confirmed']],
              [4*86, 4*50, 4*52, 4*52]) and 0 < c['wire_bytes'] <= 65536 and
         c['internal_casts'] is c['simultaneous_issue'] is c['whole_request'] is False, 'coverage')
    need(len(c['margins']) == 4, 'windows')
    for m in c['margins']:
        numbers([m['added_min_ticks'], m['original_min_ticks']])
    need(d['model'] is d['speed_credit'] is d['eligible'] is False and
         d['physical_read_bytes'] is None, 'claim')
    clocks = d['sample_clocks_ns']
    numbers(clocks)
    need(len(clocks) == len(d['sample_bytes']) == 14 and
         all(0 < x < y and y-x <= 1_500_000_000 for x, y in zip(clocks, clocks[1:])), 'samples')
    peaks = []
    for row in d['sample_bytes']:
        numbers(row)
        resident, wired, mapped, mapped_wired = row
        peaks.append(max(wired, resident + max(0, mapped_wired - mapped)))
    need(max(peaks) == d['peak'] < 12 << 30, 'peak')
    control, relay = d['logical']['control'], d['logical']['relay']
    need(relay['groups'] == 2 * control['groups'] == 208896 and
         relay['activation_bytes'] == 2 * control['activation_bytes'] == 169114337280 and
         relay['unpacked_coefficients'] == control['unpacked_coefficients'] == 42278584320 and
         [control['scratch_per_group'], relay['scratch_per_group']] == [18432, 4096], 'logical traffic')


def clock(w, index, arm):
    need(same(w['index'], index) and w['path'] == arm and
         w['waves'] == (52 if arm == 'control' else 38), 'arm')
    p, b, t = w['phase_ns'], w['wait_by_block_ns'], w['terms_ticks']
    numbers([*p.values(), *b.values(), w['wait_ns'], w['elapsed_ns'], w['span_ticks']])
    need(set(p) == PHASES and set(b) == BLOCKS and sum(p.values()) == w['elapsed_ns'] > 0, 'phases')
    need(sum(b.values()) == p['wait_during_submission'] + p['wait_after_last_submit'] ==
         w['wait_ns'], 'wait')
    need(set(t) == {'projection', 'attention', 'outside', 'minus_overlap'} and
         all(type(x) is int for x in t.values()) and sum(t.values()) == w['span_ticks'] > 0, 'GPU span')
    overlap = -t['minus_overlap']
    need(0 <= overlap <= min(t['projection'], t['attention']) and t['outside'] >= 0 and
         same([overlap, t['attention']], w['overlap_fraction']) and t['attention'] > 0, 'overlap')
    return Fraction(overlap, t['attention'])


def compare(p, c, r):
    rows = p['ready_pairs']
    need(same([x['jobs'] for x in rows], JOBS), 'job order')
    ceiling = captured = overlap = 0
    for x in rows:
        a, b = x['control_union_ticks'], x['relay_union_ticks']
        numbers([*a, *b, x['ceiling_ticks'], x['relay_intersection_ticks']])
        need(len(a) == len(b) == 2 and min(a) == x['ceiling_ticks'] and
             x['relay_intersection_ticks'] <= min(b), 'intersection')
        ceiling += min(a)
        captured += x['relay_intersection_ticks']
        attention = x['jobs'][0] % 13 == 9
        need(x['attention_gate_up'] is attention, 'pair classification')
        if attention:
            overlap += x['relay_intersection_ticks']
    gap = r['span_ticks'] - c['span_ticks']
    dt = r['elapsed_ns'] - c['elapsed_ns']
    terms = p['shortfall_terms_ticks']
    need(same([p['span_delta_ticks'], p['elapsed_delta_ns'], p['ceiling_ticks']], [gap, dt, ceiling]) and
         terms['ceiling_minus_intersection'] == ceiling - captured and
         sum(terms.values()) == gap + ceiling and
         overlap == c['terms_ticks']['minus_overlap'] - r['terms_ticks']['minus_overlap'], 'accounting')
    costs = {k: r['wait_by_block_ns'][k] - c['wait_by_block_ns'][k] for k in BLOCKS}
    need(sorted(costs, key=costs.get, reverse=True)[:2] == ['down', 'gate_up'], 'cost ranking')
    return dict(delta_ns=dt, down_wait_ns=costs['down'], gate_up_wait_ns=costs['gate_up'],
                elapsed_change_pct=round(100*dt/c['elapsed_ns'], 3),
                control_ceiling_pct=round(100*ceiling/c['span_ticks'], 3))


def audit(d):
    custody(d)
    windows = d['windows']
    ratios = [clock(w, i, d['order'][i]) for i, w in enumerate(windows)]
    gaps = d['between_windows_ns']
    numbers([*gaps, d['outside_span_combined_ns']])
    span = sum(w['elapsed_ns'] for w in windows) + sum(gaps)
    need(len(windows) == 4 and len(gaps) == 3 and span == d['first_start_to_last_drain_ns'] and
         span + d['outside_span_combined_ns'] == d['grant_to_done_ns'], 'full interval')
    pairs = d['comparison']
    need(same([[x['control'], x['relay']] for x in pairs], [[0, 1], [3, 2]]), 'pairing')
    rows = [compare(x, windows[x['control']], windows[x['relay']]) for x in pairs]
    need(all(ratios[x['control']] < ratios[x['relay']] for x in pairs) and
         all(r['delta_ns'] > 0 for r in rows) and d['decision'] == 'reject_elapsed', 'decision')
    return dict(decision=d['decision'], pairs=rows, peak_bytes=d['peak'], model=False)


if __name__ == '__main__':
    print(json.dumps(audit(read(HERE / 'observed.json', PIN)), indent=2))
