"""Recompute the isolated down screen from relative intervals and synthetic digests."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys

D = Path(__file__).resolve().parent
OBSERVED = '3699dcd4df8a1597376a17437a420e7212f27bc24fdb0175b3a068b83a0897a6'
PRIOR = 'bfd8a0c67f4d9a5d18b04d0b6ffcc26eb844c88d88723589dd128e7e7749b0e5'
OPERANDS = (
    '633d5d1e72658daeec319e3309ab2e68263b89949275ad85d3975bb13c030822',
    'c31e2cb20335e4a3401caf1e8c011fab015bb947c9204aa21a7dc06dffdae185',
    '254c418603ae9ecac4d26c8ce44762326ad46ba5ff5db35b2e91d95e7d592db9',
    'f2f47a02ea815ab5773d9e4eb0fe14d161d01fcb8e385bc809e5ea6efdd12664',
    'a4eb0a3d22064869cc7d3377af42db9828abee67a5fdfd247caaa3104a65b49d',
)
ORDER = (0, 1, 0, 1, 1, 0, 0, 1, 1, 0)
STEPS = ('prepare', 'issue', 'sync', 'drain')


def need(ok, name):
    if not ok:
        raise ValueError(name)


def exact_bytes(path, digest):
    b = path.read_bytes()
    need(path.resolve(strict=True) == path and sha256(b).hexdigest() == digest, path.name)
    return b


def read():
    return json.loads(exact_bytes(D / 'observed.json', OBSERVED))


def ratio(ns):
    return [ns.numerator, ns.denominator]


def check(record):
    prior = json.loads(exact_bytes(D.parent / 'CooperativeDown/observed.json', PRIOR))
    source = runpy.run_path(str(D / 'source.py'))
    need(record['study'] == 'paired-down-2048' and prior['decision'] == 'pass_selected_checkpoints'
         and record['hardware'] == prior['hardware'], 'scope')
    build = record['build']
    need(build['host_sha256'] == sha256(source['material']()).hexdigest()
         and tuple(build['libraries']) == source['libraries'](prior['build']['libraries'][1])
         and build['commands'] == 1 and build['guards'] == 9, 'build')
    process = record['process']
    for section, fields in ((build, ('supervisor', 'wrapper', 'verifier', 'diagnostic_bytes')),
                            (process, ('child', 'reap', 'supervisor', 'wrapper', 'verifier', 'stderr_size'))):
        need(all(type(section[k]) is int and section[k] == 0 for k in fields), 'status')
    a = record['admission']
    need(len(a['cpu_idle_percent']) == len(a['gpu_percent']) == 4
         and all(len(pair) == 2 and all(65 <= x <= 100 for x in pair) for pair in a['cpu_idle_percent'])
         and all(0 <= x <= 15 for x in a['gpu_percent'])
         and a['swapins_delta'] == a['swapouts_delta'] == 0, 'admission')
    need(process['output_size'] == 2304 and process['samples'] >= 2
         and 0 < process['observed_peak_bytes'] < 12 << 30
         and process['process_peak_comparable'] is False, 'coverage')
    s = record['observation']
    h = s['hashes']
    need(len(h) == 24 and tuple(h[5:10]) == OPERANDS
         and all(len(bytes.fromhex(d)) == 32 and int(d, 16) > 0 for d in h)
         and sha256(bytes.fromhex(''.join(h[:5]))).hexdigest() == source['CORRECTED']
         and h[3] == h[4] and h[2] == h[13] and len(set(h[:13])) == 12
         and h[12] == '7e2594b949fcd3fdff91d55ce177a8751f7eec7953b4b87d0e08ef78e471c46a'
         and h[14:] == [h[11]] * 10, 'planes')
    rows = s['samples']
    need(len(rows) == 10 and len(s['pairs']) == 4 and s['arena_bytes'] == 761077504, 'shape')
    total = s['common_setup_ns'] + sum(s['pipeline_setup_ns']) + s['fixture_setup_ns'] + s['post_audit_ns']
    peaks = [0, 0]
    device = []
    wall = []
    for i, (arm, row) in enumerate(zip(ORDER, rows)):
        need(row['index'] == i and row['arm'] == arm and row['warmup'] is (i < 2), 'sequence')
        p = row['phase_ns']
        elapsed = row['elapsed_ns']
        wall.append(elapsed)
        device.append(Fraction(*row['gpu_duration_ns']))
        need(set(p) == set(STEPS) and all(type(t) is int and t > 0 for t in p.values())
             and sum(p.values()) == elapsed and 0 < device[i] <= elapsed, 'duration')
        outside = [row[k] for k in ('gap_before_ns', 'poison_ns', 'audit_ns')]
        need(min(outside) >= 0, 'interval')
        total += elapsed + sum(outside)
        alloc = row['device_allocated_bytes']
        need(len(alloc) == 4 and min(alloc) >= s['arena_bytes'], 'allocation')
        peaks[arm] = max(peaks[arm], *alloc)
    need(total == s['host_span_ns'] and peaks == s['per_arm_max_allocated_sample_bytes'], 'span')
    setup = s['pipeline_setup_ns'][1] - s['pipeline_setup_ns'][0]
    order = {'AB': [], 'BA': []}
    for i, pair in enumerate(s['pairs']):
        j = 2 + 2 * i
        a, b = (j + 1, j) if ORDER[j] else (j, j + 1)
        order['BA' if a > b else 'AB'].append((a, b))
        phase = {k: rows[b]['phase_ns'][k] - rows[a]['phase_ns'][k] for k in STEPS}
        need(pair == dict(control=a, candidate=b, delta_ns=wall[b]-wall[a],
                          gpu_delta_ns=ratio(device[b]-device[a]), phase_delta_ns=phase), 'paired delta')
    both = True
    for name, pairs in order.items():
        host = sum(wall[b] - wall[a] for a, b in pairs)
        gpu = sum(device[b] - device[a] for a, b in pairs)
        need(s['orders'][name] == dict(delta_sum_ns=host, delta_with_setup_ns=host+setup,
                                      gpu_delta_sum_ns=ratio(gpu)), 'order cost')
        both = both and host < 0 and host + setup < 0 and gpu < 0
    arm_times = [sorted(t for i, t in enumerate(wall) if i >= 2 and ORDER[i] == arm) for arm in (0, 1)]
    direct = sum(arm_times[1]) - sum(arm_times[0])
    med2 = sum(arm_times[1][1:3]) - sum(arm_times[0][1:3])
    warm = wall[1] - wall[0]
    gross = direct + warm + setup
    faster = both and med2 < 0 and gross < 0
    memory = peaks[1] <= peaks[0]
    need(s['all_ten_with_both_setups_delta_ns'] == gross and s['pooled_median_delta_ns'] == [med2, 2]
         and s['measured_sum_delta_ns'] == direct and s['warmup_delta_ns'] == warm, 'charges')
    need(s['lower_both_with_charges'] is faster and s['allocation_samples_nonincreasing'] is memory
         and s['disposition'] == ('hold_for_independent_review' if faster and memory else 'stop')
         and s['speed_credit'] is s['eligible'] is s['whole_request'] is False
         and s['spill_observed'] is s['process_peak_bytes'] is None, 'decision')
    return dict(decision=s['disposition'], measured_sums_ns=list(map(sum, arm_times)),
                charged_delta_ns=gross, compared_bf16=len(rows)*2048*5120, speed_credit=False)


if __name__ == '__main__':
    need(sys.argv[1:] in ([], ['--operands']), 'option')
    record = read()
    verdict = check(record)
    if sys.argv[1:]:
        oracle = runpy.run_path(str(D / 'oracle.py'))
        need(oracle['regenerate']() == OPERANDS, 'operand regeneration')
        verdict['regenerated_operands'] = 5
    print(json.dumps(verdict, sort_keys=True))
