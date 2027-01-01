"""Rebuild the synthetic inputs and audit the public projection. No launch."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

ROOT = Path(__file__).resolve().parent
PIN = 'bfd8a0c67f4d9a5d18b04d0b6ffcc26eb844c88d88723589dd128e7e7749b0e5'


def need(value, label):
    if not value:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def same(left, right):
    return compact(left) == compact(right)


def signed_source(name, pin):
    path = ROOT / name
    need(path.resolve(strict=True) == path and sha(path.read_bytes()) == pin, 'source')
    return runpy.run_path(str(path))


def observed():
    raw = (ROOT / 'observed.json').read_bytes()
    need(sha(raw) == PIN, 'record identity')
    return json.loads(raw)


def check_guard(row):
    exits = dict(child=0, reap=0, supervisor=0, wrapper=0, verifier=0)
    need(same(row['exit'], exits) and same([row['stdin_bytes'], row['bytes'], row['stderr_bytes']], [0, 5120, 0]), 'transport')
    ns = row['relative_ns']
    samples = row['sample_ns']
    tags = ['R', 'startup', 'G', 'D', 'final', 'E', 'eof', 'exit', 'reap']
    need(set(ns) == set(tags) and len(samples) == row['samples'] == 6, 'coverage')
    times = [ns[tag] for tag in tags]
    need(all(type(v) is int and v > 0 for v in times + samples), 'clocks')
    need(all(x < y for x, y in zip(times, times[1:])), 'phase order')
    need(ns['R'] < samples[0] <= ns['startup'] and ns['D'] < samples[-1] <= ns['final'], 'boundary samples')
    need(all(ns['G'] < t < ns['D'] for t in samples[1:-1]), 'interior')
    need(ns['R'] <= 10**9 and ns['reap'] - ns['E'] <= 10**9, 'exit or entry time')
    need(ns['G'] - ns['R'] <= 1500000000 and ns['E'] - ns['D'] <= 1500000000, 'grant')
    need(all(0 < y - x <= 1500000000 for x, y in zip([0] + samples, samples + [ns['reap']])), 'sample gap')
    need(row['peak_bytes'] == 770589752 < 12 << 30 and row['arena_bytes'] == 677650688, 'sampled memory')


def verify(report):
    need(report['study'] == 'cooperative-down-2048' and report['decision'] == 'pass_selected_checkpoints', 'decision')
    need(same(report['hardware'], dict(device='M5 Pro', memory_gib=48, ac=True)), 'device')
    shape, build = report['shape'], report['build']
    need(same(shape, dict(m=2048, n=5120, k=17408, grid=[80, 32, 1], threads=[32, 1, 1])), 'geometry')
    need(all(type(build[k]) is int and build[k] == 0 for k in ('diagnostic_bytes', 'supervisor', 'wrapper', 'verifier')), 'compiler exits')
    need(build['commands'] == 5 and build['guards'] == 25 and build['fast_math'] is False and
         build['metal'] == '4.0' and build['macos_target'] == '26.2', 'build scope')
    check_guard(report['guard'])
    limits = report['admission']
    need(limits['swapins_delta'] == limits['swapouts_delta'] == 0 and limits['readiness_samples'] == 61 and
         limits['stability_ns'] >= 300 * 10**9 and len(limits['cpu_idle_percent']) == len(limits['gpu_percent']) == 4 and
         all(len(pair) == 2 and 65 <= min(pair) <= max(pair) <= 100 for pair in limits['cpu_idle_percent']) and
         all(0 <= v <= 15 for v in limits['gpu_percent']), 'admission')
    need(same(report['claims'], dict(every_update=False, full_plane_replay=False, spill_measured=False,
         speed=False, first_token=False, model_quality=False, tail_shapes=False, route_enabled=False)), 'claims')
    val = report['arithmetic']
    words = shape['m'] * shape['n']
    need(same(val['checkpoints'], [16, 32, shape['k']]) and val['unchecked'] == shape['k'] // 16 - 3 and
         val['early_fp32'] == 2 * words and val['terminal_fp32'] == val['ordinary_bf16'] == val['traced_bf16'] == words and
         val['signed_ties_per_full_plane'] == 32 * shape['m'] and val['dispatches'] == 4, 'counts')
    src = signed_source('source.py', '067a2abc9aa37e5437eb40b91c1a66ab1a9f244a6588370d75b63be75a229217')
    assembly = src['material']()
    need(sha(assembly['capture.mm']) == build['host'] and src['ARENA'] == report['guard']['arena_bytes'], 'host')
    need(sha(assembly['down.metal']) == build['shaders']['ordinary'] and
         sha(assembly['trace.metal']) == build['shaders']['instrumented'] and
         src['inverse'](assembly['trace.metal']) == assembly['down.metal'] and
         src['CONTROL'] == build['shaders']['reference'] and build['libraries'][0] == src['LIB'], 'shaders')
    need(list(src['GOLD']) == val['order'] and sha(src['order']()[2]) == val['order'][0], 'order')
    d = val['digests']
    need(set(d) == set(src['NAMES']), 'plane inventory')
    args = [d[k] for k in src['NAMES']]
    need(tuple(args[:7]) == src['input_pins']() == src['INPUTS'], 'independent inputs')
    need(len(set(args[:11])) == 11 and args[7:11] == args[11:15] and args[10] == args[15], 'word commitments')
    need(same(report, observed()), 'different record')
    return dict(decision=report['decision'], comparisons=words, checkpoints=val['checkpoints'],
                peak_process_bytes=report['guard']['peak_bytes'], speed_measured=False, eligible=False)


if __name__ == '__main__':
    print(json.dumps(verify(observed()), sort_keys=True))
