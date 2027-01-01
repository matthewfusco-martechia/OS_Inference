"""Replay the disclosed single-position evidence and the separate prelaunch refusal."""
from hashlib import sha256
import json
from pathlib import Path

PIN = '3358eed6bdee7101f9cc30159a1c26f5964cc0a83b998682a89f9dfc6ea8f7f3'
LIMIT = 12 << 30
GAP_NS = 1_500_000_000
SCOPE = dict(arm='instrumented-uncapped', platform='M5 Pro', os='27.2',
             model='Qwen3-14B 4-bit', power='AC', memory_gib=48)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def integer(value, low=0, high=2**63-1):
    require(type(value) is int and low <= value <= high, 'integer range')
    return value


def exact(actual, expected):
    def encoded(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)
    require(encoded(actual) == encoded(expected), 'unexpected fields or values')


def evidence():
    data = Path(__file__).with_name('observed.json').read_bytes()
    require(sha256(data).hexdigest() == PIN, 'wrong disclosure')
    return json.loads(data)


def check_entry(d):
    exact(d['scope'], SCOPE)
    exact(d['builds'], [
        dict(completed=12, started=13, held=True, swap_delta=[16, 0], commands=13),
        dict(completed=13, started=13, held=False, swap_delta=[0, 0], commands=13)])
    a = d['admission']
    require(len(a['cpu_idle_pct']) == len(a['gpu_busy_pct']) == 5, 'missing admission')
    for cpu, gpu in zip(a['cpu_idle_pct'], a['gpu_busy_pct']):
        require(len(cpu) == 2, 'CPU pair')
        for n in cpu:
            integer(n, 65, 100)
        integer(gpu, 0, 15)
    require(len(a['window_free_pct']) == 2, 'memory observations')
    for n in a['window_free_pct']:
        integer(n, 32, 100)
    exact(d['selected_limit_bytes'], integer(d['initial_limit_bytes'], (192 << 20)+1))
    exact(d['result'], dict(input_ids=8192, processed=8192, output_ids=64, reused=0, route='fresh',
          exit=0, audit=True, allocated_bytes=448266240, active_bytes=380390400,
          answer_checks=dict(active_matches=1, after_stop=0, approved=1, attempts=1, cancelled=0,
                             correct_answers=1, expected=2, full_id_matches=1, launched=1,
                             strict_stops=1, verified=1, zero_reuse=1)))


def peak(row):
    require(len(row) == 5, 'sample columns')
    resident, wired, mapped, locked, combined = map(integer, row)
    require(mapped <= resident and locked <= wired and combined <= resident, 'invalid subcategory')
    return integer(max(wired, resident + max(locked-mapped, 0)), 1, LIMIT-1)


def replay_memory(data, endpoint):
    exact(data['swap_delta'], [0, 0])
    phases, rss = data['phases_ns'], data['rss_high_bytes']
    require(len(phases) == len(rss) == 6, 'marker count')
    prev = high = 0
    for t, r in zip(phases, rss):
        prev = integer(t, prev+1)
        high = integer(r, max(1, high), LIMIT-1)
    samples = data['samples']
    require(len(samples) == 14, 'missing sample')
    exact(endpoint['sample'], len(samples)-1)
    # A sample from before D or after release cannot close this observation.
    t = prev
    for key in ('d_ns', 'ready_ns', 'stdout_ns'):
        t = integer(endpoint[key], t)
    require(t <= samples[-1]['start_ns'], 'final read too early')
    t = samples[-1]['end_ns']
    for key in ('checked_ns', 'ack_ns', 'release_ns', 'final_ns', 'exit_ns'):
        t = integer(endpoint[key], t)
    require(t-endpoint['d_ns'] <= GAP_NS, 'completion deadline')
    prior = prior_end = 0
    peaks, combined = [], []
    for s in samples:
        start = integer(s['start_ns'], prior_end+1)
        sample = integer(s['at_ns'], start)
        prior_end = integer(s['end_ns'], sample, t)
        require(sample-prior <= GAP_NS, 'sample coverage')
        prior = sample
        peaks.append(peak(s['bytes']))
        combined.append(s['bytes'][-1])
    require(t-prior <= GAP_NS, 'exit coverage')
    exact(data['peak_process_bytes'], max(peaks))
    integer(data['peak_mlx_bytes'], 1, LIMIT-1)
    return dict(samples=len(samples), sampled_peak_bytes=max(peaks), mlx_peak_bytes=data['peak_mlx_bytes'],
                last_lag_ns=t-prior, max_combined_bytes=max(combined))


def pressure(p):
    checkpoints = ('survey', 'before_stamp', 'after_stamp', 'last', 'before_postflight', 'after_postflight')
    names = ('Pages wired down', 'Pages free', 'Pages occupied by compressor', 'File-backed pages')
    exact(sorted(p), sorted(checkpoints))
    for point in checkpoints:
        exact(sorted(p[point]), sorted(names))
        for low, high in p[point].values():
            integer(high, integer(low))
    return {key: [(p['last'][key][i] - p['survey'][key][1-i]) * 16384 for i in (0, 1)] for key in names}


def replay(d):
    exact(sorted(d), sorted('builds scope admission initial_limit_bytes selected_limit_bytes result '
                            'endpoint model_memory pages_16k fallback closure'.split()))
    check_entry(d)
    meters = replay_memory(d['model_memory'], d['endpoint'])
    fb = d['fallback']
    exact(fb, dict(cpu_idle_pct=[100, 96], gpu_busy_pct=99, reasons=['gpu_busy'],
                   swap_delta=[0, 0], observed_rows=0, launched=False))
    require(fb['gpu_busy_pct'] > 15, 'no refusal')
    exact(d['closure'], dict(wrapper=1, supervisor=1, independent_code=2, spent=1, status='incomplete',
                            latency_claim=False, release_qualified=False, stock_acceptance=False))
    return dict(decision='hold_fallback_gpu', verified=1, planned=2, complete=False, latency_claim=False,
                memory=meters, last_minus_survey_bytes=pressure(d['pages_16k']))


if __name__ == '__main__':
    print(json.dumps(replay(evidence()), indent=2, sort_keys=True))
