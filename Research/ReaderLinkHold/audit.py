"""Replay the link hold. No access to binaries, a linker or a model."""
from pathlib import Path
from hashlib import sha256
import json


HERE = Path(__file__).resolve().parent
PIN = 'fa7a5397c8def93ae068d377ade70952894cbb834d197cc805fc901294150dde'
LOG = b"ld: warning: duplicate -rpath '/usr/lib/swift' ignored\n"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def equal(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True)


def record():
    b = (HERE / 'observed.json').read_bytes()
    need(sha256(b).hexdigest() == PIN, 'record pin')
    return json.loads(b)


def check(d):
    need(equal(d['schema'], 1) and d['device'] == 'M5 Pro 48 GiB' and
         d['mode'] == 'link-only' and d['roles'] == ['untouched', 'sham', 'cap'] and
         equal([d['frozen_objects'], d['ordered_release_objects']], [6, 20]), 'scope')
    s = d['survey']
    need(equal([s['readings'], s['charge_pct'], s['gpu_range'], s['swap_delta']],
               [88, 100, [0, 84], [8, 0]]) and s['steady_ns'] == 304990059417 and
         s['free_pct'] == 56 and s['wired_range'] == [214926, 215842], 'survey')
    need(len(d['admission']) == 4 and all(len(idle) == 2 and
         all(type(n) is int and 65 <= n <= 100 for n in idle) and type(gpu) is int and 0 <= gpu <= 15
         for idle, gpu in d['admission']) and equal(d['swap_change_on_job'], [0, 0]) and
         equal(d['guards'], 9), 'admission')
    x = d['result']
    need(equal(x['link_exits'], [0, None, None]) and
         equal(x['recorded_images'], ['bcff819f8eb8b67de77a4f901a381a7cbb98c20fcae992076bb1dc06d2adb3b2', None, None]) and
         x['image_bytes'] == 48200320 and x['diagnostic'] == sha256(LOG).hexdigest() and
         equal(x['rpath_count'], 1), 'link')
    need(d['prior_typecheck_marker'] is True and equal(x['empty_scratch'], [True]*3)
         and x['first_failure'] == 'temporary name', 'cause')
    need(equal([x[k] for k in ('supervisor', 'wrapper', 'rejection_replay_exit', 'acceptance')],
               [1, 1, 0, None]) and x['decision'] == 'reject_temporary_name', 'hold')
    inv = d['inspection']
    file_bytes, vm_bytes, first_zero = inv['data_segment']
    need(inv['observed_load_commands'] == 54 and equal(inv['source_version'], [42, 16, 0])
         and inv['legacy'] == 'unsupported command' and inv['independent'] == 'zero fill'
         and 0 < first_zero < file_bytes < vm_bytes and
         file_bytes-first_zero == inv['mapped_padding_bytes'] == 13000 and
         equal(inv['nonzero_padding_bytes'], 0), 'inspection')
    need(equal(d['claims'], dict.fromkeys(['startup', 'model', 'reuse', 'latency',
         'memory_reduction', 'throughput', 'promotion'], False)), 'claims')
    return dict(linked=1, unrun=2, accepted=0, link_only=True,
                first_failure=x['first_failure'], startup_eligible=False)


if __name__ == '__main__':
    print(json.dumps(check(record()), sort_keys=True))
