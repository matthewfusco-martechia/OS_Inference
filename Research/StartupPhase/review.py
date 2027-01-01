"""Check the public observation summary. These checks cannot submit a worker."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

HERE = Path(__file__).resolve().parent
PHASES = runpy.run_path(str(HERE / 'adapter.py'))['statuses']()
DATA = '22bf0cde5e6787b4f6d8a4784bff78666adee4f02d88708e23522b75c6ae7afa'
EARLIER = '49f4d154ecce6935c164a04d5ea4202bea58e0e84315a24c3674286f79d0d95e'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, 'different record')
    return json.loads(raw)


def check(before, build, worker):
    require([row['step'] for row in before] == [289, 290, 294, 295]
            and [row['worker_exit'] for row in before if row['worker']] == [2, 24],
            'missing previous refusal')
    require(build['step'] == 300 and worker['step'] == 301 and
            build['worker'] is False and worker['worker'] is True and
            build['outcome'] == 'build' and build['commands'] == 2 and
            build['compiler_exits'] == [0, 0] and
            build['supervisor'] == build['wrapper'] == 0, 'wrong build')
    require(build['source_sha256'] == '425eaa628f8adb2be9e3d74ce90e1fdc3e2244c1964ebc4576229b0ea9b60f48' and
            build['product_sha256'] == worker['product_sha256'] == '29d2eb58cc396a2d35f45ec3728b6c8c0e76cd538c61537ce5e2d5192b692d6e' and
            build['product_sha256'] not in {r['product_sha256'] for r in before},
            'unrelated program')
    pair = (build, worker)
    for row in pair:
        require(row['processor'] == 'M5 Pro' and row['ac'] is True and row['guards'] >= 6
                and row['swap_delta'] == [0, 0] and min(row['cpu_idle_percent']) >= 65
                and max(row['gpu_busy_percent']) <= 15, 'conditions')
        require(row['model'] is row['real_score'] is row['timing_credit'] is False,
                'unsupported promotion')
    require(worker['commands'] == 1 and worker['no_group'] is True
            and worker['stdout_bytes'] == worker['stderr_bytes'] == 0
            and 0 < worker['launch_to_wait_ns'] <= 5_000_000_000, 'worker wait')
    status = worker['worker_exit']
    require(type(status) is int and status in PHASES and status == 216
            and worker['supervisor'] == worker['wrapper'] == 1
            and worker['outcome'] == 'refusal', 'different outcome')
    require(PHASES[status] == 'nonempty at application constructor', 'reason')
    return PHASES[status]


def observed():
    old = load(HERE.parent / 'CancellationTrace' / 'observed.json', EARLIER)
    build, worker = load(HERE / 'observed.json', DATA)
    return old, build, worker


if __name__ == '__main__':
    print(check(*observed()))
