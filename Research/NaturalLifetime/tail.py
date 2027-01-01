"""Synthetic positions, independent readback, offline restoration only."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
EVENTS = HERE.parent / 'NaturalEvents'


def pinned(path, digest):
    if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('source drift')
    return runpy.run_path(str(path))


L = pinned(HERE/'lifetime.py', 'd686338ab90d19dcc74565f1f9bdbcc77707178b81a5afcd8f4de65e38e37184')
check = pinned(EVENTS/'check.py', 'e6916edef04bdbbfa9edeffbe165c9d0d1889161725f34d725747d2689b14ff5')['check']
Cases = pinned(EVENTS/'test_events.py', 'b3937f1d9748f9383755ace8f04929991d13079c5c10ca389e8081ce77751d7c')['Cases']
C, sha, need = L['C'], L['sha'], L['need']
enc, J = C['encode'], C['J']


def fixture(n, bad_exit=False):
    """Re-link the public synthetic packet to its actual 28/30 event log."""
    data = L['sample'](n)
    loads = []
    previous = data['build']
    for i, (outer, marker, _, _, stdout) in enumerate(data['packets']):
        test = Cases()
        test.setUp()
        loads.append(test.raw)
        terminal = sha(outer)
        test.log[18].update(raw_sha256=sha(stdout), raw_bytes=len(stdout), terminated=stdout.endswith(b'\n'))
        test.log[23]['stdout'] = sha(stdout)
        test.log[-1]['terminal'] = terminal
        if bad_exit and i == n-1:
            test.log[17]['exit'] = 1
        if i:
            test.log[17:17] = test.log[2:4]
        receipt = enc(dict(trace=test.trace, terminal=terminal))
        log = b''.join(map(enc, test.log))
        data['packets'][i] = (outer, marker, receipt, log, stdout)
        files = data['files']
        key = f'{i:02}.'
        pin = sha(C['precommit'](i, previous, marker, files[key+'challenge'], data))
        data['commitments'][i] = pin
        frame = files[key+'frame']
        files[key+'frame'] = frame[:8] + bytes.fromhex(pin) + frame[40:]
        link = json.loads(files[key+'delivery'])
        link.update(precommit=pin, frame=sha(files[key+'frame']), telemetry=sha(log), receipt=sha(receipt))
        files[key+'delivery'] = enc(link)
        previous = sha(files[key+'delivery'])
    data['receiver_tail'] = previous
    return data, tuple(loads)


def replay(data, loads):
    history = C['history'](data, L['BUILD'], L['ORIGIN'])
    need(len(loads) == len(data['packets']), 'load coverage')
    for (outer, _, receipt, log, stdout), raw in zip(data['packets'], loads):
        record = json.loads(receipt)
        need(record['terminal'] == sha(outer), 'synthetic terminal')
        check([json.loads(line) for line in log.splitlines()], record['trace'], stdout,
              record['terminal'], load_bytes=raw, control_key='control52')
    return history


custody = L['custody']


def restore(folder, retained, expected_count):
    """Independent expected position count. An even journal alone never suffices."""
    need(folder.parent == HERE and folder.resolve(strict=True) == folder, 'private fixture')
    data, loads = retained
    need(type(expected_count) is int and 1 <= expected_count <= 21
         and len(data['packets']) == expected_count, 'expected prefix')
    history = replay(data, loads)
    custody(folder, data, history)
    with J['Journal'](folder/'journal', L['ORIGIN'], history) as handle:
        need(handle.read() == history, 'history')
    return dict(checked=expected_count, launch_allowed=False, credit=False)


class Example:
    def __init__(self, folder):
        need(folder.parent == HERE and folder.resolve(strict=True) == folder, 'private fixture')
        self.folder = folder
        (folder/'tails').mkdir(mode=0o700)
        self.calls = []
        self.retained = fixture(0)

    def claim(self, i):
        self.calls.append(i)
        data, _ = fixture(i+1)
        return data['packets'][i][1], data['files'][f'{i:02}.challenge']

    def measure(self, i, pin):
        data, _ = fixture(i+1)
        need(pin == data['commitments'][i], 'pin')
        return data['packets'][i][2:]

    def finish(self, i, inner):
        data, _ = fixture(i+1)
        return data['packets'][i][0], data

    def primary(self, i, observed):
        expected, loads = fixture(i+1)
        replay(observed, loads)
        need(observed == expected, 'synthetic primary')
        self.retained = (expected, loads)
        return True

    def write(self, i, anchor):
        fd = os.open(self.folder/'tails', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            J['_append'](fd, str(i), anchor)
            return J['_read'](fd, str(i))
        finally:
            os.close(fd)

    def run(self, n=2):
        need(type(n) is int and 1 <= n <= 21, 'fixture scope')
        return L['exercise'](self.folder, n, self.claim, self.measure, self.finish, self.primary, self.write)
