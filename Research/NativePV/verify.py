"""Replay synthetic arithmetic and independently verify a supplied capture if available."""
from pathlib import Path
from hashlib import sha256
import json
import re
import runpy

HERE = Path(__file__).resolve().parent
RECORD = 'efe6b85d950d4ec3dd4767e4140d9429e97e6dee8bfcce61c0d92a8512ad5495'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def load(p, identity):
    need(p.resolve(strict=True) == p and digest(p.read_bytes()) == identity, "pinned module")
    return runpy.run_path(str(p))


F = load(HERE.parent / 'AttentionFragments/aggregate.py', '338483d51d8cd3a37c078066d51ca1b210d43e672a9fbf06bfa758f99ba862a7')
A = load(HERE / 'align.py', '924bc2e7450250c6816250ec9eba2bffe53227acf60dab9c87c8f159a79d6be3')
R = load(HERE / 'route.py', '73d58a807a086b48ded3d8dd2f68d45626ad9533d8d2ba8a905c7bf70975154e')


def recorded():
    payload = (HERE / 'observed.json').read_bytes()
    need(digest(payload) == RECORD, 'ledger')
    return json.loads(payload)


def verify(row):
    """Verify the published record against frozen sources and two independent oracles."""
    need(F['equal'](row, recorded()), 'record drift')
    F['validate_guards'](row)
    need(all(x is False for x in row['scope'].values()), 'scope')
    build = row['build']
    need(build['commands'] == 3 and build['guards'] >= 6 and
         all(re.fullmatch('[0-9a-f]{64}', build[k + '_sha256']) for k in ('host', 'library', 'air')), 'build')
    (old, _, strict), (data, ideal) = F['inputs']()
    host, native = A['material']()
    need(host == old and data == A['fixture']()[0], 'scaffold')
    need(row['source'] == dict(host=digest(host), metal=digest(native), metal_base=digest(strict),
         input=digest(data), layout=digest(A['wire']()), tail=digest((HERE / 'pv.metal.in').read_bytes())), 'sources')
    need(R['validate'](R['capture']()) == (192, 448, 448), 'physical coordinates')
    checks = A['replay']()
    need(row['output_bytes'] == len(ideal) and checks['qk_rescored'] is False, 'format')
    exact = row['output_sha256'] == digest(ideal)
    if exact:
        need(F['compare'](row, ideal), 'exact')
    else:
        need(row['decision'] == 'reject_timing' and sum(row['counts'].values()) > 0, 'rejection')
    return dict(decision=row['decision'], exact=exact, fixture_replay=True,
                physical_reexecution=False, timing=False, service=False)


def compare_capture(raw, *, stimulus, binary, metallib):
    """Offline only. Check byte identities. Hardware admission is verified separately."""
    row = recorded()
    verify(row)
    need(type(stimulus) is bytes and stimulus == F['inputs']()[1][0], 'input drift')
    for key, payload in (('host', binary), ('library', metallib)):
        need(type(payload) is bytes and digest(payload) == row['build'][key + '_sha256'], 'product drift')
    return F['compare'](row, raw)


if __name__ == '__main__':
    print(json.dumps(verify(recorded()), sort_keys=True))
