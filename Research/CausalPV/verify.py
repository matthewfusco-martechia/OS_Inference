"""Reproduce the exact fixture offline and verify the aggregate or a supplied capture."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
PIN = '3ef35dfd0e18d000855f66e355833073c03f014977726e0873f888ab01fad605'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def load(path, pin):
    need(path.resolve(strict=True) == path and digest(path.read_bytes()) == pin, path.name)
    return runpy.run_path(str(path))


def recorded():
    raw = (HERE/'observed.json').read_bytes()
    need(digest(raw) == PIN, 'ledger')
    return json.loads(raw)


audit = load(HERE.parent/'AttentionFragments/aggregate.py', '338483d51d8cd3a37c078066d51ca1b210d43e672a9fbf06bfa758f99ba862a7')
render = load(HERE/'witness.py', 'c54c1961079bd7ed5ddd10483ff5cdbf0f115f96517c269c7d77b3b7e32e6de9')
measure = load(HERE/'measure.py', '559dc8145435fb75b7342c74cb0b5d7d9505128f42f57d8f6e275d329efeb5d7')
oracle = measure['oracle']()


def check(row):
    need(audit['equal'](row, recorded()), 'summary drift')
    audit['validate_guards'](row)
    need(not any(row['scope'].values()), 'scope')
    host, shader = render['material']()
    need(row['source'] == dict(host=digest(host), plain=digest(render['plain']()),
         shader=digest(shader), input=digest(render['fixture']()), ideal=oracle['GOLD_SHA']), 'source')
    b = row['build']
    need(b['commands'] == 3 and b['guards'] >= 6, 'compile')
    score = row['score']
    measured = score['stages']
    need(score['timing'] is score['model'] is score['mlx'] is False, 'scoring')
    need(sum(v['words'] for v in measured.values()) == score['total_words'] == 44302336, 'volume')
    need(measured['service']['words'] == measured['instrumented']['words'] == 20971520, 'contexts')
    need(all(type(v) is int and v >= 0 for stage in measured.values()
             for k,v in stage.items() if k != 'first'), 'counters')
    for stage in measured.values():
        need(stage['different'] <= stage['words'] and
             (stage['different'] == 0) == (stage['first'] is None), 'first discrepancy')
    exact = score['output'] == oracle['GOLD_SHA']
    need((sum(v['different'] for v in measured.values()) == 0) == exact == score['exact'], 'decision')
    need(row['decision'] == ('pass_synthetic_only' if exact else 'reject_exact'), 'disposition')
    reference = b''.join(oracle['reference']())
    need(digest(reference) == row['source']['ideal'], 'reference')
    if exact:
        need(audit['equal'](measure['inspect'](oracle['fixture'](), reference), score), 'replay')
    return dict(exact=exact, paired=score['paired'], decision=row['decision'], regenerated=True,
                physical_reexecution=False, service=False, timing=False)


def replay(data, raw, *, binary, library):
    """Requires separately authenticated private files. No physical action."""
    row = recorded()
    check(row)
    need(type(binary) is bytes and type(library) is bytes and
         digest(binary) == row['build']['host_sha256'] and
         digest(library) == row['build']['library_sha256'], 'binary or library')
    need(data == render['fixture'](), 'stimulus')
    result = measure['inspect'](data, raw)
    need(audit['equal'](result, row['score']), 'capture')
    return row['decision']


if __name__ == '__main__':
    print(json.dumps(check(recorded()), sort_keys=True))
