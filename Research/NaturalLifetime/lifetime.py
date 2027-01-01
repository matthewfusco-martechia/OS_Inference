"""Offline synthetic ordering only. No admission, transport, execution or scoring."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / 'NaturalReceiver'
path = PUBLIC / 'commit.py'
if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != '81b632d38bbdef3211a5f96a52cb6c7175e4b784b92cea2c12d1748b5cd96d53':
    raise ValueError('commit drift')
C = runpy.run_path(str(path))
need, sha = C['need'], C['sha']
sample = C['pinned']('test_receiver.py', '2ef244313c99c0e7315c38d0c1903eb7fe0f02866b31263d0f72b674a1d676d4')['fixture']
BUILD = sha(b'synthetic natural build')
ORIGIN = C['origin'](sample(0), BUILD)


def anchors(data, history):
    prior = data['build']
    for i, packet in enumerate(data['packets']):
        tail = sha(history[2*i+1])
        yield C['encode'](dict(origin=ORIGIN, position=i, outer=sha(packet[0]), previous=prior, tail=tail))
        prior = tail


def custody(folder, data, history):
    """Read the complete durable prefix independently of a callback's return value."""
    fd = C['J']['_dir'](folder / 'tails')
    try:
        expected = tuple(anchors(data, history))
        need(set(os.listdir(fd)) == {str(i) for i in range(len(expected))}, 'tail coverage')
        for i, value in enumerate(expected):
            need(C['J']['_read'](fd, str(i)) == value, 'tail substitution')
    finally:
        os.close(fd)


def exercise(folder, count, claim, measure, finish, primary, acknowledge):
    """Single non-resumable owner. All callbacks are test doubles."""
    need(folder.parent == HERE and folder.resolve(strict=True) == folder, 'fixture folder')
    need(type(count) is int and 1 <= count <= 21, 'count')
    prior = sample(0)
    with C['J']['Journal'].create(folder / 'journal', ORIGIN) as journal:
        for i in range(count):
            closed = C['history'](prior, BUILD, journal.origin)
            need(len(closed) == 2*i and journal.read() == closed, 'continuity')
            custody(folder, prior, closed)
            marker, nonce = claim(i)
            custody(folder, prior, closed)
            need(all(nonce != prior['files'][f'{j:02}.challenge'] for j in range(i)), 'reused')
            raw = C['precommit'](i, prior['receiver_tail'], marker, nonce, prior)
            pending = closed + (raw,)
            need(journal.append_once(closed, raw) == sha(raw) and journal.read() == pending, 'unconfirmed')
            inner = measure(i, sha(raw))
            need(type(inner) is tuple and len(inner) == 3 and all(type(b) is bytes for b in inner), 'inner')
            outer, received = finish(i, inner)
            need(type(outer) is bytes, 'outer')
            observed = deepcopy(received)
            need(observed['packets'][-1] == (outer, marker, *inner), 'crossed exit')
            evidence = deepcopy(observed)
            need(primary(i, evidence) is True, 'primary refusal')
            need(observed == evidence == received, 'primary changed')
            completed = C['history'](observed, BUILD, journal.origin)
            need(len(completed) == len(pending)+1 and completed[:-1] == pending, 'crossed delivery')
            record = completed[-1]
            need(journal.append_once(pending, record) == sha(record) and journal.read() == completed, 'unclosed')
            anchor = C['encode'](dict(origin=journal.origin, position=i, outer=sha(outer),
                                      previous=prior['receiver_tail'], tail=sha(record)))
            ack = acknowledge(i, anchor)
            need(type(ack) is bytes and ack == anchor and journal.read() == completed, 'tail ack')
            custody(folder, observed, completed)
            need(observed == received == evidence, 'changed during acknowledgement')
            prior = observed
    return dict(observations=count, launch_allowed=False, credit=False)
