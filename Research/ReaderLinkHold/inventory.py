"""Empty link-only scratch. Read-only, with independent reopen and no compiler API."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

ROLES = ('untouched', 'sham', 'cap')
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def identity(s):
    return [s.st_dev, s.st_ino, s.st_uid, s.st_gid, s.st_mode]


def stamp(s):
    return identity(s) + [s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def private(s):
    need(s.st_uid == os.geteuid() and s.st_mode == (stat.S_IFDIR | 0o700), 'private directory')


@contextmanager
def opened(trial):
    path = Path(trial)
    need(path.anchor == '/' and path.name and '..' not in path.parts and
         str(path) == str(trial), 'physical absolute trial required')
    fd = os.open('/', DIR)
    try:
        for part in path.parts[1:]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        private(os.fstat(fd))
        yield fd
    finally:
        os.close(fd)


def observe(trial, completed):
    need(type(completed) is int and 0 <= completed <= 3, 'position')
    seen = set()

    @contextmanager
    def item(parent, name):
        def named():
            return os.stat(name, dir_fd=parent, follow_symlinks=False)
        s = named()
        private(s)
        key = (s.st_dev, s.st_ino)
        need(s.st_dev == dev and key not in seen, 'device or alias')
        seen.add(key)
        fd = os.open(name, DIR, dir_fd=parent)
        try:
            need(stamp(os.fstat(fd)) == stamp(s), 'opened identity')
            yield fd, s
            need(stamp(os.fstat(fd)) == stamp(s) == stamp(named()), 'changed while open')
        finally:
            os.close(fd)

    roles = {}
    with opened(trial) as base:
        t = os.fstat(base)
        dev = t.st_dev
        seen.add((dev, t.st_ino))
        need([x for x in os.listdir(base) if x.casefold() == 'tmp'] == ['tmp'], 'tmp spelling')
        with item(base, 'tmp') as (root, tmp):
            need(sorted(os.listdir(root)) == sorted(ROLES), 'unexpected role set')
            for role in ROLES:
                with item(root, role) as (fd, s):
                    need(os.listdir(fd) == [], 'nonempty link scratch')
                    fields = stamp(s)
                    roles[role] = dict(base=digest(fields[:-2]), seal=digest(fields), marker=False)
            need(sorted(os.listdir(root)) == sorted(ROLES), 'role list changed')
            rootseal = digest(['link-scratch233', str(trial), identity(t), stamp(tmp)])
        need(identity(os.fstat(base)) == identity(t), 'trial drift')
    return dict(version=233, completed=completed, root=rootseal, roles=roles)


def valid(row):
    def pin(s):
        return type(s) is str and re.fullmatch('[0-9a-f]{64}', s)
    need(type(row) is dict and set(row) == {'version','completed','root','roles'}
         and type(row['version']) is int and row['version'] == 233 and pin(row['root'])
         and type(row['completed']) is int and 0 <= row['completed'] <= 3
         and type(row['roles']) is dict and set(row['roles']) == set(ROLES), 'snapshot')
    for role in ROLES:
        x = row['roles'][role]
        need(type(x) is dict and set(x) == {'base','seal','marker'} and
             pin(x['base']) and pin(x['seal']) and x['marker'] is False, 'role')
    for key in ('base','seal'):
        need(len({x[key] for x in row['roles'].values()}) == 3, 'alias')


def transition(before, after):
    valid(before)
    valid(after)
    i, j = before['completed'], after['completed']
    need(j in (i, i+1) and before['root'] == after['root'], 'step or root drift')
    for k, role in enumerate(ROLES):
        a, b = before['roles'][role], after['roles'][role]
        need(a['base'] == b['base'] and (i <= k < j or a == b), 'role drift')


def snapshot(trial, completed, previous=None):
    need(previous is not None or completed == 0, 'missing preseal')
    current = observe(trial, completed)
    valid(current)
    if previous is not None:
        transition(previous, current)
    need(observe(trial, completed) == current, 'independent reopen')
    return current


def _review(trial, history, order):
    need(type(history) is list and len(history) == len(order), 'history')
    for i, row in enumerate(history):
        valid(row)
        need(row['completed'] == order[i], 'order')
        if i:
            transition(history[i-1], row)
    return snapshot(trial, 3, history[-1])


def review(trial, history):
    """191-compatible review of the four distinct positions."""
    return _review(trial, history, (0, 1, 2, 3))


def review_links(trial, history):
    """214 before/after sequence of six scratch rows, including unchanged rechecks."""
    return _review(trial, history, (0, 1, 1, 2, 2, 3))
