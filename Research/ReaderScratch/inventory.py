"""Read-only scratch inventory for a new three-role typecheck. No execution."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

ROLES = ('untouched', 'sham', 'cap')
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
MARK = '.keep-directory'
TEMP = re.compile(r'TemporaryDirectory\.[a-zA-Z0-9]{6}')


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def identity(s):
    return [s.st_dev, s.st_ino, s.st_uid, s.st_gid, s.st_mode]


def stamp(s):
    return identity(s) + [s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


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
        s = os.fstat(fd)
        need(s.st_uid == os.geteuid() and s.st_mode == stat.S_IFDIR | 0o700, 'trial')
        yield fd
    finally:
        os.close(fd)


def observe(trial, completed):
    need(type(completed) is int and 0 <= completed <= 3, 'position')
    seen = set()

    @contextmanager
    def item(parent, name, marker=False):
        def named():
            return os.stat(name, dir_fd=parent, follow_symlinks=False)
        s = named()
        key = (s.st_dev, s.st_ino)
        mode = (stat.S_IFREG | 0o600) if marker else (stat.S_IFDIR | 0o700)
        need(s.st_mode == mode and s.st_uid == os.geteuid() and
             s.st_dev == dev and key not in seen, 'type, owner, mode or alias')
        seen.add(key)
        if marker:
            need(s.st_size == 0 and s.st_nlink == 1, 'nonempty or linked marker')
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW if marker else DIR
        fd = os.open(name, flags, dir_fd=parent)
        try:
            need(stamp(os.fstat(fd)) == stamp(s), 'opened identity')
            if marker:
                need(os.read(fd, 1) == b'', 'marker payload')
            yield fd, s
            need(stamp(os.fstat(fd)) == stamp(s) == stamp(named()), 'changed while open')
        finally:
            os.close(fd)

    roles = {}
    with opened(trial) as base:
        t = os.fstat(base)
        dev = t.st_dev
        seen.add((dev, t.st_ino))
        need('tmp' in os.listdir(base), 'tmp spelling')
        with item(base, 'tmp') as (root, tmp):
            need(sorted(os.listdir(root)) == sorted(ROLES), 'unexpected role set')
            for i, role in enumerate(ROLES):
                with item(root, role) as (fd, s):
                    listing = os.listdir(fd)
                    records = [stamp(s)]
                    if i < completed:
                        need(len(listing) == 1 and TEMP.fullmatch(listing[0]), 'temporary name')
                        with item(fd, listing[0]) as (inner, folder):
                            need(os.listdir(inner) == [MARK], 'marker set')
                            with item(inner, MARK, True) as (_, marker):
                                records.extend([listing[0], stamp(folder), stamp(marker)])
                    else:
                        need(not listing, 'unclaimed output')
                    roles[role] = dict(base=digest(identity(s)), seal=digest(records),
                                       marker=i < completed)
            rootseal = digest(['scratch191', str(trial), identity(t), stamp(tmp)])
    return dict(version=191, completed=completed, root=rootseal, roles=roles)


def valid(row):
    def pin(s):
        return type(s) is str and re.fullmatch('[0-9a-f]{64}', s)
    need(type(row) is dict and set(row) == {'version','completed','root','roles'}
         and type(row['version']) is int and row['version'] == 191 and pin(row['root'])
         and type(row['completed']) is int and 0 <= row['completed'] <= 3
         and type(row['roles']) is dict and set(row['roles']) == set(ROLES), 'snapshot')
    for i, role in enumerate(ROLES):
        x = row['roles'][role]
        need(type(x) is dict and set(x) == {'base','seal','marker'} and
             pin(x['base']) and pin(x['seal']) and x['marker'] is (i < row['completed']), 'role')
    need(len({x['base'] for x in row['roles'].values()}) == 3, 'alias')


def transition(before, after):
    valid(before)
    valid(after)
    i, j = before['completed'], after['completed']
    need(j in (i, i+1) and before['root'] == after['root'], 'step or root drift')
    for k, role in enumerate(ROLES):
        a, b = before['roles'][role], after['roles'][role]
        need(a['base'] == b['base'] and
             ((a['seal'] != b['seal']) == (i <= k < j)), 'role drift')


def snapshot(trial, completed, previous=None):
    need(previous is not None or completed == 0, 'missing preseal')
    current = observe(trial, completed)
    valid(current)
    if previous is not None:
        transition(previous, current)
    need(observe(trial, completed) == current, 'independent reopen')
    return current


def review(trial, history):
    need(type(history) is list and len(history) == 4, 'history')
    for n, row in enumerate(history):
        valid(row)
        need(row['completed'] == n, 'order')
        if n:
            transition(history[n-1], row)
    return snapshot(trial, 3, history[-1])
