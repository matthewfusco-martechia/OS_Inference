"""In-memory source projection. No issuance, build, discovery or execution of products."""
from hashlib import sha256
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
STAGE = 'cfaedcd67c43904d4d5c7ae9dd91209e3817acd7b90976dc6f95dea177d39263'
BASE = 'ea6a7797978e12a9177d77a13d1512af57a7c95dd9ac1297bf8e9c19bc104db0'
TEMPLATE = 'a99c3feb4f2da678fa7a00c6763ccfed4770900c2be8c181c88afb3fafac5d2b'


def need(ok):
    if not ok:
        raise ValueError('fixture287 drift')


def pinned(path, digest):
    need(path.resolve(strict=True) == path and path.stat().st_nlink == 1)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest)
    return raw


def baseline():
    path = HERE / 'stage.py'
    ns = {'__file__': str(path)}
    exec(compile(pinned(path, STAGE), str(path), 'exec'), ns)
    out = ns['materials']()
    need(ns['verify'](out)['sha256'] == BASE)
    return out


def pathcheck(value):
    need(type(value) is str and value.startswith('/') and 1 < len(value) < 1024)
    for component in value[1:].split('/'):
        need(component not in ('.', '..') and component.strip() == component
             and re.fullmatch(r'[a-zA-Z0-9_+ .-]{1,255}', component))


def edits(executable, seal, environment):
    for p in executable, seal:
        pathcheck(p)
        need(p.count('/') >= 3)
    a, b = (p.rsplit('/', 1)[0].lower() + '/' for p in (executable, seal))
    need(not a.startswith(b) and not b.startswith(a))
    need(type(environment) is tuple)
    seen = set()
    for item in environment:
        need(type(item) is str and len(item) <= 2048)
        key, sep, value = item.partition('=')
        need(sep and key not in seen)
        seen.add(key)
        if key in ('LANG', 'LC_ALL'):
            need(value in ('C', 'en_US.UTF-8'))
        else:
            need(key in ('PATH', 'HOME', 'TMPDIR'))
            for p in (value.split(':') if key == 'PATH' else [value]):
                pathcheck(p)
    block = pinned(HERE / 'seal.c.in', TEMPLATE).rstrip()
    for token, value in ((b'@APP@', executable), (b'@SEAL@', seal),
                         (b'@ENV@', ''.join('"' + s + '",' for s in environment))):
        need(block.count(token) == 1)
        block = block.replace(token, value.encode('ascii'))
    return ((b'static int trusted_seal(struct seal269 *seal) { (void)seal; return 0; }', block, 1),
            (b'!identity(&product)', b'!sealed287(&product)', 4),
            (b'return vetoed && drain==0', b'return sealed287(&product) && vetoed && drain==0', 1))


def transform(raw, patches):
    for old, new, count in patches:
        need(raw.count(old) == count and new not in raw)
        raw = raw.replace(old, new)
    return raw


def materials(executable, seal, environment=()):
    patches = edits(executable, seal, environment)
    out = baseline()
    raw = out['Bridge.c']
    out['Bridge.c'] = transform(raw, patches)
    need(transform(out['Bridge.c'], ((b, a, n) for a, b, n in reversed(patches))) == raw)
    return out


def verify(files, executable, seal, environment=()):
    need(type(files) is dict and all(type(x) is bytes for x in files.values())
         and files == materials(executable, seal, environment))
    pins = {k: sha256(v).hexdigest() for k, v in files.items()}
    return dict(sha256=sha256(json.dumps(pins, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                baseline=BASE, launch=False, authority=False, runtime_verified=False)
