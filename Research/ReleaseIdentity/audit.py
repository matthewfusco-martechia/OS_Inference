"""Read-only K32 inventory. No default scan, command, lock or release authority."""
import ast
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
EVIDENCE = DEV / "Review/docs/prefill/project-cycle2/evidence"
HOST = '41ea04384df23736cdc7bf095398f63fc126f3bd8a8b4dd1d3c8bf0ffa2889ef'
BUILD = 'dcf2d06a5a8c6a1ed678de566548edba888797609ff1d6f83db1c9064d9d3f40'
K32 = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
PROJECT = "44c618b627e7d9c1dfda161a2c3c0a5664e24c44d5123be9792031c674730bbe"
STAGE = "624dcb3310d463ec522ef4bbfd2d99c6d740aebe5cc613cc7b0c10e2e0c3b401"
REVIEW = "ad8ccdd83e2387471cae131f0a94bb7b5a8a062aeefef216f35344969332e9f9"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def source(path, digest):
    need(path.resolve(strict=True) == path, 'source alias')
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest, 'source drift')
    return raw


# Only the pinned pure selectors and inventory checks. Never import the host,
# which would load the historical plan, prompt anchors and checkpoint metadata.
def selectors():
    tree = ast.parse(source(DEV/'Research/MixedProbeHost/host.py', HOST))
    constants = {'DEPS','MODULES','HEADERS','BUNDLES','PACKAGE','RELEASE'}
    functions = {'require','valid','encode','pin','sha','clean','stamp','tree',
                 'dependency_paths','validate_inventory'}
    tree.body = [n for n in tree.body if
                 (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in constants)
                 or (isinstance(n, ast.FunctionDef) and n.name in functions)]
    need(len(tree.body) == len(constants)+len(functions), 'provider shape')
    env = dict(json=json, os=os, stat=stat, re=re, Path=Path, sha256=sha256)
    exec(compile(tree, 'pinned-selectors', 'exec'), env)
    return env


H = selectors()
pin, clean, stamp = H['pin'], H['clean'], H['stamp']
SHELL = source(DEV/'Review/Research/ProjectG32Host/build.sh', BUILD).decode()
(deps,) = re.findall(r'^deps=\(([^)]+)\)', SHELL, re.M)
need(deps.split() == H['DEPS'] and len(set(H['DEPS'])) == 20, 'link order')
NAMES = tuple(name+'.o' for name in H['DEPS'])
rows = json.loads(source(DEV/'Apps/BaselineBench/Package.resolved', H['PACKAGE']))['pins']
REVISIONS = {x['identity']:x['state']['revision'] for x in rows}
need(len(rows) == len(REVISIONS) == 12 and
     all(re.fullmatch('[0-9a-f]{40}', v) for v in REVISIONS.values()), 'revision set')


def _hash(f):
    h = sha256()
    while block := f.read(1 << 20):
        h.update(block)
    return h.hexdigest()


def _scan(root, expected):
    # Rebind OBJECTS locally, never alter provider globals shared between scans.
    local = selectors()
    local['OBJECTS'] = dict(ordered_objects())
    def collect():
        need(root.resolve(strict=True) == root, 'wrong root')
        lib = root/'Build/Products/Release'
        need({p.name for p in lib.glob('*.bundle')} == set(H['BUNDLES']), 'bundle set')
        return local['dependency_paths'](root)

    files = collect()
    need(len(files) == 77, 'inventory count')
    before = {k:stamp(clean(p).lstat()) for k,p in files.items()}
    with ExitStack() as stack:
        opened = {}
        for k,p in files.items():
            fd = os.open(clean(p), os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW|os.O_CLOEXEC)
            opened[k] = stack.enter_context(os.fdopen(fd, 'rb'))
            need(stamp(os.fstat(fd)) == before[k], 'changed before hashing')
        hashes = {k:_hash(f) for k,f in opened.items()}
        need(files == collect(), 'inventory changed')
        for k,f in opened.items():
            need(stamp(os.fstat(f.fileno())) == before[k] == stamp(clean(files[k]).lstat()),
                 'changed during hashing')
    doc = dict(schema=1,role='project-release-k32',package=H['PACKAGE'],files=hashes)
    need(pin(doc) == expected, 'Release digest')
    local['validate_inventory'](doc, expected)
    pairs = [(key, hashes['objects/'+key]) for key in NAMES]
    need(pairs == ordered_objects(), 'crossed release')
    return dict(inventory=expected, identity=pin(before),
                ordered=pin(list(local['OBJECTS'].items())), launch_allowed=False)


def ordered_objects():
    plan = json.loads(source(EVIDENCE/'k32-02/data/plan.json', K32))
    pairs = list(zip(NAMES, plan['objects'], strict=True))
    need(pin(dict(stage=plan['stage']['k32'], objects=dict(pairs))) ==
         plan['build_inputs']['k32'], 'K32 build order')
    return pairs


def inspect_kit(root):
    """Optional read-only check of a caller-supplied Xcode root. No automatic discovery."""
    return _scan(Path(root), H['RELEASE'])


def confirm(pairs, revisions, summary):
    require_pairs = ordered_objects()
    project = json.loads(source(EVIDENCE/'fit-8192-01/data/plan.json', PROJECT))['build']['release']
    need(type(pairs) is list and pairs == require_pairs, 'ordered objects')
    need(set(project) == set(NAMES), 'object names')
    different = sum(v != project[k] for k, v in require_pairs)
    need(different == 19, 'incorrect negative control')
    need(type(revisions) is dict and revisions == REVISIONS, 'checkout revisions')
    raw = source(DEV/'Research/FitTransfer/stage.py', STAGE)
    source(DEV/'Research/FitTransfer/review.py', REVIEW)
    assignments = [x.value for x in ast.parse(raw).body if isinstance(x, ast.Assign)
                   and isinstance(x.targets[0], ast.Name) and x.targets[0].id == 'STAGE']
    stage = ast.literal_eval(assignments[0]) if len(assignments) == 1 else None
    expected = dict(schema=1, role='project-release-k32', release=H['RELEASE'],
                    ordered=pin(pairs), revisions=pin(REVISIONS), stage=stage,
                    inventory_files=77, packages=12, objects=20, mismatched_alternatives=different,
                    same_root_check='wrong object owner', same_root_exit=1,
                    verified_shared_owners=12, separate_audit_exit=0,
                    collector_source_agrees=True, tool_metadata_agrees=True,
                    forced_completed=0, natural_completed=0, tokenizer_verified=False,
                    current_binary_verified=False, launch_allowed=False)
    need(type(summary) is dict and pin(summary) == pin(expected), 'observed scope')
    return dict(matched_objects=20, different_project_objects=different, declared_revisions=12,
                inventory_files=77, order_verified=True, physical_inventory_rechecked=False,
                launch_allowed=False)


if __name__ == '__main__':
    summary = json.loads((HERE/'observed.json').read_bytes())
    print(confirm(ordered_objects(), REVISIONS, summary))
