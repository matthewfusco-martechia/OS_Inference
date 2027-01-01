"""Source only. No build, device detection, writes or live selection."""
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / 'Sources' / 'OscillaEngine'
PINS = {
    'Engine.cpp': 'ba5c704a0ee8b7e18df2dcaa145cadac7cba6dcd98a3c18013179dcea482ed4e',
    'Backend.hpp': 'a59c5028acbd22c46c070994728cc91d318f9dbc4e80a3390a69705cbee658ab',
    'include/OscillaEngine.h': '87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17',
    'include/OscillaProjectBudget.h': 'd3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98',
    'Metal/MetalBackend.mm': 'ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16',
    'ProjectPrefix.cpp': '915c9cbfadf26b3796e2eb12cbc0172e5b3239007b43a2e4a5428d2ff80ca536',
}
TESTS = {
    'tests/project/ProjectPrefixTests.cpp': '361af78d651ab86a4f0c71c91f3b3106687ab73f6c3ed1ef6ac59ec146641146',
    'tests/project/CombinedResumeTests.cpp': 'daf0285ffab9d3aa1b1f4032569473b6f2d3dbffa98be507531165311789b768',
    'Research/ProjectSession/ArchiveIO.h': '68f2556b835ff485dd1ac32af7ecd7b9eabbe9ef575ae35ed3214d1565a929a2',
}
OPEN = b'OscModel *osc_open(const char *directory, const char *kernels) {\n'
METAL = b'std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *source);\n'
DELTA = {
    'Backend.hpp': [(METAL, METAL + b'''
// Trusted internal call only. The session owns one result and keeps its
// checkpoint alive through backend destruction. No factory is retained.
using BackendFactory = decltype(&makeMetal);
OscModel *openWithFactory(const char *directory, const char *kernels, BackendFactory factory);
''')],
    'Engine.cpp': [(OPEN, OPEN + b'''    return oscilla::openWithFactory(directory, kernels, &oscilla::makeMetal);
}

OscModel *oscilla::openWithFactory(const char *directory, const char *kernels, BackendFactory factory) {
'''), (b'''        m->gpu = makeMetal(m->weights, kernels);
''', b'''        require(factory != nullptr, "Missing backend factory");
        m->gpu = factory(m->weights, kernels);
        require(m->gpu != nullptr, "Missing backend instance");
''')],
}

def digest(b):
    return sha256(b).hexdigest()

def checked(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError(str(path))
    data = path.read_bytes()
    if digest(data) != pin:
        raise ValueError('source drift ' + path.name)
    return data

def original():
    for name, pin in TESTS.items():
        checked(ROOT / name, pin)
    return {name: checked(CORE / name, pin) for name, pin in PINS.items()}

def transform(parts, undo=False):
    if set(parts) != set(PINS):
        raise ValueError('source set')
    out = dict(parts)
    for name, steps in DELTA.items():
        for a, b in (reversed(steps) if undo else steps):
            before, after = (b, a) if undo else (a, b)
            if out[name].count(before) != 1:
                raise ValueError('anchor ' + name)
            out[name] = out[name].replace(before, after)
    base = out if undo else parts
    if {n: digest(b) for n, b in base.items()} != PINS:
        raise ValueError('base conflict')
    return out

def render():
    base = original()
    result = transform(base)
    if transform(result, True) != base:
        raise ValueError('inverse')
    return {name: result[name] for name in ('Backend.hpp', 'Engine.cpp', 'ProjectPrefix.cpp')}
