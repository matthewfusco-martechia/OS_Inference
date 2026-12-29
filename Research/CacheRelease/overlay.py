"""Disabled G64 32K head-stripe candidate. Everything renders in memory."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1] / 'Review'
BRIDGE = 'M5AttentionNext.swift'
HEADER = 'M5AttentionNextSource.swift'
BENCH = 'M5AttentionNextBench.swift'
REG = 'Research/RegisteredSources/'
TIMED = 'Research/ProjectTimedState/TimedState.swift.in'
CONTROL = 'docs/prefill/metal-core/holdout/plan.json'
SOURCE_ROOT = 'sourcets32/'
FOOTPRINT = 'bcc198534f689884f6be4a6fb5bd1cc58118eeea243701b2ec9a5e42216dbaed'
PARENT = '9506292961cfa33309902b34cd8a159d15817a0446f6c16a08f31978b11c28c6'
PINS = {
    REG + BRIDGE: '448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd',
    REG + HEADER: '7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040',
    'scripts/first_read/' + BENCH: '8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf',
    CONTROL: '0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82',
    TIMED: '954b923522d041e9b479628a37b0bd1bab5fcde05bf5eb1c4a665397a211942a',
    'Research/ProjectLaunchFootprint/stage.py': '73fa3583854dea0dd0d2f3b029be7b0074d7a884086fb1b3bbfa6924fc00a15b',
    'Research/ProjectLaunchFootprint/Footprint.swift.in': '05957a3d19a218ca167af521888c4fab73bbe40e45fab7980d06a444bb339b27',
    'Research/ProjectTimedState/stage.py': '7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d',
}
LOCAL = {
    'Arm.swift.in': 'd3fd46a2b5ea7ba79d1b1938a7e8184e5e661e2fb31c60bbf7d66fafc4134f5d',
    'Probe.swift.in': 'b6c3eb940672d29c05b88d3f9622b591817be8683be92ace180e3fb81e847844',
    'Stripe.swift.in': '406e2eced50895cefa401ef7a362550037b4e27077881088efc309e06b71a097',
}


def require(cond, why):
    if not cond:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def enc(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def inventory(files):
    return {k: digest(v) for k, v in files.items()}


def read(path, pin):
    require(path.is_file() and path.resolve() == path, 'missing or indirect source')
    raw = path.read_bytes()
    require(digest(raw) == pin, 'source drift')
    return raw.decode()


def sources():
    src = {k: read(REVIEW/k, p) for k, p in PINS.items()}
    src.update({k: read(HERE/k, p) for k, p in LOCAL.items()})
    plan = json.loads(src[CONTROL])['hashes']
    for name in (BRIDGE, HEADER):
        require(plan['sourcem5attnl/'+name] == PINS[REG+name], 'wrong original reader')
    return src


def replace(text, a, b, count=1):
    require(text.count(a) == count, 'changed anchor')
    return text.replace(a, b)


def between(text, a, b):
    require(text.count(a) == text.count(b) == 1 and text.index(a) < text.index(b), 'changed section')
    return text[text.index(a):text.index(b)]


def striped_header(text):
    # No changes to QK, PV, rescaling, mask, tile, remainder or storage type.
    suffix = '\n"""###\n}\n'
    name = '    static let resident = ###"""'
    require(text.endswith(suffix) and text.count(name) == 1, 'header')
    code = text.split(name)[1][:-len(suffix)]
    split = '#line 1 "M5AttentionNext.metal"'
    prefix, body = code.split(split)
    edits = [('1024', '256', 14), ('int(5120)', 'int(1280)', 3),
             ('tid.x * BQ * 40 + tid.y', 'tid.x * BQ * 10 + tid.y', 1)]
    changed = body
    for a, b, count in edits:
        changed = replace(changed, a, b, count)
    inverse = changed
    for a, b, count in reversed(edits):
        inverse = replace(inverse, b, a, count)
    require(inverse == body and body.count('::mma(') == 4, 'changed arithmetic')
    return text[:-2] + '    static let stripeResident = ###"""' + prefix + split + changed + suffix


def stripes(src):
    original = src[REG+BRIDGE]
    converter = between(original, '    private static let conversion =', '    private static func makeConverter')
    converter = replace(converter, 'let conversion =', 'let stripeExpansion =')
    converter = replace(converter, 'row * 64u + x', 'row * 16u + (x & 15u)')
    q = between(original, '        guard q.ndim == 4,', '              let dense = convert(')
    require(q.endswith(',\n'), 'query gate')
    guards = q[:-2]+' else { return nil }\n' + between(
        original, '        guard modes.contains(mode)', '        let end = start + m, shape')
    text = replace(src['Stripe.swift.in'], '    @CONVERTER@', converter.rstrip())
    return replace(text, '        @GUARDS@', guards.rstrip())


def operator():
    """Three MLX sources for a separate parity prerequisite. No process launcher."""
    src = sources()
    bench = src['scripts/first_read/'+BENCH]
    original = between(bench, '        // Validate all dense elements', '    static func main()')
    return {BRIDGE: (src[REG+BRIDGE]+stripes(src)).encode(),
            HEADER: striped_header(src[REG+HEADER]).encode(),
            BENCH: replace(bench, original, src['Probe.swift.in']+'\n').encode()}


CALL = """        if CacheRelease.shared.useStripe(mode, q, state, start) {
            let y = stripes(q, state, keys, values, start, scale)
            CacheRelease.shared.record(y != nil)
            if let y { return y }
        }
"""


def patch_host(src, timed):
    # Patch the existing module at exactly one invocation site and two audit
    # boundaries. A failed candidate construction returns to the original path
    # but poisons its receipt. The stock operator itself is not rewritten.
    q = '        guard q.ndim == 4,'
    bridge = replace(src[REG+BRIDGE], q, CALL + q) + stripes(src) + src['Arm.swift.in']
    start = '        self.ids = input'
    done = '        var payload = Data("TIMED_STATE ".utf8)'
    timed = replace(timed, start, '        try CacheRelease.shared.begin(input.count)\n'+start)
    timed = replace(timed, done, '        try CacheRelease.shared.finish()\n'+done)
    return {BRIDGE: bridge.encode(), HEADER: striped_header(src[REG+HEADER]).encode(),
            'TimedState.swift': timed.encode()}


def extend(files):
    """Consume the entire pinned LaunchFootprint Swift dictionary, never a binary."""
    require(type(files) is dict and all(type(k) is str and k.endswith('.swift') and
            type(v) is bytes for k, v in files.items()) and digest(enc(inventory(files))) == FOOTPRINT,
            'not the registered footprint Swift set')
    src = sources()
    for name in (BRIDGE, HEADER):
        require(files[SOURCE_ROOT+name] == src[REG+name].encode(), 'wrong attention profile')
    changes = patch_host(src, files[SOURCE_ROOT+'TimedState.swift'].decode())
    return {**files, **{SOURCE_ROOT+k: v for k, v in changes.items()}}


def check_operator(raw):
    require(type(raw) is bytes, 'operator wire')
    expected = []
    for i in range(8, 16):
        start, m = i*2044, 2044-int(i == 15)
        expected.append(f'CACHE_RELEASE_OPERATOR {start} {m} 33792 {27+start+32704} '
                        f'{(start+m)*2048} {m*5120}\n')
    require(raw == ''.join(expected).encode(), 'operator coverage')


def strip_witness(raw, arm):
    """Subtract only our exact single marker before invoking the original wire checks."""
    require(type(raw) is bytes and arm in ('whole', 'stripe'), 'marker type')
    marker = b'CACHE_RELEASE ' + (b'whole 585 0 0\n' if arm == 'whole' else b'stripe 585 312 1248\n')
    require(raw.count(b'CACHE_RELEASE') == 1 and raw.count(b'TIMED_STATE ') == 1
            and marker+b'TIMED_STATE ' in raw and (raw.startswith(marker) or b'\n'+marker in raw),
            'unwitnessed path')
    return raw.replace(marker, b'', 1)


def render():
    src = sources()
    return dict(schema=1, authority=False, materialized=False, parent_stage=PARENT, sources=FOOTPRINT,
                review=PINS, templates=LOCAL, operator=inventory(operator()),
                host_templates=inventory(patch_host(src, src[TIMED])),
                note='TimedState template only. Complete host composition requires pinned Swift inventory.')


if __name__ == '__main__':
    print(enc(render()).decode(), end='')
