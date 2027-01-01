"""In-memory synthetic audit adapter only. No build, process or credential API."""
from pathlib import Path
from hashlib import sha256
from types import FunctionType
import runpy

HERE = Path(__file__).resolve().parent
PANEL = '9107c779146a7887b320f7b68fd714d6f881f63e6779bdc189c05b8df7ee7b83'
SOCKET = 'afbc7a90d9c7711c192f6ce6b0905ffa49f94016c9747eeaf05cc1e9281c8f4a'
LAYOUT = '5c3ab7bc1a7b737189ee217947c5b66389385fc8627c9f3d9b3956fd3af5e769'
MAIN = '3ef9e5bdcdfd735978a623f2d885a5c886ab7cc2626c810426223890130694e2'
HOST = 'M5Relay.swift'
BENCH = 'RelayBench.swift'
METAL = 'M5RelaySource.swift'

def sha(data):
    return sha256(data).hexdigest()

def need(ok, why):
    if not ok:
        raise ValueError(why)

def checked(path, pin):
    raw = path.read_bytes()
    need(not path.is_symlink() and sha(raw) == pin, path.name)
    return raw

def panel(research):
    root = Path(research).resolve(strict=True)
    need(root.name == 'Research', 'expected public Research directory')
    source = root/'AttentionRelay'
    need(source.resolve() == source, 'unexpected source path')
    for name, pin in (
        ('panel.py', PANEL),
        ('work.py','5557093376d117d27d6dcd2cf20a2878f206138f2a5b54e29c763e6b6fcb4e6c'),
        ('relay.py','a0b7103ac7c35996c2a21de9890a4cb8801eb5068702894b2cede0a0532f6079'),
    ):
        checked(source/name, pin)
    p = runpy.run_path(str(source/'panel.py'))
    need(p['ROOT'] == root.parent/'Review', 'incorrect review directory')
    return p

def public_swift(p):
    m, root = p['M'], p['ROOT']
    b = checked(root/'scripts/first_read/M5AttentionNext.swift', m['BRIDGE'])
    t = checked(root/'Research/ProjectStaggeredAttention/Trace.swift.in', m['TRACE'])
    host = (m['host'](b.decode()) + '\n' + m['trace'](t.decode())).encode()
    need(sha(host) == p['W']['PRODUCTS'][HOST][1], 'host')
    return {HOST:host, BENCH:p['bench']()}

def changes(p, base):
    host, bench = (base[k].decode() for k in (HOST, BENCH))
    sock = checked(HERE/'Channel.swift.in', SOCKET).decode() + '\n'
    layout = checked(HERE/'Layout.swift.in', LAYOUT).decode() + '\n'
    main = checked(HERE/'Main.swift.in', MAIN).decode()
    enum = 'enum M5Relay {\n'
    accepts = '        return true\n    }\n\n    private static let resident'
    dense = 'let dense = M5AttentionNext.convert("resident", state, k, v, start)'
    need(host.count(dense)==2,'converted call count')
    hd = [(enum, enum + layout),
          (accepts, accepts.replace('return true','return layout(32704,q,state,k,v,start)'))]
    for failure in ('return nil', 'throw Failure()'):
        old = dense + '\n        else { ' + failure + ' }'
        hd.append((old, old.replace(dense, dense+',\n              M5Relay.converted(dense, start + q.dim(2))')))
    changed = apply(host, hd)
    op = sha((''.join((p['M']['HEADER'], p['M']['BRIDGE'],
                       p['W']['PRODUCTS'][METAL][1], sha(changed.encode())))).encode())
    run_start = '        let args = Array(CommandLine.arguments.dropFirst())'
    guard = '              M5Relay.supported, MLX.Device.defaultDevice().deviceType == .gpu,'
    span = lambda a,b: bench[bench.index(a):bench.index(b,bench.index(a))]
    q = '        guard Array(q.asData(access:.noCopy).strides.suffix(3))'
    dr = '            eval(d)\n            eval(gold)'
    audit = '        if match != nil {\n            var trial = 0'
    bd = [(p['OPERATOR'], op),
          ('FileHandle.standardOutput.write(raw)', 'try FileHandle.standardOutput.write(contentsOf: raw)'),
          (q, '        guard M5Relay.layout(n,q,state,k,v,start),\n              Array(q.asData(access:.noCopy).strides.suffix(3))'),
          (dr, '            guard M5Relay.converted(d, end) else { throw AttentionFailure("Dense pitch") }\n            eval(gold)'),
          (span(audit,'        MLX.Stream.gpu.synchronize()\n        let after ='),
           '        guard match == nil else { throw AttentionFailure("Audit only") }\n'),
          (span(run_start,guard)+guard, '        guard M5Relay.supported, MLX.Device.defaultDevice().deviceType == .gpu,'),
          ('"pairs":paired', '"pairs":false'),
          (span('        if paired {','        try emit(["event":"done"')+
           '        try emit(["event":"done","samples":paired ? 240 : 0])',
           '        try emit(["event":"done","samples":0])'),
          (bench[bench.index('    static func main() {'):], sock + main)]
    return {HOST:hd, BENCH:bd},op

def apply(text, steps, reverse=False):
    for a,b in (reversed(steps) if reverse else steps):
        before, after = (b,a) if reverse else (a,b)
        need(text.count(before)==1, 'unexpected anchor '+before[:48])
        text = text.replace(before,after)
    return text

PINS = {
    HOST: '850f12658b2aef9ab4fb7f65bc039d27e7278f6e02262a4283400476f65a4b3f',
    BENCH: 'ea05d656e41a6bb89a8db25953b35bf2fc0402b3749535e3fc31dbc12140ee02',
}
OPERATOR = 'f7b37274a5a5e831639b1f53a3b71d9c721d887362736e10f03078ed4dd32379'


def _restore(files, base, steps):
    need(type(files) is dict and files.keys() == base.keys() and
         all(type(v) is bytes for v in files.values()), 'expected two Swift buffers')
    restored = {n: apply(files[n].decode(), steps[n], True).encode() for n in base}
    need(restored == base, 'inverse mismatch')
    return restored


def portable(research):
    """Reconstruct just the two Swift hosts without any registered header."""
    p = panel(research)
    base = public_swift(p)
    steps, op = changes(p, base)
    result = {n:apply(b.decode(), steps[n]).encode() for n,b in base.items()}
    need(op == OPERATOR and {k: sha(v) for k,v in result.items()} == PINS, 'source drift')
    _restore(result, base, steps)
    return result, op


def recover(research, files):
    p = panel(research)
    base = public_swift(p)
    steps, _ = changes(p, base)
    return _restore(files, base, steps)


def replay(research, raw, pin):
    """Accept only the fabricated test_panel fixture. No device evidence."""
    p = panel(research)
    files, op = portable(research)
    original = p['replay']
    # Preserve the pinned parser's code, checked wire and ordering. Rebind
    # source identities in an isolated namespace with no edits to the parent.
    env = dict(original.__globals__, OPERATOR=op, DRIVER=sha(files[BENCH]),
               bench=lambda: files[BENCH])
    result = FunctionType(original.__code__, env)(raw, pin, paired=False)
    need(len(raw.splitlines()) == 123 and result['totals'] is None and
         not any(result[k] for k in ('operator_math_pass_only', 'dispatch',
                                    'reader_authorized', 'outer_guard_verified',
                                    'checked_timed_words')) and
         result['trace']['timing_authorized'] is False, 'audit scope')
    # The public test fixture uses label hashes, never tensor fingerprints.
    # Check them separately so changing both opening and closing values fails.
    expected = [(sha(f'fixture-{n}-{i}'.encode()), sha(f'oracle-{n}-{i}'.encode()))
                for n,count in ((8192,3),(32704,15)) for i in range(1,count+1)]
    parsed = p['loads'](raw, pin)
    for event in ('oracle', 'drained'):
        observed = [(r['input_sha256'], r['ref_sha256']) for r in parsed if r['event']==event]
        need(observed == expected, 'fabricated fixture identity')
    # Whitelist the single public fixture, including its fabricated peak fields.
    need(pin == '3a1c068b4e272c9e4fe52ccf706db1b35e56c3d83256b612487d3ad4972b0234',
         'unexpected fixture bytes')
    return dict(result, synthetic_only=True, hardware_verified=False)
