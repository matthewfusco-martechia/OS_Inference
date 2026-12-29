"""Read-only replay of the two published v9 midpoint restores. No model or executable."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'docs/prefill/project-cycle/evidence'
V9 = {
    8192: '6e2a14047349c3db3c71a5b6d964d284ca1ef9405db7461cf99486e9409f5ba1',
    32704: 'c8104c34d06fadb6b5c11c9dd15590825dc15c5f07118fc1ab819af22815bca9',
}
ENGINE = {
    'ProjectBudget.cpp': '42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012',
    'include/OscillaProjectBudget.h': 'd3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98',
    'ProjectPrefix.cpp': 'df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d',
    'Engine.cpp': '855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d',
}
ROW = 40 * 8 * 2 * (64 + 4 + 4)
RESERVE, DEFAULT = 2560 * ROW, 2560 << 20
PAGE = 16384


def require(ok, why):
    if not ok:
        raise ValueError(why)


def same(a, b, why):
    # Reject e.g. booleans in place of numeric counters, including in ID arrays.
    require(json.dumps(a, allow_nan=False) == json.dumps(b, allow_nan=False), why)


def read(path, digest):
    require(path.is_file() and not path.is_symlink(), 'missing regular input')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'input changed: ' + path.name)
    return raw


def ceil_to(x, unit):
    return (x + unit - 1) // unit * unit


def geometry(n):
    require(type(n) is int and n in V9, 'unregistered length')
    pieces = (n - 1 + 2047) // 2048
    w = (n - 1 + pieces - 1) // pieces
    cap, hit = (pieces - 1) * w, n // 2
    require(hit % w == 0 and 0 < hit < cap, 'edit boundary')
    return w, cap, hit


def destination_span(pitch, hit):
    """Union of destination pages intersected by complete layer imports."""
    require(0 < hit <= pitch and pitch % (PAGE // 32) == 0, 'pitch')
    pages = 0
    for stride in (64, 4, 4):  # one K or V plane of each type
        touched = set()
        for head in range(8):
            start = head * pitch * stride
            touched.update(range(start // PAGE, (start + hit * stride - 1) // PAGE + 1))
        pages += len(touched)
    return pages * PAGE * 2 * 40


def ledger(n, fit, ceiling=DEFAULT):
    w, cap, hit = geometry(n)
    require(type(fit) is bool and type(ceiling) is int and RESERVE <= ceiling < 2**64, 'budget')
    pitch = ceil_to(hit if fit else cap, PAGE // 32)
    mapping = pitch * ROW
    def tail(h):
        return ceil_to(n + 64 - h, 512) * ROW
    held = mapping + tail(hit)
    # Restore into an empty reader. RUN sees the mapping as held. The paused
    # background tail is still in flight when the foreground spends its reserve.
    floors = dict(map_only=mapping + RESERVE,
                  turn_or_max_interruption=held + RESERVE,
                  max_chat_after_turn_as_run=held + 2 * RESERVE)
    first = {}
    for label, chat in [('none', 0), ('short', 512 * ROW), ('max', RESERVE)]:
        prior = held + chat + RESERVE  # keep the old slot and renew one reserve
        floors['next_match_' + label] = prior + tail(hit)
        floors['next_miss_' + label] = prior + tail(0)
        first[label] = next((h for h in range(0, hit+1, w) if prior + tail(h) <= ceiling), None)
    return dict(public_pitch=pitch, public_bytes=mapping,
                import_page_span_bytes=destination_span(pitch, hit),
                private_pitch=tail(hit)//ROW, private_bytes=tail(hit),
                retained_bytes=held, minimum_ceiling_bytes=floors,
                admitted={k: v <= ceiling for k, v in floors.items()},
                min_next_matching_rows=first)


def io(n, full=False):
    w, cap, hit = geometry(n)
    k = (cap if full else hit) // w
    scan = (k + int(not full)) * (32 + 28)
    # One header, one authenticated digest for every visited chunk, 40
    # authenticated layer records for every complete match. Fit repeats digests.
    stock = 24 + 28 + scan + k * (w * ROW + 40 * 28)
    return dict(stock_bytes=stock, extra_digest_bytes=scan, fit_bytes=stock + scan)


def ns(s):
    require(type(s) in (int, float) and 0 < s < 3600, 'clock')
    return round(s * 10**9)


def check_row(n, row, case, route, fit=False, reference=None):
    _, cap, hit = geometry(n)
    shared = hit if case == 'edit_at' else cap
    reused = shared if route == 'restored' else 0
    expected = dict(sequence=0, size=n, length=n, case=case, route=route, reason='',
                    audit=True, cancelled=False, processed=n-reused, reused=reused,
                    cache_bytes=(n+63)*ROW)
    require(len(row['ids']) == 64, 'prediction count')
    if reference is not None:
        for key in ('ids', 'cache_sha256', 'prompt_sha256'):
            same(row[key], reference[key], key)
    if route != 'fresh':
        charged = shared if fit else cap
        active = (n + 63 - shared) * ROW
        expected.update(shared_tokens=shared, prefix_used=shared, shared_bytes=shared*ROW,
                        private_bytes=active, current_private_bytes=active,
                        allocated_bytes=(ceil_to(charged, PAGE//32) + ceil_to(n+64-shared, 512))*ROW)
        counts = io(n, case == 'baseline')
        if route == 'restored':
            expected.update(restored_tokens=shared, archive_read_bytes=counts['fit_bytes' if fit else 'stock_bytes'])
            if fit:
                expected.update(fit_rows=shared, fit_read_bytes=counts['extra_digest_bytes'])
                require(ns(row['fit_s']) <= ns(row['restore_s']), 'fit clock')
        else:
            expected.update(archive_write_bytes=counts['stock_bytes'])
    for key, value in expected.items():
        same(row[key], value, key)
    same(sorted(k for k in row if k.startswith('fit_')),
         ['fit_read_bytes','fit_rows','fit_s'] if fit else [], 'fit fields')


def read_v9(n, root):
    folder = root / f'v9-{n}'
    report = json.loads(read(folder/'project.json', V9[n]))
    summary = report['lengths'][str(n)]
    for case in ('baseline', 'edit_at'):
        require(summary['fresh_quality'][case]['exact'] is True, 'v9 reference quality')
    def get(name):
        return read(folder/name, report['files'][name])
    def process(phase, i, op, case, reference=None):
        base = f'{n}-{phase}'
        plan = json.loads(get(base+'/plan.json'))
        row = json.loads(get(base+'/results.jsonl').splitlines()[i])
        key = f'{base}-{i:02d}'
        trace = json.loads(get(f'{base}/{key}.trace.json'))
        require(plan['schedule'][i] == trace['command'] == [op,case] and row['run'] == key+'-0'
                and plan['binary_sha256'] == trace['binary_sha256'] == report['binary_sha256']
                and trace['power_start'] == trace['power_end'] == 'AC Power'
                and trace['swapouts'] == 0 and trace['samples'], 'command or host')
        check_row(n, row, case, 'shared' if op == 'save' else op, reference=reference)
        elapsed = ns(trace['elapsed_s'])
        v = ns(row['spawn_visible_s'])
        require(abs(ns(row['visible_s']) + ns(row['request_from_spawn_s']) - v) <= 1
                and v < elapsed, 'visible clock')
        return row, elapsed, trace
    original, first, base_trace = process('controls', 0, 'fresh', 'baseline')
    save, saved, _ = process('restart', 0, 'save', 'baseline', original)
    full, _, _ = process('restart', 1, 'restored', 'baseline', original)
    fresh, control, _ = process('restart', 4, 'fresh', 'edit_at')
    stock, reopened, trace = process('restart', 3, 'restored', 'edit_at', fresh)
    premium = saved-first
    paid = ns(save['fingerprint_s']) + ns(save['write_s'])
    require(paid <= saved - ns(save['spawn_visible_s']), 'save stages')
    # Signed slack before losing the measured comparison with two fresh visits.
    visible = ns(fresh['spawn_visible_s']) - ns(stock['spawn_visible_s'])
    exit_gap = control - reopened
    clocks = dict(stock_restore_ns=ns(stock['restore_s']), stock_full_restore_ns=ns(full['restore_s']),
                  fresh_minus_stock_ns=[visible,exit_gap],
                  initial_save_premium_ns=premium, fingerprint_plus_write_ns=paid,
                  slack_after_save_ns=[x-premium for x in (visible,exit_gap)],
                  slack_after_larger_charge_ns=[x-max(premium,paid) for x in (visible,exit_gap)])
    observed = dict(stock_allocated_bytes=stock['allocated_bytes'], active_bytes=stock['cache_bytes'],
                    active_private_bytes=stock['private_bytes'], stock_sampled_peak_bytes=trace['sampled_peak_bytes'],
                    stock_missed_polls=len(trace['missed']), baseline_fresh_missed_polls=len(base_trace['missed']),
                    study_sampled_peak_bytes=summary['sampled_peak_bytes'],
                    study_inexact=sorted(k for k,v in summary['fresh_quality'].items() if not v['exact']),
                    clocks=clocks)
    return observed, (fresh,save,stock,full)


def project(n, root=EVIDENCE):
    observed, _ = read_v9(n, root)
    stock, fit = ledger(n, False), ledger(n, True)
    same(stock['retained_bytes'], observed['stock_allocated_bytes'], 'stock allocation')
    width, cap, hit = geometry(n)
    old, new = [arm.pop('minimum_ceiling_bytes') for arm in (stock,fit)]
    return dict(summary_sha256=V9[n], width=width, authorized_rows=cap, matched_rows=hit,
                v9=observed, stock=stock, fit=fit, edit_read=io(n), unchanged_read=io(n,True),
                fit_only_intervals_bytes={k:[x,old[k]] for k,x in new.items()})


def compare(result, pin, evidence, root=EVIDENCE):
    """Extra arithmetic check on an already verified ProjectRestoreFitCheck replay."""
    n = result['size']
    geometry(n)
    require(result['status'] == 'complete' and result['pin'] == pin and result['evidence'] == evidence
            and all(type(x) is str and len(x)==64 and x != '0'*64 and set(x)<=set('0123456789abcdef')
                    for x in (pin,evidence)),
            'incomplete or unexpected replay')
    _, (fresh,save,stock,full) = read_v9(n,root)
    rows = result['rows']
    require(len(rows) == 6, 'pilot count')
    for i,(r,ref) in enumerate(zip(rows, [fresh,save,stock,stock,full,full])):
        same(r['run'], f'{n}-fit-{i:02d}-0', 'pilot order')
        check_row(n,r,ref['case'],ref['route'],i in (3,5),ref)
    out = {}
    for case, i in [('edit_at',2),('baseline',4)]:
        a,b = rows[i:i+2]
        out[case] = dict(charged_bytes_removed=a['allocated_bytes']-b['allocated_bytes'],
                         scan_ns=ns(b['fit_s']), extra_read_bytes=b['archive_read_bytes']-a['archive_read_bytes'],
                         fit_minus_stock_restore_ns=ns(b['restore_s'])-ns(a['restore_s']),
                         fit_minus_stock_spawn_visible_ns=ns(b['spawn_visible_s'])-ns(a['spawn_visible_s']))
    return dict(size=n, pin=pin, evidence=evidence, cross_check=out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=EVIDENCE)
    p.add_argument('--engine', type=Path, help='optionally require these exact native sources')
    p.add_argument('--fit', nargs=3, metavar=('REPLAY_JSON','PIN','SHA'), action='append', default=[])
    opts = p.parse_args()
    if opts.engine:
        for name, digest in ENGINE.items():
            read(opts.engine/name,digest)
    result = dict(schema=1, release_qualified=False, page_bytes=PAGE,
                  default_ceiling_bytes=DEFAULT, chat_reserve_bytes=RESERVE,
                  engine_checked=bool(opts.engine), lengths={n:project(n,opts.evidence) for n in V9})
    if opts.fit:
        result['optional_checks'] = [compare(json.loads(Path(name).read_bytes()),pin,digest,opts.evidence)
                                     for name,pin,digest in opts.fit]
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
