"""Supplement to the existing authenticated fit-transfer-02 replay. No I/O or authority."""
from hashlib import sha256
import json, re

N = 32704
CHECKPOINT = '19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754'
DESIGN = 'f4878be22717e54d2ad35cbaf69ab62bba68a6d2008f25f76b31de43d90bf526'
NAMES = ('sham', 'agent_a', 'agent_b', 'baseline', 'chat', 'archive_dictionary', 'held_out_logbook')
MODES = ('off', 'shadow', 'fit')


def require(ok, msg):
    if not ok: raise ValueError(msg)


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def digest(h):
    return type(h) is str and bool(re.fullmatch('[0-9a-f]{64}', h)) and h != '0'*64


def mark(prompt, rows, planes, seen):
    require(digest(prompt) and type(planes) is list and len(planes) == 240 and
            all(map(digest, planes)) and len(set(planes)) == 240, 'planes')
    for i, h in enumerate(planes):
        # ActiveKV.swift includes the prompt, cursor, layer and role in every plane.
        domain = (prompt, rows, i)
        require(seen.setdefault(h, domain) == domain, 'stale plane domain')
    header = f'oscilla-kv-v1|{CHECKPOINT}|{prompt}|{N}|{rows}|40|8|4|32|64\n'
    root = sha256((header+'root\n'+'\n'.join(planes)+'\n').encode()).hexdigest()
    return dict(active_tokens=rows, active_bytes=rows*48640, planes=planes, sha256=root)


def state(raw, prompt, rows, seen):
    kv = raw['active_kv']
    pre = mark(prompt, N, kv['prefill']['planes'], seen)
    final = mark(prompt, rows, kv['final']['planes'], seen)
    expected = dict(schema=1, profile='k32', key=32, value=64, checkpoint=CHECKPOINT,
                  prompt_sha256=prompt, pitch=33792, prefill=pre, prefix_after_decode=pre['sha256'], final=final)
    require(same(raw['native_active_rows'], rows) and same(kv, expected), 'active cursor or root')
    return kv


def compare(off, row, mode):
    left, right = off['active_kv'], row['active_kv']
    if mode == 'shadow':
        require(same(left, right) and same(off['token_ids'], row['token_ids']), 'shadow drift')
        return
    require(mode == 'fit', 'mode')
    for stage in ('prefill', 'final'):
        a, b = left[stage], right[stage]
        require(a['sha256'] != b['sha256'] and a['planes'] != b['planes'], 'fit unchanged')
        # Layer 0 KC and V inputs remain comparable only with identical consumed IDs.
        if stage == 'prefill' or same(off['token_ids'][:-1], row['token_ids'][:-1]):
            require(all(a['planes'][i] == b['planes'][i] for i in (0, 3, 4, 5)), 'layer zero drift')


def complete(forced, natural, anchor, mode):
    full, ids = forced['token_ids'], natural['token_ids']
    require(type(full) is list and len(full) == 64 and all(type(t) is int for t in full), 'forced ids')
    end = next((i for i, t in enumerate(full) if t in (151645, 151643)), 64)
    require(0 < end < 64 and full[end] == 151645 and natural['finish'] == 'eos' and
            same(ids, full[:end+1]) and same(natural['reused_tokens'], 0), 'first stop or reuse')
    if mode != 'fit':
        require(same(full, anchor['ids']), 'control drift')
        return
    target = anchor['target']
    require(len(target) in (4, 8) and all(re.fullmatch('[0-9]{6}', v) for v in target), 'target')
    visible = ''.join(' ' if t == 220 else str(t-15) if 15 <= t <= 24 else '?' for t in ids[:-1])
    require(visible == ' '.join(target), 'complete fitted answer')


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def pin(value):
    return sha256(encode(value)).hexdigest()


def unpack(raw):
    value = json.loads(raw)
    require(encode(value) == raw, 'noncanonical record')
    return value


def forced_rows(chain, files, binding):
    """Require the exact completed export behind an independently bound open_chain."""
    doc = chain.doc
    keys = ('plan', 'evidence', 'source', 'binary', 'outer')
    require(set(binding) == {*keys, 'design', 'phase'} and
            all(digest(binding[k]) for k in keys) and
            binding['design'] == DESIGN and binding['phase'] == 'natural' and
            same(chain.binding, binding) and chain.head == pin(binding) and
            chain.summary()['spent'] == 0, 'binding')
    require(doc['complete'] is True and doc['first_failure'] is None and
            doc['spent'] == len(doc['cases']) == len(chain.refs) == 21 and
            doc['retained_questions'] == 6 and doc['retained_fields'] == 32 and
            doc['sentinel_denominator'] == 0 and doc['verdict'] == 'review_only' and
            doc['plan'] == binding['plan'] and doc['evidence'] == binding['evidence'], 'forced gate')
    names = {'plan.json'} | {f'{i:02}.{kind}.json' for i in range(21)
                            for kind in ('attempt', 'result', 'trace')}
    require(type(files) is dict and set(files) == names and
            all(type(raw) is bytes for raw in files.values()), 'forced inventory')
    manifest = {key: sha256(raw).hexdigest() for key, raw in files.items()}
    require(manifest['plan.json'] == binding['plan'] and
            pin(manifest) == binding['evidence'], 'forced digest')
    plan = unpack(files['plan.json'])
    require(plan['study'] == 'fit-transfer-01' and len(plan['jobs']) == 21 and
            plan['registered_cli']['k32'] != binding['binary'], 'forced plan')
    previous = binding['plan']
    rows = []
    for i, job in enumerate(plan['jobs']):
        name, mode = NAMES[i // 3], MODES[i % 3]
        expected = [i, name, mode, chain.ctx['anchor'][name]['prompt']]
        require(same([job['index'], job['name'], job['mode'], job['prompt_file_sha256']],
                     expected), 'job order')
        attempt = dict(plan=binding['plan'], index=i, previous=previous)
        require(files[f'{i:02}.attempt.json'] == encode(attempt), 'forced attempt')
        trace = unpack(files[f'{i:02}.trace.json'])
        require(same(trace['index'], i) and trace['previous_sha256'] == previous and
                trace['binary_sha256'] == plan['registered_cli']['k32'] and
                trace['checkpoint_sha256'] == CHECKPOINT, 'forced trace')
        previous = manifest[f'{i:02}.trace.json']
        # The primary replay verifies reconstructed native stdout. Preserve Swift float spelling.
        raw = json.loads(files[f'{i:02}.result.json'])
        require(raw['prompt_ids'] is None and raw['text'] is None and
                same(raw['reused_tokens'], 0) and raw['fit_probe']['mode'] == mode and
                raw['fit_probe']['prompt_sha256'] == expected[-1], 'forced role')
        rows.append(raw)
    return rows


def prefix(chain, files, binding, receipts, terminals):
    """Replay only. Discard the chain on success or failure. No authority to launch."""
    require(1 <= len(receipts) == len(terminals) <= 21, 'panel')
    forced = forced_rows(chain, files, binding)
    seen = {}
    # Bind all forced domains before admitting any natural row.
    for i, f in enumerate(forced):
        mode, name = MODES[i%3], NAMES[i//3]
        anchor = chain.ctx['anchor'][name]
        item = chain.doc['cases'][i]
        require(same([item['index'], item['name'], item['mode']], [i, name, mode]) and
                not item['failures'] and same(f['token_ids'], chain.refs[i]), 'forced case')
        kv = state(f, anchor['prompt'], N+63, seen)
        require(all(kv[k]['sha256'] == item['state'][k+'_sha256'] for k in ('prefill', 'final')), 'forced state')
        if i%3: compare(forced[i-i%3], f, mode)
    for i, (r, h) in enumerate(zip(receipts, terminals, strict=True)):
        mode, name = MODES[i%3], NAMES[i//3]
        anchor = chain.ctx['anchor'][name]
        f = forced[i]
        kv = f['active_kv']
        require(digest(h) and pin(r) == h and same(r['attempt'], chain.next_attempt()), 'binding')
        status = chain.collect(r, h)
        require(not status['first_failure'] and status['spent'] == i+1, 'failed receipt')
        raw = r['result']
        require(raw['forced_evidence'] == binding['evidence'] and
                raw['fit_probe']['mode'] == mode and raw['fit_probe']['prompt_sha256'] == anchor['prompt'],
                'natural role')
        complete(f, raw, anchor, mode)
        actual = state(raw, anchor['prompt'], N+len(raw['token_ids'])-1, seen)
        require(actual['prefill'] == kv['prefill'], 'prefill drift')
        if len(raw['token_ids']) == 64: require(actual['final'] == kv['final'], 'equal cursor drift')
        if i%3: compare(receipts[i-i%3]['result'], raw, mode)
    if len(receipts) == 21:
        require(status['complete'] and status['transfer_correct'] == 6 and status['transfer_fields'] == 32, 'panel score')
    else:
        require(not status['complete'] and status['transfer_correct'] is None and status['transfer_fields'] is None, 'early credit')
    return dict(checked=len(receipts), additional_credit=0, launch_allowed=False)


def audit(chain, files, binding, receipts, terminals):
    require(len(receipts) == 21, 'incomplete')
    return prefix(chain, files, binding, receipts, terminals)
