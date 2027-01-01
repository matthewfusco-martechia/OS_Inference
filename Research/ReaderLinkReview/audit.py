"""Offline reader link accounting. No executable access or startup permission."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PRIOR = 'fa7a5397c8def93ae068d377ade70952894cbb834d197cc805fc901294150dde'
WARN = hashlib.sha256(b"ld: warning: duplicate -rpath '/usr/lib/swift' ignored\n").hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y):
    def pack(d):
        return json.dumps(d, sort_keys=True, allow_nan=False)
    return pack(x) == pack(y)


def read(path, digest):
    b = path.read_bytes()
    need(hashlib.sha256(b).hexdigest() == digest, 'identity')
    return json.loads(b)


def coverage(row):
    total, size = row['signed_prefix'], row['text_bytes']
    need(type(total) is type(size) is int and 0 < size < total < row['bytes'], 'profile')
    pages = (total + 4095) // 4096
    last = total - (pages - 1) * 4096
    need(same([row['pages'], row['last_page_bytes']], [pages, last]), 'page accounting')
    base = row['declared_base']
    end = base + row['declared_extent']
    offset = row['text_offset']
    need(same([base, end, row['execution_flags']], [0, size, 1]) and
         type(offset) is int and 0 < offset <= row['entry'] < end < offset + size <= total,
         'section interval')
    need(row['trust'] is False, 'trust')
    return offset + size - end


PIN = 'c2e3f3b57fab4b1caa9e349d3b29065a533efd85778858525d9b978a27c998be'


def audit(d):
    prior = read(HERE.parent / 'ReaderLinkHold' / 'observed.json', PRIOR)['result']
    need(prior['decision'] == 'reject_temporary_name' and prior['wrapper'] == 1 and
         d['prior_refusal_retained'] is True, 'previous decision')
    need(d['mode'] == 'link-only' and d['device'] == 'M5 Pro 48 GiB' and d['ac'] is True and
         same([d['schema'], d['frozen_objects'], d['ordered_release_objects']], [1, 6, 20]), 'scope')
    sample = d['survey']
    need(same([sample['readings'], sample['swap_delta']], [61, [0, 0]]) and
         sample['steady_ns'] >= 300 * 10**9 and sample['free_pct'][0] >= 32 and
         sample['gpu_range'][1] <= 15, 'passive')
    need(len(d['admission']) == 4 and all(len(pair) == 2 and
         all(type(x) is int and 65 <= x <= 100 for x in pair) and type(gpu) is int and 0 <= gpu <= 15
         for pair, gpu in d['admission']), 'admission')
    need(same([d['guards'], d['swap_change_on_job'], d['link_exits'], d['wrapper'],
               d['supervisor'], d['link_replay_exit']], [22, [0, 0], [0, 0, 0], 0, 0, 0]), 'link exits')
    need(d['logs_sha256'] == [WARN] * 3 and prior['diagnostic'] == WARN, 'diagnostics')
    need(same(d['completed_links'], [0, 1, 1, 2, 2, 3]) and
         same(d['empty_scratch_counts'], [3] * 6), 'scratch')
    need(0 < d['elapsed_ns'] <= d['closed_ns'] < d['ceiling_ns'] == 60_000_000_000, 'deadline')
    rows = d['images']
    need([r['role'] for r in rows] == d['roles'] == ['untouched', 'sham', 'cap'] and
         rows[0]['product'] == prior['recorded_images'][0], 'control')
    for key in ['product', 'text_digest']:
        values = {r[key] for r in rows}
        need(len(values) == 3 and all(len(x) == 64 and x == bytes.fromhex(x).hex()
                                     for x in values), 'distinct roles')
    need(same([r['policy_edges'] for r in rows], [0, 11, 11]), 'policy contrast')
    for row in rows:
        need(coverage(row) == 7752, 'extent')
        need(row['parsed'] == 'unsupported command' and row['parser_stops'] ==
             ['zero fill', 'path alias or syntax', 'main executable range'], 'prior checks')
        need(same([row['signature_check_exit'], row['format_check_exit'], row['dependencies'],
                   row['search_paths'], row['compatibility_path_count'], row['init_counts']],
                  [0, 0, 36, 1, 1, [['init_offsets', 5]]]), 'static observations')
        start, site, target, link, direct_entry, group = row['flagged']
        need(link is direct_entry is False and group == 'measure' and
             row['text_offset'] <= start < site < target < row['entry'], 'closure')
    need(same([d['original_parser_exit'], d['prior_listing_exit'], d['repeat_listing_exit']], [1, 1, 0]),
         'first failures')
    need(d['launch'] is d['model'] is d['cache_measurement'] is False and
         d['manual_review'] is True and d['status'] == 'hold_startup', 'hold')
    return dict(linked=len(rows), startup=False, pages=sum(r['pages'] for r in rows))


if __name__ == '__main__':
    print(json.dumps(audit(read(HERE / 'observed.json', PIN)), sort_keys=True))
