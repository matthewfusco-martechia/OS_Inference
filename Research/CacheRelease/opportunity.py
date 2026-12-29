"""Pinned aggregate diagnostics. No live files, launch or reservation."""
import json
from hashlib import sha256
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'Review/docs/prefill/project-cycle2/evidence'
PIN = '69fd2debe782e7a7d0572d8d6c4a61b681ac2421699a8793a393fea8a90eda40'
CASES = [
    '2dd28c9bb3ce117a7396754b900378d2577f883b2a1e7e7652a0344bbfb40499',
    'ef363c600e691aae982e4b98be87bcfa12c5c2250288156151d98fa4b90733ec',
    '2a56de619d129f0d67d22c14eaacbfa64b03baee0150f3cf538e73309c08b5a4',
    '536f92691d0fc07e992ab6ccf3fda5dbf234196e65304af57257608ad21fdbf2',
    'fb75b391445e8bd3590251e95daa6b4b1c1700f21f3016fe5b9e2de08241de98',
    'e1fd048e50ff78b1b2206cfefe870952aaefff5a594775dc46f04c97bf40f9a2',
]
VERIFIED = ['8a6067ccc1b758c6df56007e3a3f3744caeaa90d87eba356e7d61dad8443dd9a',
            '57441e52f7963c07dcfecb88c03853c73e54a34e6be4184013817bb71a23ae67']
MIB = 1 << 20


def check(ok):
    if not ok:
        raise ValueError('public observation mismatch')


def sealed(path, pin):
    check(path.is_file() and path.resolve() == path)
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin)
    return json.loads(data)


def geometry():
    m, end = 2043, 32703
    full = end * 8 * 128 * 2 * 2
    stripe = end * 2 * 128 * 2 * 2
    out = m * 40 * 128 * 2
    pages = lambda x: ((x + 16383)//16384)*16384
    # One full pair vs ALL four subpairs retained, four results plus
    # concat, 5 tickets, 4 bound vectors and the scale, each rounded once.
    control = 2*pages(full//2)+pages(out)+2*16384
    candidate = 8*pages(stripe//2)+4*pages(out//4)+pages(out)+10*16384
    # Illustrative concurrent *useful* payload. Extra join charges one output.
    # No estimate of allocator packing, number of outstanding stages or residency.
    return dict(pair_bytes=full, stripe_bytes=stripe, max_extra_join_payload=2044 * 40 * 128 * 2,
                all_live_final_layer_16k_rounded_extra=candidate-control,
                example_last_chunk_bytes=[
                    dict(full_pairs=k, stripe_pairs=k, joined_outputs=k,
                         nominal_difference=k * (full-stripe-out)) for k in range(1, 6)],
                charged_kv=33792 * 46080, charged_reserve_in_fresh_process=0,
                future_chat_projection=2560 * 46080, total_gqa_workgroups_original=32*40,
                total_gqa_workgroups_stripe=32*10*4, memory_certificate=None)


def public():
    path = DATA/'chunk-01/data'
    plan = sealed(path/'plan.json', PIN)
    reports = [sealed(DATA/f'chunk-0{i+1}/verified.json', pin) for i, pin in enumerate(VERIFIED)]
    for doc, phase, count in zip(reports, ('busy', 'swap'), (6, 0)):
        check(doc['pin'] == PIN and doc['failure']['phase'] == phase and doc['verified'] == count
              and not doc['complete'] and not doc['release_qualified'])
    check(plan['sites'][6:11] == ['mlx_active','mlx_cache','mlx_peak','footprint','footprint_peak'])
    rows = []
    for i, pin in enumerate(CASES):
        e = sealed(path/f'{i:02d}.json', pin)['event']
        r = reports[0]['rows'][i]
        state = e['state']
        check(state['pitch'] == 32768 and state['chunk_cadence'] == r['cadence'] and
              state['count'] == r['matched_ids'] == 64 and not r['exact_answer'] and
              r['correct_positions'] == e['correct_positions'] and r['index'] == i)
        points = [p for p in state['chunk_points'] if p[1] == 40]
        check([p[0] for p in points] == list(range(1, 17)))
        slope = {plan['sites'][j]:(points[14][j]-points[11][j]) / 3 for j in (6, 7, 9)}
        # High-water monotonicity gives a ceiling on the improvement in THIS
        # physical footprint under a fixed realization through chunk 8 only.
        window = r['task_footprint_peak'] - points[7][10]
        rows.append(dict(index=i, cadence=r['cadence'], rise_above_chunk8_bytes=window,
                         mean_delta_12_to_15_bytes=slope, positions=r['correct_positions'],
                         exact=False))
    return dict(rows=rows, studied_pitch=32768, source_pitch=33792,
                shape_delta_per_expansion_bytes=2044*4096,
                stops=[doc['failure']['phase'] for doc in reports],
                target_bytes=250*MIB, candidate_launched=False, authority=False,
                geometry=geometry())


if __name__ == '__main__':
    print(json.dumps(public(), sort_keys=True, allow_nan=False, separators=(',', ':')))
