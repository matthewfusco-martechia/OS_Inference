"""Supplemental natural callback veto after the authenticated primary replay."""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(receipt):
    """Check the same receipt used by FitTransferIntegrity. Never awards credit."""
    raw = receipt['result']
    ids, ticks = raw['token_ids'], raw['callback_ns']
    elapsed = receipt['trace']['elapsed_ns']
    require(type(ids) is list and type(ticks) is list and 2 <= len(ids) == len(ticks) <= 64
            and all(type(t) is int and 0 <= t < 151936 for t in ids)
            and raw['finish'] == 'eos' and ids[-1] == 151645
            and not {151645,151643}.intersection(ids[:-1]), 'terminal')
    require(type(elapsed) is int and 0 < elapsed <= 360_000_000_000
            and all(type(t) is int for t in ticks)
            and all(x < y for x,y in zip([0]+ticks, ticks))
            and ticks[-1] <= elapsed, 'callback range')
    require(all(k in raw for k in ('ttft_s','decode_tps','first_text_s')), 'missing clock')
    first, rate, visible = raw['ttft_s'], raw['decode_tps'], raw['first_text_s']
    # Keep the original forced tolerance, substituting actual EOS-inclusive intervals.
    require(all(type(t) in (int,float) and 0 < t < 1e9 for t in (first,rate))
            and abs(first*1e9 - ticks[0]) < 1
            and abs((first+(len(ids)-1)/rate)*1e9 - ticks[-1]) < 2, 'callback origin')
    require(visible is None or (type(visible) in (int,float) and
            first <= visible <= ticks[-1]/1e9), 'visibility')
    # A token consisting of an ASCII digit decodes synchronously in the sink
    # after that callback and before the next one. Ignore unknown token classes.
    i = next(j for j,t in enumerate(ids) if t != 220)
    if 15 <= ids[i] <= 24:
        require(visible is not None and ticks[i]/1e9 <= visible <= ticks[i+1]/1e9,
                'first digit')
    return dict(checked=True, credit=False, launch_allowed=False)
