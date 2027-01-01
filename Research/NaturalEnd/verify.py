"""Supplemental in-memory veto. All custody and primary scoring stay external."""
from hashlib import sha256
import json
import struct


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def parse(blob):
    def unique(pairs):
        result = dict(pairs)
        require(len(result)==len(pairs), 'duplicate key')
        return result
    return json.loads(blob.decode('utf-8'), object_pairs_hook=unique)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False)


def check(words, witness, *, words_sha, witness_sha, binary_sha, marker, stdout, forced_ids):
    """Check one previously authenticated natural packet against its sealed forced row."""
    require(type(words) is bytes and len(words)==1304 and sha(words)==words_sha, 'word seal')
    require(type(witness) is bytes and 0<len(witness)<=65536 and sha(witness)==witness_sha, 'witness seal')
    require(type(binary_sha) is str and len(binary_sha)==64 and binary_sha!='0'*64 and
            all(c in '0123456789abcdef' for c in binary_sha), 'binary pin')
    require(type(marker) is bytes and marker and type(stdout) is bytes and stdout, 'packet')
    raw = parse(stdout)
    ids = raw['token_ids']
    require(type(forced_ids) is list and len(forced_ids)==64 and
            type(ids) is list and 2<=len(ids)<=64 and
            all(type(t) is int and 0<=t<151936 for t in forced_ids+ids), 'IDs')
    n = len(ids)
    require(ids==forced_ids[:n] and ids[-1]==151645 and
            not {151643,151645}.intersection(ids[:-1]) and raw['finish']=='eos', 'first stop')
    require(type(raw['callback_ns']) is list and len(raw['callback_ns'])==n, 'callback count')
    w = struct.unpack('<326I',words)
    count,submitted,completed,rows,drained,reason = w[:6]
    require(count==n and drained==reason==1 and not any(w[6+5*n:]), 'terminal')
    require(submitted==completed==n-1 and rows==32704+n-1, 'native cursor')
    for value in (raw['native_active_rows'],raw['active_kv']['final']['active_tokens']):
        require(type(value) is int and value==rows, 'snapshot cursor')
    events = []
    for i,token in enumerate(ids):
        ordinal,t,keep,s,c = w[6+5*i:11+5*i]
        require(ordinal==s==c==i and t==token and keep==int(i<n-1), 'emission')
        events.append({'ordinal':ordinal,'id':t,'continue':bool(keep),'submitted':s,'completed':c})
    # Compare only. Never return a generated witness or persist data.
    expected = dict(schema='fit-end-v1',binary=binary_sha,attempt=sha(marker),stdout=sha(stdout),
                    events=events,drained=True,submitted=submitted,completed=completed,
                    prefix_rows=rows,termination='callback_eos')
    require(canonical(parse(witness))==canonical(expected), 'sidecar linkage')
    return dict(checked_events=n,launch_allowed=False,credit=False)
