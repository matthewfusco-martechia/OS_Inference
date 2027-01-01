"""Proposed read-only file-image join. No stream, signer, authority or process interface."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

VERIFY = Path(__file__).resolve().parent.parent/'NaturalEnd/verify.py'
PIN = 'e0f88cb4f626376dd1ccd1ce9e7488206dd8334bf1ebf8028620cc0f160deec9'
MAGIC = b'FITEND01'


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(blob):
    return sha256(blob).hexdigest()


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(h):
    return type(h) is str and len(h)==64 and h!='0'*64 and all(c in '0123456789abcdef' for c in h)


need(VERIFY.resolve(strict=True)==VERIFY and sha(VERIFY.read_bytes())==PIN,'verifier drift')
V = runpy.run_path(str(VERIFY))


def prefix(files, packets, refs, *, build, source, binary, commitments, receiver_tail):
    """Caller supplies authenticated primary packets, frozen refs and independent seals.

    files maps exact relative names to immutable bytes from a closed transport snapshot.
    No durable anti-replay state lives here. Replay from position zero on each check.
    """
    n = len(packets)
    need(1<=n<=21 and len(refs)==21 and len(commitments)==n, 'coverage')
    need(all(digest(v) for v in (build,source,binary,receiver_tail,*commitments)), 'external pins')
    need(set(files)=={f'{i:02}.{k}' for i in range(n) for k in ('challenge','frame','witness','delivery')},
         'file coverage')
    previous = build
    seen = set()
    for i,packet in enumerate(packets):
        outer,marker,receipt,log,stdout = packet
        need(all(type(b) is bytes and b for b in packet),'primary bytes')
        challenge,frame,witness,delivery = [files[f'{i:02}.{k}'] for k in ('challenge','frame','witness','delivery')]
        need(all(type(b) is bytes for b in (challenge,frame,witness,delivery)), 'transport bytes')
        need(len(challenge)==32 and any(challenge) and challenge not in seen,'challenge reuse')
        seen.add(challenge)
        action = f'natural-{i:02}'
        attempt = V['parse'](marker)
        need(marker==canonical(attempt) and attempt['phase']=='natural' and
             type(attempt['index']) is int and attempt['index']==i and
             attempt['binary']==binary and attempt['source']==source,'attempt identity')
        pre = dict(schema='end-pre-v1',action=action,previous=previous,
                   marker=sha(marker),challenge=challenge.hex())
        need(sha(canonical(pre))==commitments[i],'precommit')
        need(len(frame)==1376 and frame[:8]==MAGIC and frame[8:40].hex()==commitments[i]
             and frame[40:72].hex()==sha(stdout),'frame binding')
        # This is an external receiver record, separate from both the native output
        # and the original telemetry log. Their exact bytes must remain untouched.
        link = dict(schema='end-delivery-v1',precommit=commitments[i],frame=sha(frame),
                    witness=sha(witness),outer=sha(outer),receipt=sha(receipt),
                    telemetry=sha(log),stdout=sha(stdout))
        need(delivery==canonical(link),'delivery mismatch')
        previous = sha(delivery)
        # Only compare to the separately retained witness after its digest is linked.
        words = frame[72:]
        V['check'](words,witness,words_sha=sha(words),witness_sha=link['witness'],
                   binary_sha=binary,marker=marker,stdout=stdout,forced_ids=refs[i])
    need(previous==receiver_tail,'untrusted receiver tail')
    return dict(checked=n,launch_allowed=False,credit=False)
