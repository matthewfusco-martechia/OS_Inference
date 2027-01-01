"""Disabled secondary receipt rehearsal. No sampler, launch surface or scoring authority."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def pinned(name, expected):
    path = HERE / name
    if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("reader changed")
    return runpy.run_path(str(path))


R = pinned("receiver.py", "fd5ba8270369189494e99f962370247d09b6e8520282242ef9822d8908e6f94f")
J = pinned("records.py", "7bbf34ca678a8e89fd5690e8d5b079d95db13b650046b6c5c76b3c39e6ae6155")
need, sha, encode = R["need"], R["sha"], R["canonical"]


def origin(snapshot, build):
    """The 21 frozen rows are supplied by the independently checked forced export."""
    refs = snapshot["refs"]
    need(type(refs) is list and len(refs) == 21 and
         all(type(row) is list and len(row) == 64 and
             all(type(i) is int and 0 <= i < 151936 for i in row) for row in refs), "forced rows")
    return J["identity"](forced=sha(encode(refs)), genesis=snapshot["build"],
                         source=snapshot["source"], binary=snapshot["binary"], build=build)


def precommit(index, prior, marker, nonce, snapshot):
    need(type(marker) is bytes and 0 < len(marker) <= 65536, "marker")
    obj = R["V"]["parse"](marker)
    need(type(obj) is dict and encode(obj) == marker and obj["phase"] == "natural" and
         type(obj["index"]) is int and obj["index"] == index and
         obj["source"] == snapshot["source"] and obj["binary"] == snapshot["binary"], "next identity")
    need(type(nonce) is bytes and len(nonce) == 32 and any(nonce), "challenge")
    return encode(dict(schema="end-pre-v1", action=f"natural-{index:02}", previous=prior,
                       marker=sha(marker), challenge=nonce.hex()))


def history(snapshot, build, trusted):
    need(set(snapshot) == {"files", "packets", "refs", "build", "source", "binary",
                           "commitments", "receiver_tail"} and origin(snapshot, build) == trusted, "identity")
    records = []
    prev = snapshot["build"]
    if not snapshot["packets"]:
        need(snapshot["packets"] == [] and snapshot["commitments"] == [] and
             snapshot["files"] == {} and prev == snapshot["receiver_tail"], "empty receiver")
    else:
        R["prefix"](**snapshot)
    for i, packet in enumerate(snapshot["packets"]):
        challenge = snapshot["files"][f"{i:02}.challenge"]
        raw = precommit(i, prev, packet[1], challenge, snapshot)
        delivery = snapshot["files"][f"{i:02}.delivery"]
        need(sha(raw) == snapshot["commitments"][i], "seal")
        records.extend((raw, delivery))
        prev = sha(delivery)
    need(prev == snapshot["receiver_tail"], "tail")
    return tuple(records)


def rehearse(journal, prior, observed, *, build, expected_marker, challenge):
    """Exercise the order on pre-existing synthetic snapshots only.

    The live primary must separately approve every prefix, marker, build and natural answer.
    This study cannot provision that independent approval or prove the time of issuance.
    """
    try:
        closed = history(prior, build, journal.origin)
        i = len(closed) // 2
        need(i < 21 and journal.read() == closed, "unclosed, stale or complete")
        need(all(challenge != prior["files"][f"{j:02}.challenge"] for j in range(i)), "reused")
        raw = precommit(i, prior["receiver_tail"], expected_marker, challenge, prior)
        pending = closed + (raw,)
        need(journal.append_once(closed, raw) == sha(raw) and journal.read() == pending, "unconfirmed")
        # An eventual separate receiver must retain the above commitment before measurement.
        completed = history(observed, build, journal.origin)
        need(len(completed) == len(pending) + 1 and completed[:-1] == pending, "crossed delivery")
        record = completed[-1]
        need(journal.append_once(pending, record) == sha(record) and journal.read() == completed, "unclosed")
        return dict(observations=i + 1, launch_allowed=False, credit=False)
    except BaseException:
        journal.stop()
        raise
