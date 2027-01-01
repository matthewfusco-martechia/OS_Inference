"""Offline evidence adapter for the four-line sealed-root protocol. No launch hooks."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/"Research/PeerReview/review.py"
if sha256(BASE.read_bytes()).hexdigest() != "bf2f80c3b9a6526ed7194048d64858eb950ca88a40aa208b199fc3c362ecf9ee":
    raise ValueError("prior verifier identity")
prior = runpy.run_path(str(BASE))
need, ints, NS = prior["need"], prior["ints"], prior["NS"]
parse = prior["V"]["parse"]
compact = prior["V"]["helpers"]["compact"]
SOURCES = {
    "PromptReader.swift":"f738c4541ef9e78a4dba8d19876746b4e1e3c409d799bf40bf9986de794b8076",
    "ProjectReader.swift":"ce22a8c04cd4f74e0aeea3434f6e1524d17bd7d90b2d4b1066ab400ec1f480f6",
}
PEAKS = ("peak_footprint_bytes","peak_resident_bytes","peak_mlx_bytes")
CURRENTS = ("footprint_bytes","resident_bytes","active_mlx_bytes")
FIELDS = (*CURRENTS,*PEAKS,"cache_mlx_bytes")


def memory(m):
    need(type(m) is dict and set(m) == {"at_ns",*FIELDS}, "memory schema")
    ints(*m.values())
    need(m["at_ns"] > 0 and all(m[k] < prior["SPEC"]["ceiling"] for k in FIELDS)
         and all(0 < m[x] <= m[y] for x,y in zip(CURRENTS,PEAKS)), "memory veto")


def decode(frame):
    need(type(frame) is dict and set(frame) == {
        "wire_hex","received_ns","sample_index","sample_begin_ns","ack","ack_begin_ns","ack_end_ns"
    }, "frame schema")
    encoded = frame["wire_hex"]
    need(type(encoded) is str and 0 < len(encoded) <= 65536, "line length")
    data = bytes.fromhex(encoded)
    need(data.hex() == encoded and data.endswith(b"\n") and data.count(b"\n") == 1
         and b"\r" not in data, "line framing")
    return parse(data.decode("utf8"))


def verify_frames(record, binary_pin):
    """Additional checks on a successfully replayed PeerReview result only."""
    need(prior["R"]["digest"](binary_pin) and record.get("binary") == binary_pin
         and record.get("swift_sources") == SOURCES, "worker identity")
    frames = record.get("frames")
    need(type(frames) is list and len(frames) == 4, "four frames required")
    raw, slot, origin = record["raw"], record["slot"], record["origin"]
    setup = raw.get("weight_setup")
    need(type(setup) is dict and set(setup) == {"before","after"}, "setup copies")
    before, after, final = setup["before"], setup["after"], raw["memory"]
    for m in (before,after,final):
        memory(m)
    need(all(before[k] <= after[k] <= final[k] for k in PEAKS), "peak reset")
    g = raw["guest"]
    need(raw["donor"]["checked_ns"] <= before["at_ns"] < g["setup_ns"]
         and g["ready_ns"] <= after["at_ns"] < raw["events"][0]["arrival_ns"], "peer placement")
    expected = [{"ready":slot},
                {"index":slot,"weights_phase":"before","memory":before},
                {"index":slot,"weights_phase":"after","memory":after}, raw]
    emitted = [origin,before["at_ns"],after["at_ns"],raw["done_ns"]]
    resumed = [raw["setup_begin_ns"],g["setup_ns"],raw["events"][0]["arrival_ns"],
               origin+round(record["elapsed"]*NS)]
    ts = [origin+round(x["seconds"]*NS) for x in record["samples"]]
    cost = {}
    previous, previous_sample = origin, -1
    for i,(frame,ack) in enumerate(zip(frames,"GPWA")):
        msg = decode(frame)
        need(frame["ack"] == ack and compact(msg) == compact(expected[i]), "wire or release")
        receive, j, begin, write, end = [frame[k] for k in (
            "received_ns","sample_index","sample_begin_ns","ack_begin_ns","ack_end_ns")]
        ints(receive,j,begin,write,end)
        need(previous < receive and emitted[i] <= receive <= begin < write <= end < resumed[-1]
             and write <= resumed[i], "ack timeline")
        # A rounded sample may differ by half a microsecond. Keep exact host clocks strict.
        need(previous_sample < j < len(ts) and begin-500 <= ts[j] <= write+500
             and (j == 0 or ts[j-1] <= receive+500)
             and (j+1 == len(ts) or ts[j+1] >= end-500), "dedicated barrier sample")
        if i == 0:
            need(j == 0 and receive == origin+record["ready_ns"]
                 and end-origin <= 1500000000, "startup barrier")
        if i == 3:
            need(j == len(ts)-1, "exit barrier")
        sample = record["samples"][j]
        observed = prior["C"]["G"]["observe"](sample,prior["C"]["G"]["independent"])
        cost[ack] = dict(sample_index=j, observed_bytes=observed,
                         receipt_to_write_ns=write-receive, write_ns=end-write,
                         marker_to_receipt_ns=receive-emitted[i], write_to_resume_ns=resumed[i]-write)
        previous, previous_sample = end, j
    return dict(barriers=cost,
                peer_observer_ns=sum(cost[k]["receipt_to_write_ns"] for k in "PW"),
                peer_delta_bytes={k:after[k]-before[k] for k in FIELDS},
                peer_sample_delta_bytes=cost["W"]["observed_bytes"]-cost["P"]["observed_bytes"])


def review_result(record, binary_pin, tok, donor_digest):
    """Worker checks for a collector before acceptance. No closure or history grant."""
    r = record
    ints(r["ready_ns"])
    row = prior["review"](r["slot"],r["raw"],tok,r["samples"],r["origin"],round(r["elapsed"]*NS))
    need(row["access_verified"] and (donor_digest is None if r["slot"] == 0 else
         row["donor_digest"] == donor_digest), "access or donor")
    row.update(verify_frames(r,binary_pin))
    return row


def summary(terminals, build_pin, binary_pin, tok):
    """Input pins and supervisor exits must come from independent authenticated records."""
    need(type(terminals) in (list,tuple) and len(terminals) == 4, "batch")
    report = prior["summary"](terminals,build_pin,tok)
    for row in report["rows"]:
        blob,pin,status = terminals[row["slot"]]
        need(status == 0 and sha256(blob).hexdigest() == pin, "terminal replay")
        row.update(verify_frames(parse(blob),binary_pin))
    for pair in report["comparisons"] or []:
        auto, fresh = (report["rows"][pair[k]] for k in ("auto","fresh"))
        for key in ("peer_observer_ns","guest_setup_ns","donor_ns","donor_audit_ns"):
            pair["auto_minus_fresh"][key] = auto[key]-fresh[key]
    return report
