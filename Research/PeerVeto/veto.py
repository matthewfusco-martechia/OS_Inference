"""Additional vetoes only. No launch, authorization, evidence mutation or receipt discovery."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT/"Research"


def pinned(name, digest):
    file = RESEARCH/name
    if file.resolve(strict=True) != file or sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("dependency identity")
    return runpy.run_path(str(file))


F = pinned("PeerFrames/frames.py", "6084217bbf7f0be10e4b88ab721f7c36a8c23296355a955c0849d38df2d6697a")
need, ints, G = F["need"], F["ints"], F["prior"]["C"]["G"]
REQUIRED = ("held","supervisor","group","ac","external","storage","original_estimator")
FLOOR = sum((n+16383)//16384*16384 for n in (5354381380,2953517136))
FAILURES = set(("refused_swap poll_error unverified_sample error failure cleanup_error "
                "empty_snapshots miss_ns cancelled interrupted").split())
RESULT = set(("access boundary checkpoint done_ns donor events grant guest index memory mode "
              "reserved setup_begin_ns setup_end_ns weight_setup").split())
EVENT = set(("case prompt_sha256 length ids active_tokens cache_sha256 forced arrival_ns "
             "first_ns visible_ns last_ns end_ns token_times_ns reuse_enabled reused "
             "selected_bytes processed tail_bytes").split())
GUEST = set(("authorized_ns child_bytes held_bytes mapped_and_reserved_bytes paused_bytes peer_verified "
             "ready_ns retired_ns selected_ns selection_elapsed_ns setup_ns").split())


def verify_sources():
    """Reproduce the sealed-root Swift pair from pinned public sources in memory."""
    driver = pinned("SharedWeightRoots/stage.py",
                    "9a8257a43fc731d6cd298ddc1ed03ea2f208325729c8132fd23a84317eec90ab")
    data = driver["stage"](driver["inputs"](ROOT))
    need({k:sha256(v).hexdigest() for k,v in data.items()} == F["SOURCES"], "worker composition")
    return True


def exact(obj, fields):
    need(type(obj) is dict and set(obj) == fields, "unexpected or missing fields")


def memory(m):
    # Only P, W and A. The pinned worker holds its parent through the final ACK.
    F["memory"](m)
    need(m["active_mlx_bytes"] >= FLOOR, "retained MLX roots")


def frame(ack, msg, slot):
    """Apply after strict JSON decoding in addition to the original frame and result checks."""
    need(type(slot) is int and slot in (0,1,2,3,7) and ack in ("G","P","W","A"), "unregistered")
    if ack == "G":
        exact(msg,{"ready"})
        need(type(msg["ready"]) is int and msg["ready"] == slot,"ready slot")
        return True
    if ack != "A":
        exact(msg,{"weights_phase","index","memory"})
        need(msg["weights_phase"] == ("before" if ack == "P" else "after"), "phase")
    else:
        exact(msg, RESULT | ({"cancelled"} if slot == 7 else set()))
    need(type(msg["index"]) is int and msg["index"] == slot,"slot")
    memory(msg["memory"])
    if ack != "A":
        return True
    exact(msg["weight_setup"],{"before","after"})
    before,after = (msg["weight_setup"][k] for k in ("before","after"))
    memory(before)
    memory(after)
    need(all(before[k] <= after[k] <= msg["memory"][k] for k in F["PEAKS"]), "reset peak")
    exact(msg["guest"],GUEST)
    exact(msg["donor"],{"begin_ns","bytes","checked_ns","digest","end_ns","prompt"})
    exact(msg["access"],{"agent_b","baseline","chat_short"})
    for entry in msg["access"].values():
        exact(entry,{"scope","binding","authorized_ns","read_ns"})
    need(type(msg["events"]) is list and len(msg["events"]) == 2,"events")
    for event,role in zip(msg["events"],("agent_b","chat_short")):
        exact(event,EVENT)
        need(event["case"] == role and type(event["ids"]) is list
             and type(event["token_times_ns"]) is list,"event role")
    need(F["prior"]["access"](msg), "lease receipt")
    if slot == 7:
        need(type(msg["cancelled"]) is list and len(msg["cancelled"]) == 4
             and msg["cancelled"] == msg["events"][0]["ids"][:4]
             and all(type(x) is int for x in msg["cancelled"]), "cancel trace")
    return True


def guards(r):
    need(not FAILURES.intersection(r), "refusal marker")
    need(r["swift_sources"] == F["SOURCES"],"source identity")
    n = len(r["samples"])
    need(0 < n == len(r["physical"]) == len(r["supply_pct"]), "physical history")
    baseline = G["pair"](r["swap"])
    need(G["pair"](r["load"]["swaps"]) == baseline
         and r["load"]["window"]["swaps_unchanged"] is True, "admission")
    for g,charge in zip(r["physical"],r["supply_pct"]):
        exact(g, {*REQUIRED,"swaps"})
        need(all(g[k] is True for k in REQUIRED) and G["pair"](g["swaps"]) == baseline
             and type(charge) is int and 32 <= charge <= 100, "physical veto")
    return baseline


def pending(r):
    """Call inside preserve before saving and before release. Require the original exchange too."""
    guards(r)
    i = len(r["frames"])
    need(i < 4 and r["phase"] == ("ready","before","after","result")[i]
         and r["accepted"] is False and "attempt_ns" not in r, "pending phase")
    p = r["pending_frame"]
    exact(p,{"wire_hex","sample_index","sample_begin_ns","received_ns"})
    ints(p["sample_index"],p["sample_begin_ns"],p["received_ns"])
    need(p["sample_index"] == len(r["samples"])-1 and p["wire_hex"] == r["partial_hex"]
         and p["received_ns"] <= p["sample_begin_ns"], "pending sample")
    encoded = p["wire_hex"]
    need(type(encoded) is str and 0 < len(encoded) <= 65536, "wire size")
    data = bytes.fromhex(encoded)
    need(data.hex() == encoded and data.endswith(b"\n") and data.count(b"\n") == 1
         and b"\r" not in data, "wire framing")
    msg = F["parse"](data.decode("utf8"))
    frame("GPWA"[i],msg,r["slot"])
    sample = r["samples"][-1]
    G["observe"](sample,G["independent"])
    ts = r["origin"] + round(sample["seconds"]*F["NS"])
    need(sample["rows"]["TOTAL"]["swapped_or_compressed_bytes"] == 0
         and ts+500 >= p["sample_begin_ns"], "pending memory")
    if i:
        previous = r["frames"][-1]
        need(previous["ack"] == "GPW"[i-1] and previous["sample_index"] < p["sample_index"]
             and previous["ack_end_ns"] < p["received_ns"]
             and previous["ack_begin_ns"] < msg["memory"]["at_ns"] <= p["received_ns"], "pending clock")
    if i == 3:
        need(F["compact"](r["raw"]) == F["compact"](msg), "result copy")
        for entry,name in zip(r["frames"][1:], ("before","after")):
            need(F["compact"](F["decode"](entry)["memory"]) == F["compact"](msg["weight_setup"][name]),
                 "setup copy")
    return True


def terminal(r, build_pin, binary_pin, tok, donor_digest):
    """Read-only closure checks on either the exiting record or the stored successful record."""
    baseline = guards(r)
    need((r["phase"] == "exit" and r["accepted"] is False) or
         (r["phase"] == "checked" and r["accepted"] is True), "phase")
    need(F["prior"]["R"]["digest"](build_pin) and r["build"] == build_pin
         and r["reaped"] is True and r["contained"] is True and type(r["exit"]) is int and r["exit"] == 0
         and r["eof"] is True and r["stderr_empty"] is True and r["postflight"] is True
         and G["pair"](r["post_swaps"]) == baseline
         and not {"partial_hex","pending_frame","attempt_ns"}.intersection(r), "terminal closure")
    ints(r["wall_ns"])
    need(type(r["elapsed"]) in (float,int) and 0 < r["elapsed"] <= 120
         and round(r["elapsed"]*F["NS"]) <= r["wall_ns"] <= 120*F["NS"], "deadline")
    need(type(r["frames"]) is list and len(r["frames"]) == 4, "frame count")
    for ack,entry in zip("GPWA",r["frames"]):
        frame(ack,F["decode"](entry),r["slot"])
    return F["review_result"](r,binary_pin,tok,donor_digest)


def summary(terminals, build_pin, binary_pin, tok):
    """Add vetoes on every successful position. Preserve stopped series without comparisons."""
    need(type(terminals) in (list,tuple) and len(terminals) == 4, "batch")
    verify_sources()
    donor = None
    for slot,(blob,pin,status) in enumerate(terminals):
        if blob is None:
            continue
        need(type(blob) is bytes and sha256(blob).hexdigest() == pin, "terminal digest")
        r = F["parse"](blob)
        if r["accepted"] is True and type(status) is int and status == 0:
            need(type(r["slot"]) is int and r["slot"] == slot, "position")
            row = terminal(r,build_pin,binary_pin,tok,donor)
            if slot == 0:
                donor = row["donor_digest"]
    return F["summary"](terminals,build_pin,binary_pin,tok)
