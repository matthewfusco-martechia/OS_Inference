"""Logical byte footprint and AC-02 sensitivity for a tiled affine4 source."""
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT/"docs/prefill/project-cycle2/evidence/ac-02"
SRC = ROOT/"scripts/first_read"
RESEARCH = ROOT/"Research"
TILE = 64*(32+4)
LAYERS = 39


def need(valid, reason):
    if not valid:
        raise ValueError(reason)


def pinned(path, digest):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest, "changed " + path.name)
    return raw


def mapping(k, n, panel, group, fused=False):
    """One tile of the proposed layout. Indices count source groups and destination bytes."""
    need((k,n) in ((5120,17408),(17408,5120),(5120,5120),(5120,1024)), "shape")
    need(not fused or n == 17408, "only gate and up are paired")
    need(type(panel) is int and type(group) is int and type(fused) is bool, "index")
    rows = 32 if fused else 64
    need(0 <= panel < n//rows and 0 <= group < k//64, "outside the source")
    start = (panel*(k//64) + group)*TILE
    return [(i//rows, (panel*rows+i%rows)*(k//64)+group, start+32*i, start+2048+4*i)
            for i in range(64)]


def segments(k, n, fused=False):
    """Distinct 128-byte address regions for one output panel. Assume aligned plane bases."""
    old, packed = set(), set()
    for group in range(k//64):
        for source, g, codes, pair in mapping(k, n, 0, group, fused):
            old.update(((source,"codes",32*g//128), (source,"scale",2*g//128),
                        (source,"bias",2*g//128)))
            packed.update((codes//128,pair//128))
        if group == 0:
            first = [len(old), len(packed)]
    need(len(old) == len(packed) == (k//64)*TILE//128, "changed compulsory payload")
    return dict(first_group=first, whole_k=[len(old),len(packed)])


def roles():
    text = pinned(SRC/"M5Unified.swift",
                  "db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0")
    matches = re.findall(r'\("(?:mlp|self_attn)\.(\w+)_proj", (\d+), (\d+)\)', text.decode())
    need(len(matches) == 7, "projection count")
    return {name:(int(k),int(n)) for name,k,n in matches}


def volume(shapes):
    coeff = sum(k*n for k,n in shapes)
    codes = coeff//2
    metadata = coeff//64*4
    tiles = sum((k//64)*(n//64) for k,n in shapes)
    need(tiles*TILE == codes+metadata, "layout padding")
    return dict(coefficients=coeff, codes_bytes=codes, affine_bytes=metadata,
                tiles=tiles, layer_bytes=codes+metadata, all_bytes=LAYERS*(codes+metadata))


def scenario(shapes, n, current, sampled, seconds, rates):
    info = volume(shapes)
    chunks = {8192:4,32704:16}[n]
    # All tails use the same number of row tiles as the aligned path.
    factor = 2*2048*chunks*LAYERS/1e12
    padded = factor*info["coefficients"]
    proxy = factor*sum(k*out/rates[k] for k,out in shapes)
    budget = 12*2**30-sampled
    costs = {}
    for label,selected in seconds.items():
        room = selected-.03*current
        slack = room-proxy
        costs[label] = dict(transferred_s=selected, free_pack_proxy_saved_pct=100*(selected-proxy)/current,
                            required_stage_cut_pct=3*current/selected,
                            required_padded_tops_for_3pct=padded/room,
                            seconds_after_proxy_for_3pct=slack,
                            once_pack_logical_gbps_if_exposed=(
                                2*info["all_bytes"]/1e9/slack if slack>0 else None))
    return dict(info, padded_trillion_ops=padded, proxy_s=proxy,
                headroom_bytes=budget, fits_second_copy=info["all_bytes"] < budget,
                duplicate_layers_at_most=(budget-1)//info["layer_bytes"],
                one_pack_read_write_bytes=2*info["all_bytes"],
                per_chunk_pack_read_write_bytes=2*chunks*info["all_bytes"], cases=costs)


def report():
    budget = RESEARCH/"ProjectAmdahl/budget.py"
    pinned(budget, "6f67855c932ba3dd8cebee8a4149247ab92f8e0197d4645ddb2a2bc361e08e91")
    b = runpy.run_path(str(budget))
    arithmetic = json.loads(pinned(RESEARCH/"ProjectArithmeticRates/report.json",
                                   "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146"))
    ac = json.loads(pinned(DOC/"verified.json",
                          "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246"))
    need(ac["plan"] == arithmetic["ac_plan"], "AC plan")
    rates = {k:arithmetic["fastest_by_class"][name]["useful_tops"]
             for k,name in ((5120,"proj5120"), (17408,"down17408"))}
    shape = roles()
    out = {}
    for size in ("8192","32704"):
        def trace(name):
            key = b["EV"]+"tail-"+size+"/"+name
            return json.loads(pinned(ROOT/key, b["INPUTS"][key]))
        prof = trace("verified.json")
        rows = trace(f"records/dictionary-gpu-{size}.metal.json")["rows"]
        control = ac["lengths"][size]
        current = control["mean_s"]["current"]
        peak = ceil(control["peak_gib"]["current"]*2**30)
        union = b["union"]
        full = union(rows)
        need(full == round(prof["gpu"]["covered_s"]*1e9), "changed command union")
        scale = current/prof["profile_s"]/1e9
        cases = {}
        for scope, stages, names in (("ffn_projections",{7,9},("gate","up","down")),
                                     ("all_projections",{1,5,7,9},shape)):
            seconds = dict(exclusive=scale*(full-union(r for r in rows if r[2] not in stages)),
                           inclusive=scale*union(r for r in rows if r[2] in stages))
            cases[scope] = scenario([shape[k] for k in names], int(size), current, peak, seconds, rates)
        out[size] = dict(current_s=current, need_30_s=current-control["target30_s"],
                         need_60_s=current-control["target60_s"], **cases)
    return dict(scope="Static footprint and conditional proxy sensitivity only. No measured layout speed.",
                address_regions_128B_original_vs_packed=dict(
                    gate=segments(*shape["gate"]), fused_gate_up=segments(*shape["gate"],True),
                    down=segments(*shape["down"])), rate_proxy_tops=rates, lengths=out)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
