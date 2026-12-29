"""Read published summaries only. Optional native source check, always model-free."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"step.py"))
need,charge=S["need"],S["charge"]
ROOT=HERE.parents[1]
PINS={
    "sustained-8192-01":"e5abb80a9c34680ed67d59504c6283123f60e815de1aa7b303965bad1606e4e2",
    "w-generation-32704-01":"772b5fc369841a4cafccd6c3eeb2bee282dfb89c5b34e5f35a5d9c0b9ac7fb53",
    "sharedk32-32704-01":"ece8a3df93b08b6fb9da5859ac6108289e87027af9bf7e16fe5db195e1ac30a5",
    "inventory-32704-01":"77a79d76313457efed03f149b93d4f714feed3331a02f3912b6b40b5932e130c"
}


def pinned(path,digest):
    need(path.resolve(strict=True)==path and path.stat().st_size < 1<<20,"path")
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==digest,"control drift")
    return raw.decode()


def controls():
    s,w,k,inv=[json.loads(pinned(ROOT/"docs/prefill/project-cycle2/evidence"/name/"verified.json",pin))
               for name,pin in PINS.items()]
    s,w,k=s["summary"],w["summary"],k["summary"]
    need(s["complete"] and s["functional_screen"] and
         s["final_kv_bytes"]==charge("8k-g64")["committed"] and
         not s["paired_p95_established"],"8K control")
    need(w["complete"] and w["paired_p95_established"] and not w["target_met"] and
         w["matched_active_states"]==400 and w["exact_loaded_all"]==200,"32K control")
    need(inv["complete"] and inv["inventory_verified"] and inv["whole_device_bound_bytes"] is None
         and k["observations_complete"] and k["exact"]==k["tasks"]==24,"K32 control")
    ledger=HERE.parent/"ProjectSharedKeys/ledger.py"
    pinned(ledger,"4c008603371b177cfb8a2edf1bbba84876895b9ab7d4706b01d3424fb16badcc")
    one=runpy.run_path(str(ledger))["plan"](8)
    need(one["retained_bytes"]==charge("32k-k32",chat=True)["held"]
         and one["max_required_bytes"]==k["max_admission"]==
         charge("32k-k32",old=0,chat=True)["kv_peak"],"K32 allocation")
    tail=w["from_intended_arrival"]
    return dict(sustained_8k_retained=s["final_kv_bytes"],warm_32k_p95_ms=[
        tail["reference"]["p95_ms"],tail["agents"]["p95_ms"]],
        warm_32k_loaded_correct_of_300=w["exact_loaded_all"],
        k32_exact_of_24=k["exact"],k32_deferrals=k["deferrals"],
        k32_cancel_retry=k["cancelled_retried"],k32_serial_max=k["max_admission"])


def native(root):
    engine=root/"Sources/OscillaEngine"
    metal=pinned(engine/"Metal/MetalBackend.mm","ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16")
    argmax=pinned(root/"Sources/OscillaKernels/Metal/Argmax.metal.swift",
                  "33221b25d34c8395ede120f9d2e9576f9c6533f33008407029b967e167320ea2")
    cpp=pinned(engine/"Engine.cpp","855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d")
    reader=pinned(root/"Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift",
                  "467c01c1d21e64d20379d68589c22b065f53fb9601737649eacc1890a5f9ac1c")
    need("m->projectDecoding = true;" in cpp and "branches[agent] = branch" in reader and
         "token_ring[uint(params.w)] = params.z >= 0 ? uint(params.z) : idx;" in argmax and
         all(x in metal for x in ("unsigned ring = 3;", "Ref input(tokens, 4*s);",
             "p->next = (s+1) % ring;", "parameters = allocate(ring*256);",
             "tokens = allocate(ring*4); results = allocate(ring*4);",
             "Ref(results,4*s),PARAM(vocab),tokens,PARAM(position)")),"ring layout")
    # Symbols, not actual model IDs. Even if we supplied B's input first,
    # running A's argmax overwrites B's still-unconsumed token at slot 1.
    ring=["a.seed","b.seed",None]
    ring[(0+1)%3]="a.result"
    need(ring[1]!="b.seed","feedback collision")
    return "slot-1 input replaced in naive shared-ring simulation"


def report():
    return dict(unit="bytes",published_serial_controls=controls(),dispatch_allowed=False,
        assumed_paired_replacements={p:charge(p) for p in S["PROFILES"]},
        shared_with_old_chat={p:charge(p,chat=True)["kv_peak"] for p in S["PROFILES"]},
        unshared_two_fresh={p:charge(p,shared=False,old=0)["kv_peak"] for p in S["PROFILES"]})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="optional matching public source checkout")
    args=parser.parse_args()
    result=report()
    if args.root: result["native"]=native(args.root.resolve(strict=True))
    print(json.dumps(result,indent=2,sort_keys=True))
