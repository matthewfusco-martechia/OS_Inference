"""Reconstruct the OS Inference research catalog without running a model.

The registration belongs to each individual study. This is the subsequent
review ledger and content inventory. Rebuild only when recording a decision.
A digest detects drift relative to a trusted copy. It is not a signature.
"""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path
import re
import runpy
import tempfile

here = Path(__file__).resolve().parent
docs = here.parents[1]/"docs/prefill"
root = docs/"project-cycle"
store = root/"evidence"


@lru_cache(maxsize=None)
def lib(script):
    return runpy.run_path(str(here/(script+".py")))


base = lib("evidence")
check,parse,compact,encode = (base[k] for k in ("check","parse","compact","encode"))
device = base["classic"]["HOST"]
research = "Qwen3-14B 4-bit 128K, 4-bit KV, 2,048 balanced step"
mac = "Aligned Qwen3 models, standard Mac acceptance profile"
gpu = "Synthetic Metal arithmetic or attention, no model loaded"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def read(f):
    return parse(f.read_bytes())


def require(actual,expected,name):
    check(compact(actual)==compact(expected),"failed independent replay for "+name)


def inventory(path):
    records = {}
    paths = [path] if path.is_file() else sorted(path.rglob("*"))
    for f in paths:
        check(not f.is_symlink(),"link under evidence")
        if f.is_dir():
            continue
        check(f.suffix in (".json",".jsonl") and f.stat().st_size<16<<20,"unexpected evidence file")
        raw = f.read_bytes()
        check(not re.search(rb"/(?:Users|private|var|home)/|@oscilla\.|-----BEGIN |(?:AKIA|ASIA)[A-Z0-9]{16}",raw),
              "unreviewed path or credential")
        records[str(f.relative_to(store))] = sha256(raw).hexdigest()
    check(records,"empty inventory")
    return records


def elapsed(path, seen=None):
    if seen is None:
        seen = set()
    if path.is_file():
        return read(path)["elapsed_s"] if path.name=="precision-rejected.json" else None
    total = 0.
    # These mutually exclusive sources record wall time of the process or the
    # measured operation. Queue time, preparation and CPU replay are excluded.
    for f in path.rglob("*.json"):
        if path.name.startswith(("ready-","anchor-","stop-")) and re.fullmatch(r"0[0-9]\.json",f.name):
            pin = digest(f)
            if pin not in seen:
                seen.add(pin)
                total += read(f)["elapsed_ns"]*1e-9
            continue
        if not (f.name.endswith((".trace.json",".capture.json",".clock.json")) or
                f.name in ("clock.json","trace.json") or
                f.name == "observations.json" and path.name.startswith("vectors-") or
                f.name.endswith(".result.json") and path.name in ("recall","recall-fresh","positions","positions-incomplete","labels-01")):
            continue
        pin = digest(f)
        if pin in seen:
            continue
        seen.add(pin)
        t = read(f)
        if f.name == "observations.json":
            total += t["capture_clock"]["elapsed_s"]+t["bench_clock"]["elapsed_s"]
        elif "elapsed_s" in t:
            total += t["elapsed_s"]
        elif "elapsed_ns" in t and path.name=="adjacent-01":
            total += t["elapsed_ns"]*1e-9
        elif "end_uptime_s" in t:
            total += t["end_uptime_s"]-t["start_uptime_s"]
    return round(total,3) if total else None


def decide(records,name,route,revision,owner,question,control,decision,detail,profile=research):
    check(name not in records and decision in ("keep control","retire","revise","continue","blocked","reference"),
          "unrecognized decision")
    path = store/name
    data = inventory(path)
    records[name] = dict(owner=owner,study=route,source=revision,device="M5 Pro",profile=profile,
                         question=question,control=control,decision=decision,rationale=detail,
                         evidence="evidence/"+name,recorded_s=elapsed(path),
                         inventory_sha256=sha256(encode(data)).hexdigest(),record_count=len(data))


def controls(tokenizer,tok):
    earlier = read(docs/"scheduling/m5/summary.json")
    original = read(docs/"project-verification/scheduling.json")
    require(lib("schedule_diagnostic")["replay"](tok),original,"archived task quality")
    m4 = read(docs/"scheduling/m4-plan.json")
    check(len(m4["jobs"])==24,"M4 plan")
    return dict(stock_mac="docs/M1-acceptance.md",profile_sha256=base["classic"]["work"]["prior"]["PROFILE"],
                token_manifest_sha256=base["classic"]["verify"]["MANIFEST_PIN"],measurements=earlier["lengths"],
                previous_scheduling_revision=original["revision"],earlier_scope=earlier["scope"],
                aws=dict(device="AWS M4",status="pending",scheduled_conditions=len(m4["jobs"]),
                         plan_sha256=digest(docs/"scheduling/m4-plan.json"),new_rentals=0),
                device=device)


def native(records):
    def call(key,sub,name,pin):
        value = lib("../first_read/"+key)[sub](store/name/"records",pin)
        require(value,read(store/name/"verified.json"),name)
        return value

    account = "rejected-profile"
    raw = read(store/account/"accounting.json")
    require(lib("../first_read/project_gpu_account")["accounting"](store/account,raw["pin"],exported=True),raw,account)
    decide(records,account,"GPU diagnostics","80ffa66","Performance",
           "Can the original synchronized trace support a timing claim?","Clean dictionary reads",
           "retire","The 8K monitor ended with an all-zero sample and the 32K diagnostic exceeded the memory budget.")
    for n,pin in ((8192,"bb3cf762c172cf3fca4bb3e0c5b80fbf47c78a351577ed1bc2383c534fcd3ef4"),
                  (32704,"d3e1f75bda07615f069bf31442c5636c3217a649a78bd83050f6bf6338c6bc41")):
        name = "tail-"+str(n)
        v = call("project_tail_run","verify",name,pin)
        check(v["matched_predictions"]==64,"profile reference")
        decide(records,name,"GPU commands","059b1ef","Performance",
               "Where does the first read spend command time?","Same dictionary, clean engine",
               "reference","One clean pair. Attribute work by command group and keep timing separate.")
    require(lib("../first_read/project_throughput")["report"](store),read(store/"throughput.json"),"arithmetic")
    decide(records,"throughput.json","Operation count","2fd6d14","Performance",
           "Can one operation account for the gap?","Bounded 39-layer profiles","reference",
           "Even doubling projection and attention speed together falls short in the fixed-cost model.")
    h = call("project_hot_run","verify","hot-01","597a29fd1c5bb1539d33f23aa376c83887c9c0559c2f3ecd897de91ec81f45a2")
    check(all(not v["local_signal"] for v in h["by_shape"].values()),"hot probe decision changed")
    decide(records,"hot-01","Six shapes","48c954c","Performance",
           "Does persistent FP32 accumulation beat the installed cooperative helper?",
           "Eight paired repetitions per synthetic shape","retire",
           "No shape crossed the predeclared three percent and six-of-eight test.",gpu)
    target = lib("../first_read/project_backend_budget")["report"](store)
    require(target,read(store/"backend-budget.json"),"backend decision")
    decide(records,"backend-budget.json","Backend targets","d89bd4c","Performance",
           "How fast would a backend spanning projections and attention have to be?",
           "Clean AC dictionary runs and battery targets","reference",
           "The weighted synthetic rates are below the modeled 30% threshold at both lengths.")
    name = "collective-01"
    collective = lib("../first_read/project_collective_run")["verify"](store/name/"records",
        "290bca4323a2fc3d09b6866406ac78bfddedf51208698a17a688d5209beb1a6c")
    require(collective,read(store/name/"verified.json"),"cooperative tensor backend")
    check(collective["checked_words"]==796917760 and collective["measurements"]==96 and
          all(not result["proceed_to_operator_test"] for result in collective["lengths"].values()),
          "unexpected collective decision")
    decide(records,name,"Cooperative tensor backend","5c1f13f","Performance",
           "Can four SIMD groups reach the combined arithmetic threshold?",
           "Six synthetic shapes, matched helper and eight reversed timing pairs","retire",
           "All FP32 words matched. The candidate missed the rate and paired-win gates at both lengths.",gpu)
    q = lib("../../Research/ProjectSquare/run")
    path = store/"square-01"
    v = q["verify"](path/"records","947c025f9d8a583b1e26b6af9632262a2f9c919e053761b888aded02f62d4b3d")
    require(v,read(path/"verified.json"),"Metal square arithmetic")
    check(v["checked_words"]==230686720 and v["measurements"]==32 and
          not any(y["proceed_to_operator_test"] for y in v["lengths"].values()),"square gate")
    check(digest(store/"backend-budget.json")==q["BUDGET"] and
          digest(store/"collective-01/records/trials.jsonl")==q["PRIOR"],"prior arithmetic references")
    decide(records,path.name,"One-group square tile","26faafd","Performance",
           "Does changing each group from a strip to a square improve projection rates enough?",
           "Shared K16 panels with identical cooperative loads and 8 timing pairs per shape","retire",
           "Four paired wins out of eight on each shape. The measured rates miss both thresholds.",gpu)
    budget = lib("../first_read/project_frag_budget")["model"](store)
    require(budget,read(store/"ffn-budget.json"),"down projection opportunity")
    decide(records,"ffn-budget.json","Feed-forward estimate","5bff29f","Performance",
           "How much useful time is spent in down projection?",
           "Matched feed-forward command intervals and synthetic arithmetic probe","reference",
           "The hottest isolated rate gives a scenario only. Full prompts have different working sets.")
    if (store/"frag-02").exists():
        name = "frag-02"
        v = lib("../first_read/project_frag_probe")["replay"](store/name,
            "73e8cd4f8fd9eff0878105fce71a3d2fc74be412b1a6b86a224c8f15f7e71c52")
        require(v,read(store/name/"verified.json"),"synthetic activation handoff")
        check(v["trials"]==216 and not v["eligible_for_release"],"unexpected synthetic scope")
        advance = [n for n,r in v["lengths"].items() if r["advance"]]
        decide(records,name,"Activation handoff","2d72748","Performance",
               "Does storing activations in the next kernel’s layout shorten the combined computation?",
               "Matched fused control at both lengths and separate 8K products",
               "continue" if advance else "retire",
               "Eligible for an end-to-end trial at "+", ".join(advance)+"." if advance else
               "No length passed all synthetic timing checks.",gpu)
    if (store/"group-01").exists():
        name = "group-01"
        v = lib("grouped_decode_run")["replay"](store/name,
            "f786e91cf54e4c2cf028d335b9c1d66c8d876b2241f269dffde8ac1c2f0b05e8")
        require(v,read(store/name/"verified.json"),"grouped attention")
        check(v["registered_cases"]==24 and not v["eligible_for_release"],"unexpected grouped scope")
        decide(records,name,"Grouped decode","a81641f","Performance",
               "Do overlapping users benefit from a single shared attention read?",
               "Separate grid rows with identical storage and a contiguous one-query oracle",
               "continue" if v["next_tests"] else "retire",
               "Screen of a single layer under synthetic load. Timing excludes CPU staging.",gpu)
    for n,pin in ((8192,"f26ea42b70a4a7178ee41a0a3ca141906acd00b451d5f0f5e35d1b6cf663a400"),
                  (32704,"d80615f57d6f1e372bad62dea601f4a19cab51c26d7d959994a26fcb51857137")):
        name = f"vectors-{n}"
        if not (store/name).exists():
            continue
        v = lib("../../Research/ProjectVectorCheck/check")["replay"](store/name/"records",pin)
        require(v,read(store/name/"verified.json"),"native attention replay")
        check(v["prompt"]==n and v["sessions"]==4 and not v["release_qualified"],"native scope")
        decide(records,name,"Captured attention","ffac8b6","Performance",
               "Does grouping improve a first decode step on captured model activations?",
               "One layer with four sequential captures including slot replacement, two grids and native oracles",
               "continue" if v["local_signal"] else "retire",
               "GPU time excludes packing and execution of the rest of the model. Test scheduling separately.")
    name = "lookahead-01"
    probe = lib("../../Research/ProjectLookahead/lookahead")["replay"](store/name,
        "a479b546575914d485fd8b5c470f41baee99548a6817f7a4a55b86713f030fb9")
    require(probe,read(store/name/"verified.json"),"resident lookahead")
    check(probe["exact"] and not probe["advance_to_first_reads"] and probe["short_fallbacks"]==3
          and probe["trials"]==288 and probe["lengths"]["32704"]["vs_resident"]["lookahead"]["faster_rounds"]==0,
          "lookahead decision changed")
    decide(records,name,"Attention lookahead","8c1e08f","Performance",
           "Does interleaving computation of the next attention scores reduce 32K duration?",
           "Installed resident kernel, same conversion, BF16 oracle, 18 synchronized shapes",
           "retire","The candidate lost every 32K pair. It failed the 10% synthetic gate.",gpu)
    layout = store/"layout-01"
    micro = lib("../first_read/project_panel_probe")["replay"]((layout/"probe.jsonl").read_bytes())
    require(micro,read(layout/"verified.json"),"panel shapes")
    check(micro["exact"] and micro["shapes"]==18,"layout arithmetic")
    decide(records,"layout-01","Attention layout","980f437","Performance",
           "Can panel-major expansion reduce historical attention time?",
           "Resident layout and MLX causal reference","reference",
           "All shapes were exact. Only a whole-document comparison can qualify this layout.",gpu)
    for n,pin in ((8192,"f5504f6adb67b18243c9ea10eb1734a1185c8549f2a411b2e189afd4d1ece65e"),
                  (32704,"5280596db6fb40e26fc04a6424b590089f7b5a9d4a2711a97d54b5e5812e01ec")):
        name = "epilogue-"+str(n)
        if not (store/name).exists():
            continue
        v = call("project_residual_run","verify",name,pin)
        decision = "continue" if v["eligible_for_repetition"] else "retire"
        decide(records,name,"Residual write","55402c9","Performance",
               "Does removing one intermediate write reduce the complete request?",
               v["matched_control"]+" and installed settings",decision,
               "Screen only. Both timed documents must beat the matched and installed controls.")
    name = "adjacent-01"
    if (store/name).exists():
        path = store/name
        v = lib("../../Research/ProjectAdjacent/adjacent")["replay"](
            path,"c263ddc0ce79364ff1a1093662eae11ce246482264f2a34cb89c9cc607b570d5",
            "4b99120bf088a1ff25fd03d8a0d76113411c52222e5c3186332bb253ad8a4724")
        require(v,read(path/"verified.json"),name)
        check(v["exact"] and not v["advance_to_first_reads"] and not v["failures"]
              and v["shapes"]==18 and v["trials"]==288,"pairing screen")
        decide(records,name,"Query block sharing","3a64f7b","Performance",
               "Can neighboring query blocks share a BF16 tile without changing the arithmetic?",
               "Resident attention, 15 long shapes, three short fallbacks, eight pairs each",
               "retire","All shapes reproduced exact output. No adjacent pair beat the matched control.",gpu)
    if (store/"panels").exists():
        v = call("project_panel_run","verify","panels",
                 "5521b8ddd801a3a7aa934abc5304ebf64edffa317b7180a699963338747e318a")
        eligible = v.get("eligible_for_repetition",False)
        decide(records,"panels","Full panel comparison","980f437","Performance",
               "Does the attention-layout result survive a full 32K request?","Resident-fused on both documents",
               "continue" if eligible else "keep control","The full-request outcome takes precedence over microseconds.")


def guard(records):
    name = "guard-offline"
    p = store/name
    checks = read(p/"storage.json")
    check(digest(p/"storage.json")==digest(p/"storage-parallel.json")==
          "1deb480b9609d87716da00308135ba1d3dc04f38f78d92c4a639d54a4af70b17","storage suite changed")
    check(checks["keys"]=="synthetic" and len(checks["checks"])==checks["passed"]==96,"archive tests")
    observed = [parse(b) for b in (p/"simulated.jsonl").read_bytes().splitlines()]
    wanted = []
    for n in (8192,32704):
        for mode in ("matching","disjoint"):
            common = (6144 if n==8192 else 30660) if mode=="matching" else 0
            rounded = lambda rows: (rows+511)//512*512
            for count in (1,2,4,8):
                size = (rounded(common)+count*rounded(n-common+64))*46080
                wanted.append(dict(tokens=n,sessions=count,mode=mode,kv_bytes=size,
                                   with_chat_reserve_bytes=size+2560*46080))
    require(observed,wanted,"admission and rounding")
    decide(records,name,"Storage checks","32e6b3b17b69e7575e9b793b388c6d5a978afe4d","Memory",
           "Do interrupted reads, revoked writes and failed deletion retries leave a safe state?",
           "Synthetic key providers, same 96 checks for each fingerprint implementation","continue",
           "The signed application still needs key access, owner lifecycle and pending deletion recovery.",
           "Synthetic storage and simulated KV only")


def previous_backends(tokenizer):
    """Reproduce both scoring rules on the same 32 trials, independent of this cycle."""
    path = docs/"m5-backends"
    folder = path/"backends"
    pin = "6e0f908177b19f3bf200540ab47a1242db817ffb34b14c1ffc56f863581dd505"
    args = Namespace(archive=folder,tokenizer=tokenizer,report=None,
                     dictionary=Path("/usr/share/dict/web2"),plan_sha256=pin)
    verified = lib("../first_read/backend_verify")["verify"](args)
    scored = lib("../first_read/backend_positions")["analyze"](folder)
    check(digest(folder/"verified.json")=="6581451f970541a6688051a411fd7b5b0d33da166d5f1b1b029a40e78e79666f"
          and digest(path/"positions.json")=="6ec01f9000535fd20c9be025b05f5329ff27fed0d80cfe758155cb4a445d7195",
          "historical comparisons changed")
    require(verified,read(folder/"verified.json"),"backend verification")
    require(json.loads(json.dumps(scored)),read(path/"positions.json"),"alternate scorer")
    totals = {}
    for arm in ("original","os","mlx","llama"):
        short, long = pair = [scored["lengths"][n][arm] for n in (8192,32704)]
        totals[arm] = dict(short_s=short["mean_s"],long_s=long["mean_s"],
                           legacy=sum(x["legacy_of_21"] for x in pair),
                           positional=sum(x["positional_of_21"] for x in pair),
                           exact=sum(x["strict_answers_of_4"] for x in pair),
                           fastest=sum(x["win_count"] for x in pair))
    return dict(totals=totals,plan_sha256=pin,trial_count=verified["trials"],
                predictions=verified["predictions"],documents=verified["prompts"])


def independent(tokenizer):
    cross = lib("cycle_crosscheck")
    trials = {}
    for f in sorted(store.glob("*/registry.json")):
        meta = read(f)
        if "kind" in meta or special(f.parent.name):
            continue
        root = f.parent
        primary = read(root/"project.json")
        n, = (k for k,v in primary["lengths"].items() if v["complete_requests"])
        orig = primary["lengths"][n]
        dirs = [root/p for p in meta["phases"] if "-chat-" not in p]
        checked = cross["crosscheck"](dirs,primary["evidence_sha256"],tokenizer)
        for key in ("matched_ids","matching_caches","samples"):
            check(checked[key]==orig[key],"cross-check "+key)
        check(checked["missed"]==orig["missed_polls"] and
              checked["sampled_peak_gib"]==orig["sampled_peak_bytes"]/2**30,"cross-check resident values")
        for case,facts in checked["quality_controls"].items():
            score = orig["fresh_quality"][case]
            check(score["exact"]==facts["exact"] and sum(score["correct"].values())==facts["correct"] and
                  score["correct"]["private"]==facts["private_at_position"],
                  "independent fresh scoring")
        trials[root.name] = dict(evidence_sha256=checked["evidence_sha256"],
                                 comparisons=checked["nonfresh_pairs"],matched_ids=checked["matched_ids"],
                                 private_present={k:v["private_present"] for k,v in checked["quality_controls"].items()},
                                 restart_visits={k:r["launches"] for k,r in checked["phases"].items()
                                                 if "launches" in r})
    # A second implementation uses actual fixture IDs, an independent slot
    # ledger and the measured branch records. Keep historical pilots separate.
    history = lib("history_replay")
    work = base["classic"]["work"]
    with tempfile.TemporaryDirectory() as tmp:
        fixtures = Path(tmp)/"fixtures"
        work["materialize"](work["tokenizer"](tokenizer),fixtures)
        for name in trials:
            if not re.fullmatch("v[0-9]+-(8192|32704)",name):
                continue
            path = store/name
            stamp = digest(path/"registry.json")
            snap = history["sealed"](fixtures,path,history["BUNDLES"].get(name,stamp))
            check(snap["evidence_sha256"]==trials[name]["evidence_sha256"] and
                  snap["matched_ids"]==trials[name]["matched_ids"] and
                  snap["matching_caches"]==trials[name]["comparisons"],"independent history check")
            trials[name]["history"] = {k:snap[k] for k in
                ("measured_phases","cancellations","scope_rejections","max_planned_kv_mib",
                 "default_limit_exceeded_at_recorded_state","fixture_intervals","scope")}
    return dict(classic=trials,battery_schedule=cross["legacy"](docs),
                prior_backends=previous_backends(tokenizer))


def integration(records,tokenizer,tok):
    guard(records)
    for name,pin,decision,reason in (
        ("prototype","4e2e3e4493d1063f7f7f54141d179233b4acf1d6ce15ef0def1c2840f1258962","retire",
         "A full checkpoint read exceeded the single-reader memory ceiling. Power sources also changed."),
        ("bounded","7862eedee2a2048d4d10586b84aad144026ab5c753177755973f0885ee176e5f","revise",
         "A bounded fingerprint removed the large spike. Stronger lease and admission checks followed.")):
        path = store/name
        base["verify"](path,tokenizer,pin)
        rev = read(path/"registry.json")["source_revision"]
        decide(records,name,"Early project pilot",rev,"Memory","Can public KV survive a restart and agent changes?",
               "Independent fresh and live readers, exact IDs and active KV",decision,reason)
    for path in sorted(store.iterdir()):
        if not path.is_dir() or path.name in records or not (path/"registry.json").exists():
            continue
        header = read(path/"registry.json")
        rev = header["source_revision"]
        pin = digest(path/"registry.json")
        if "kind" not in header:
            base["verify"](path,tokenizer,pin)
            data = read(path/"project.json")
            check(data["status"]!="failed","failed classic parity")
            decide(records,path.name,"Project session",rev,"Memory",
                   "Do edit-safe reuse and separate private branches preserve fresh output?",
                   "Same binary and input with no retained state","revise",
                   "Inspect task failures independently. Synthetic controls cannot qualify a signed app.")
        else:
            v = lib("pack_trial")["verify"](path,pin,tokenizer)
            question,control = {
                "ceiling":("Can an ordinary 2.5 GiB reader safely replace a live history?",
                           "Fresh reads, a one-token edit boundary, explicit chat release and full reset"),
                "interruption":("Can an agent resume exactly after serving chat during generation?",
                                "Matched prearranged token positions, serial, interrupted and cancelled"),
                "layers":("Can the first prefill yield sooner?","First complete chunk and chat alone"),
                "arrivals":("Can interruption preserve interactive latency?","Chat alone at identical model settings"),
                "scaling":("How many independent branches can one prefix support?","Serial release and retained independent sessions"),
                "restart":("Can verification costs fall without changing the stored state?","Serial hashing of every input"),
                "boundary":("Does one uncached token after a full prefix preserve the short-turn path?",
                            "Fresh replay, live conversation and width-change fallback")}[header["kind"]]
            judgment,why = "revise","Research scope only. Review timings, admission and task scores."
            if header["kind"]=="restart":
                if v["eligible_for_next_screen"]:
                    judgment,why = "continue","All six same-archive pairs cleared the screen. Require a separate cold-start trial."
                else:
                    why = ("At least one control or replay answer is wrong. Preserve the timing data only."
                           if v["correct_tasks"]!=len(v["trials"]) else
                           "The paired time or memory rule did not clear. Retain serial verification.")
            elif header["kind"]=="arrivals":
                rule = v["decision"]
                if v["study"]=="screen" and rule["selected"] is not None:
                    judgment,why = "continue","Confirm the selected "+rule["selected"]+"-layer interval on matched arrivals."
                elif v["study"]!="screen":
                    judgment,why = (("continue","The prespecified loaded p95 and parity rule passed. Repeat on another workload.")
                                    if rule["p95_gate"] else
                                    ("revise","The loaded tail-latency, parity or sampling rule did not pass. Keep experimental."))
            elif header["kind"]=="ceiling":
                if v["deferred"]:
                    why = "Deferrals preserved prior branches. A separate process memory check is required."
                else:
                    judgment,why = "reference","All requests fit the normal KV budget under the given synthetic mix."
            decide(records,path.name,header["kind"],rev,"Scheduling" if header["kind"] in ("layers","arrivals","interruption")
                   else "Memory",question,control,judgment,why)
    for name in ("stock-suite.json","stock-v6.json","stock-v7.json","stock-v9.json"):
        p = store/name
        if p.exists():
            suite = read(p)
            v = lib("stock_suite")["replay"](suite)
            check(v["distinct_tests_passed_across_both"]==144,"missing regression cases")
            decide(records,name,"Stock suite",suite["revision"],"Verification",
                   "Did every test run, including skipped model-dependent checks?","Strict build and separate full kernel repeat",
                   "reference","Mixed-precision development layouts had differences. Keep them excluded.",mac)
    for tag in ("v7","v9"):
        p = store/f"quick-{tag}.json"
        if not p.exists():
            continue
        value = read(p)
        check_read = lib("quick_check")["replay"](value,read(store/f"stock-{tag}.json"))
        decide(records,p.name,"Warm command",value["revision"],"Verification",
               "Does the default strict command finish inside 10 minutes on a built checkout?",
               "Unchanged check.sh, same 4B / 14B summaries and direct IDs as the expanded suite",
               "reference" if check_read["within_budget"] else "blocked",
               "Incremental build only. Slow and model-dependent checks are accounted for separately.",mac)
    ios = store/"ios-v7.json"
    check(digest(ios)=="3d8da0ed23fc666f367717a829b38dc94680a919f67f0705ade3f414cd65766b","changed iOS compile")
    compile_info = read(ios)
    lib("ios_build")["replay"](compile_info)
    decide(records,ios.name,"Generic iOS build",compile_info["revision"],"Verification",
           "Do the C++ engine and Swift library compile for arm64 iOS?",
           "Generic Release target, signing disabled","reference",
           "Compile only. SDK and compiler warnings are in the build record. No installation or phone run.",
           "Arm64 iOS, no model execution")
    ios9 = store/"ios-v9.json"
    if ios9.is_file():
        compile_info = read(ios9)
        check(compile_info["revision"]=="888664cc3d97e8681d0f29c0c21ce7994b4ffa1b","different public patch")
        lib("ios_build")["replay"](compile_info)
        decide(records,ios9.name,"Generic iOS build",compile_info["revision"],"Verification",
               "Does the public-base patch compile on arm64 iOS?",
               "Generic Release target, signing disabled","reference",
               "Unsigned compile for the standard library only. Project sessions use their isolated host.",
               "Arm64 iOS, no model execution")
    receipt = store/"stream-check.json"
    check(digest(receipt)=="ee0dcf549925e6ebe2ca957a1ab4e042fc4d02edc357c3127ea34f50642e766e","stream check changed")
    streamed = read(receipt)
    v8 = store/"v8.registration.json"
    result = streamed["receipt"]
    check(streamed["sidecar_sha256"]==digest(v8) and read(v8)["binary_sha256"]==streamed["probe_sha256"]
          and sum(streamed["python_cases"])==31 and result["agent_active"]==2051 and result["chat_active"]==42
          and result["service_rows"]==[1025,1025] and result["state_checks"]==6 and
          len(result["agent_ids"])==len(result["chat_ids"])==2,"incomplete callback controls")
    decide(records,receipt.name,"Project-only integration",streamed["revision"],"Verification",
           "Can the host distinguish an intentional stop from cancelled private output?",
           "Short direct controls and two agent interruptions","reference",
           "Six post-turn active cache checks passed in the probe. Offline replay verifies the saved receipt.")
    receipt = store/"admission-check.json"
    check(digest(receipt)=="7e68898acf71567412fb24f6ea377d4f626ef48eea5a158b8e40327244371943",
          "admission contract changed")
    r = read(receipt)
    identity = store/"v9.registration.json"
    check(r["sidecar_sha256"]==digest(identity) and read(identity)["binary_sha256"]==r["binary_sha256"]
          and r["storage_sha256"]=="1deb480b9609d87716da00308135ba1d3dc04f38f78d92c4a639d54a4af70b17",
          "different binary or storage validation")
    require(r["contract"],result,"prior stream contracts")
    for key in ("base","python_cases","passed"):
        require(r[key],streamed[key],key)
    cap = r["capacity"]
    check(cap["ceiling_bytes"]==cap["edge_bytes"]==225<<20 and cap["deferred"]==5 and
          cap["refused_callbacks"]==0 and cap["seed_bytes"]*2==cap["ceiling_bytes"] and
          cap["chat_and_seed_bytes"]==135<<20 and cap["service_rows"]==[1025] and
          cap["direct_ids"]==cap["nested_ids"]==result["chat_ids"] and
          all(cap[k]==result[k] for k in ("chat_sha256","agent_sha256")),"chat at the limit")
    iso = r["isolation"]
    original = {x["case"]:x for x in (parse(line) for line in
        (store/"v4-8192/8192-controls/results.jsonl").read_bytes().splitlines())}
    before = [original[k]["cache_sha256"] for k in ("agent_a","agent_b","chat")]
    control = original["baseline"]
    check(iso["foreign_rejected"] and iso["cancelled_after_seal"] and iso["restored_tokens"]==2048 and
          iso["shared_tokens"]==6144 and iso["active_tokens"]==8255 and iso["private_boundary"]==8191 and
          iso["control_ids"]==iso["retry_ids"]==control["ids"] and iso["prefill_ids"]==[] and
          iso["decode_ids"]==control["ids"][:4] and iso["control_sha256"]==control["cache_sha256"] and
          iso["before_sha256"]==iso["after_prefill_sha256"]==iso["after_decode_sha256"]==before and
          iso["after_retry_sha256"]==[control["cache_sha256"],*before[1:]],"branch rollback")
    decide(records,receipt.name,"Foreground reserve and cancellation",r["source"],"Verification",
           "Can chat use its reservation and does cancellation preserve all committed histories?",
           "Tight 225 MiB budget, 8K private replacements, 625f871 stream control and four archived digests",
           "continue","The two admission routes agree. A cancelled partial restore could be retried. "
           "Cancelled prefill and decode left all three slots unchanged. Signed host checks remain open.")
    registration_pins = {"v9":"a1c84d426679985b8315c7c83a711016cbcc8f6dd0b03e0b5e7f4524dd444dbb",
                         "v8":"8c6c78f52b7b1e9e130d4313e25d56a989f39f14259feab1904495ddf862028f",
                         "ceiling":"5e90349c5fd6c5aa5ec728a44059877ff15d1541ab776e8b80e9faa2f3007656","v6":"533d32853afbd96dba200d57c9eb2484805f9959e07af40965417165e7f5555e",
                         "v7par":"b5a4a01b20e8047039480a9188a3de4e9c123560fa1ad48d12108033dc98abdd",
                         "v7":"90f61d8f38a2feb1329b79673c8b7bffbb8f7232610ea4e696208dac8f2d88ce"}
    for p in sorted(store.glob("*.registration.json")):
        pilot = p.name.split(".")[0]
        phases = []
        for path in store.glob(pilot+"-*/registry.json"):
            meta = read(path)
            if "kind" not in meta:
                phases.extend(path.parent/n for n in meta["phases"])
        v = lib("registration")["replay"](p,registration_pins[pilot],phases)
        confirmation = store/(pilot+".verified.json")
        if confirmation.exists():
            # An offline check cannot reproduce checkpoint I/O. Rebuild the
            # exact expected receipt and bind it to every exported phase.
            require(read(confirmation),dict(v,checked_live_inputs=True),"live file verification")
            decide(records,confirmation.name,"Post-run input check",v["binary_sha256"],"Verification",
                   "Did the live check repeat the registered input identities?","Initial ten-file registration",
                   "reference",f'{len(phases)} phase plans. The receipt records an earlier live check. '
                   'Offline review compares its counters and digests.')
        if pilot=="ceiling":
            for plan in store.glob("ceiling-*/*/plan.json"):
                check(read(plan)["binary_sha256"]==v["binary_sha256"],"wrong admission probe")
        decide(records,p.name,"Model registration",v["binary_sha256"],"Verification",
               "Are the ten checkpoint inputs bound to this probe?","Frozen configuration and shards",
               "reference","Registration documents input identity. Timed paths carry the executable digest.")


def diagnostics(records,tokenizer):
    path = store/"precision-rejected.json"
    check(digest(path)=="483677fb6485c6e6f6cde898d6ce58a5a19ac3d7e2c80f7f39446883a15cc850","partial study receipt")
    rejected = read(path)
    runner = lib("kv_quality")
    old = runner["plan"]()
    check(rejected["new_plan"]==sha256(runner["encode"](old)).hexdigest(),"retry plan changed")
    old["runner"] = rejected["source"]
    check(sha256(runner["encode"](old)).hexdigest()==rejected["plan"]==rejected["sha256"]["plan.json"],
          "precision plans differ beyond capture code")
    decide(records,path.name,"Cache precision capture","b948fc5","Verification",
           "Can every request be audited under the original poll timing?",
           "Fixed station and project pairs, alternating 4-bit and BF16 caches","retire",
           "Four complete traces. Missing process exit confirmation at index 4. All results excluded. "
           "Recorded time covers completed traces only. The failed attempt has no accepted timing.",
           research+" versus BF16 KV")
    for f in sorted(store.glob("*/study.json")):
        path = f.parent
        hdr = read(f)
        v = lib("study_exports")["verify"](path,tokenizer,digest(f))
        kind = hdr["study"]
        profile = research
        decision = "reference"
        if kind=="wording":
            question = "Does changing only the output instruction rescue long retrieval?"
            control = "Same length, positions and records in two archived and two unseen reads"
            if v["decision"]=="retain_original":
                decision = "retire"
                detail = "Revised wording failed the held-out rule. Retain the original question and its scores."
            else:
                decision = "continue"
                detail = "Repeat with unseen inputs. Preserve the unchanged positional scorer."
        elif kind=="precision":
            question = "How much does KV arithmetic change 32K extraction?"
            control = "Eight stock CLI prompts, two precisions, counterbalanced order"
            profile = research+" versus BF16 KV, both including decode"
            check(v["trials"]==16 and v["swapouts"]==0 and v["archive4_matched_ids"]==128,
                  "incomplete precision control")
            check(not v["memory"]["16"]["sampled_below_12_gib"] and
                  v["by_workload"]["held_out"]["transitions"]["lost"]==2,"precision tradeoff")
            decision = "revise"
            detail = "Full BF16 improved several answers, lost two previously correct fields and exceeded the memory goal. "
            detail += "A different precision profile requires its own quality gate."
        elif kind=="heldout":
            question = "Does a separately built default CLI preserve short answers?"
            control = "Six frozen 96-ID streams including one reasoning question with two templates"
            detail = "Behavior of the default CLI only. This does not exercise a restored project."
            if v["comparison"]["matching_ids"]!=v["comparison"]["total_ids"] or v["comparison"]["regressions"]:
                decision = "blocked"
        elif kind=="aligned":
            profile = mac
            question = "Did the unmodified aligned comparison meet the approved Mac thresholds?"
            control = "Pinned MLX, five pairs per prompt, separate 32,768 input and a live follow-up"
            detail = "Apply only to these ordinary CLI binaries. Compressed project paths have different acceptance tests."
            if not v["stock_passed"]:
                decision = "blocked"
        else:
            raise ValueError("unknown diagnostic")
        decide(records,path.name,kind,hdr["source_revision"],"Verification",question,control,decision,detail,profile)


def match_costs(records,tokenizer):
    import csv
    import io
    m = lib("../../Research/ProjectLengthMix/mix")
    data = m["run"](tokenizer)
    name = "length-mix.json"
    check(digest(store/name)=="763029da51d7971e701fbdffd7cd2b78a6c91be1ee2506832f394eeeea858019",
          "length sensitivity run drift")
    require(data,read(store/name),"variable length")
    check(data["comparisons"]==1090 and not data["release_qualified"],"wrong layout scope")
    for x in data["layouts"]:
        check(x["ordered_distinct"]["total"]==240 and x["same_question"]["eligible"]==16,
              "ordered task count")
    note = "CPU geometry only. The number of eligible pairs depends on the prepared lengths and authorization."
    decide(records,name,"Variable private questions","98ebe68","Memory",
           "Can two independently worded questions share the same authorized project and fit?",
           "The 16 same-question pairs in each of four variants, compared with all ordered distinct pairs",
           "revise",note,research+" on CPU. Full matcher and budget sources from 888664c.")
    record = read(store/"capacity.json")
    binary = here.parents[1]
    check(record["test_sha256"]==digest(binary/"Research/ProjectCapacity/capacity.cpp") and
          all(digest(binary/"Sources/OscillaEngine"/f)==m["SOURCES"][f]
              for f in ("ProjectBudget.cpp","include/OscillaProjectBudget.h")),"planner source drift")
    rows = record["rows"]
    text = io.StringIO()
    writer = csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    check(sha256(text.getvalue().encode("ascii")).hexdigest()==record["stdout_sha256"]==
          "7533e0263d9d540492665d1d4bd26df96cf4114d35576a6ca0499a0ac6a04bf3","budget output")
    check(len(rows)==16 and all((int(x["agents"])<=2)==(x["slot_support"]=="v9")
                                for x in rows),"unsupported live branch count")
    for n,hit in ((8192,6144),(32704,30660)):
        row = next(r for r in rows if r["prompt_ids"]==str(n) and r["agents"]=="2" and r["old_chat_ids"]=="41")
        check(m["costs"](n,n,hit,hit)[2]==float(row["replace_and_reserve_mib"])*(1<<20),
              "cross-check: repeated request")
    decide(records,"capacity.json","Branch capacity","c9e0d0d","Memory",
           "Can the planner retain a private slot until its replacement commits and reserve room for chat?",
           "Two lengths, four branch counts and two chat sizes","reference",record["scope"],
           research+" in the 2.5 GiB KV planner. No inference.")


def group_metadata(records,tokenizer):
    path = store/"groups-native"
    if not path.exists():
        return
    module = lib("../../Research/ProjectG32Metal/probe")
    transform = module["g32"]
    pins = module["HERE"]
    index = path/"manifest.json"
    identity = digest(index)
    check(identity=="3c29db5f6d92484c5c8e9de8747b62a73f5e26aa60d4a8c8673e7629a45f388b","kernel manifest")
    require(read(index),dict(version=1,base=transform["REVISION"],transform=module["STAGE"],
        program=digest(pins/"probe.py"),inputs=transform["PINS"],outputs=transform["OUTPUTS"],
        files={"LongContext.hpp":transform["OUTPUTS"][transform["KERNEL"]],
               "expected.hpp":module["digest"](module["table"]()),
               "probe.mm":digest(pins/"probe.mm"),"build.sh":module["digest"](module["BUILD"].encode())}),
        "native G32 inputs")
    summary = module["verify"]((path/"result.json").read_bytes(),identity)
    require(summary,read(path/"verified.json"),"G32 Metal")
    decide(records,path.name,"Group-32 cache arithmetic","91d2595","Performance",
           "Can the native decoder preserve all declared numeric and storage invariants at half-width groups?",
           "Synthetic BF16 inputs, scalar checks, guards, independent and grouped attention first passes",
           "reference","This exercises the new cache layout only. The checkpoint and project storage are separate checks.",
           gpu)


    study = lib("../../Research/ProjectG32Check/g32")
    recipe = lib("../../Research/ProjectG32Host/stage")
    directory = store/"groups-calibration"
    name = directory.name
    for group in (32,64):
        base = directory/str(group)
        spec = read(base/"stage.json")
        headers = {
            "stage.py":digest(recipe["HERE"]/"stage.py"),
            "build.sh":digest(recipe["HERE"]/"build.sh"),
            "Probe.swift.in":digest(recipe["HERE"]/"Probe.swift.in")}
        if group==32:
            headers["ProjectG32Metal/stage.py"] = module["STAGE"]
        require(spec["generator"],headers,"G32 host generator")
        check(spec["input"]==recipe["STOCK"] and spec["source"]==transform["REVISION"] and
              spec["row_bytes"]=={32:51200,64:46080}[group],"source or capacity")
    runner = study["Study"](here.parents[1],tokenizer)
    pin = "51cc47eea26f442e606c191f30e76579bccf06f424c22e88f7be4d20b795e80c"
    plan = runner.registered(directory,pin)
    for group in ("32","64"):
        base = directory/group
        check(digest(base/"stage.json")==plan["stage"][group],"source manifest")
        check(digest(base/"build-inputs.json")==plan["build_inputs"][group],"release objects")
        require(read(base/"build-inputs.json")["objects"],dict(zip(study["OBJECTS"],plan["objects"],strict=True)),"linked objects")
    decide(records,name,"Group size comparison registration","69dfd79","Verification",
           "Can a 4-bit cache retain more answers below 12 GiB with twice the metadata?",
           "Change cache groups only. Keep lengths fixed. Compare rebuilt 64-channel groups to archived outputs.",
           "reference","One short pair and eight long pairs, using seen prompts. Each prediction arm is a new process.",
           research+" with group 64 versus group 32")
    data = store/"groups-comparison"
    if not data.exists():
        return
    require(read(data/"records/plan.json"),plan,"G32 live plan")
    v = runner.replay(data/"records",pin)
    require(v,read(data/"verified.json"),"live G32 replay")
    check(v["complete"] and v["processes"]==18 and v["archive_long_control_ids_verified"]==512 and
          not v["partial"] and not v["release_qualified"],"unverified G32 controls")
    eligible = v["eligible_for_unseen"]
    decide(records,data.name,"Use 32-channel affine4 KV","69dfd79","Verification",
           "Does a smaller quantization group improve extraction without losing any correct fields?",
           "One 8K and eight 32K pairs, all fresh. Rebuild G64 and check 64 predictions per prompt.",
           "continue" if eligible else "retire",
           ("Test on unseen input with a new registration. Preserve existing arithmetic for exact replay." if eligible
            else "The paired screen did not clear all quality and memory gates. Retain the control."),
           research+" with group 64 versus group 32")


def recall(records,tok):
    for name in ("recall","recall-fresh"):
        path = store/name
        if not path.exists():
            continue
        primary = store/"recall"/"records" if name=="recall-fresh" else None
        runner = lib("../../Research/ProjectRecall/recall")
        plan,packets = runner["specification"](tok,primary=primary,wording=store/"wording")
        pin = runner["plan_hash"](plan)
        if not primary:
            check(pin=="80f2a851f338468a90d7cb5abf639a5d908b858e9fc583f93e2b08cf95e7405f",
                  "single station registration changed")
        else:
            check(pin=="4dac31bc65ee5cb3b8d33c9f7ab54364b720eae3e613d6cdbc0ca6b82db7dadb",
                  "clean process registration changed")
        outputs,identity,_ = runner["verify"](path/"records",pin,plan,packets,tok)
        v = dict(plan_sha256=pin,evidence_sha256=identity,**runner["report"](tok,plan,packets,outputs))
        require(v,read(path/"verified.json"),name)
        decide(records,name,"Single-station diagnostic","2a00e24","Verification",
               ("Can we replay one isolated question per document without reuse?" if primary else
                "Where can this engine retrieve an individual code on the four earlier documents?"),
               ("Four predetermined station questions replayed from a clean process" if primary else
                "Fresh eight-code list, eight individual questions, then the list again"),
               "reference","The shorter answer changes the task. It cannot replace the original score.")


def positions(records,tokenizer):
    pin = "963ee0e8ef7ce485d0f3a7e145dd95876a21770fd8cdbffd810e34ec34f04a90"
    incomplete = store/"positions-incomplete"
    test = lib("../../Research/ProjectPositions/positions")["Study"](here.parents[1],tokenizer)
    _,old = test.verify(incomplete/"records",pin,count=2)
    check(old=="d974163d3896dbd6ca534a9ab9e155bfa5362a891179667dceab14a3f9b59c58","failed study receipts")
    require(read(incomplete/"02.attempt.json"),dict(index=2,plan=pin),"failed attempt")
    decide(records,incomplete.name,"Interrupted station study","2e609a9","Verification",
           "Did all four registrations run under continuous external power?",
           "Two completed processes before an incomplete attempt at index 2","retire",
           "Power source changed during the third trial. Exclude the entire attempt from scoring. "
           "Only the first two completed processes have recorded durations.")
    directory = store/"positions"
    if not directory.exists():
        return
    result = lib("../../Research/ProjectPositions/positions")["replay"](directory/"records",pin,tokenizer)
    require(result,read(directory/"verified.json"),"rotated station names")
    check(result["new_processes"]==4 and result["changed_layout_singles"]==16 and
          result["matched_fresh_reused_ids"]==256 and not result["release_qualified"],"position tests")
    decide(records,directory.name,"Station name rotation","2e609a9","Verification",
           "Does the Elm error persist after changing the names in the source document?",
           "First dictionary and logbook, three labels moved, held codes, Oak unchanged","reference",
           "Two layouts per document. Physical position, local context and code remain confounded.")


def special(name):
    return re.fullmatch(r"(?:pool(?:-fence)?|ready|anchor|stop)-(8192|32704)|labels-01|eight-0[12]",name)


def device_trials(records,tokenizer):
    trace_hashes = set()
    for p in ("eight-01","eight-02"):
        path = store/p
        if not path.is_dir():
            continue
        check(p=="eight-01" or "eight-01" in records,"missing first comparison")
        traces = {digest(t) for t in path.glob("trial-*/trace.json")}
        check(len(traces)==6 and not traces.intersection(trace_hashes),"repeated process trace")
        trace_hashes.update(traces)
        module = lib("../../Research/ProjectEight/measure")
        check(digest(path/"plan.json")=="a227ab2218327338019d2a38696801dc9b314532e50441f12c35e51e1895b068",
              "changed eight-history registration")
        v = module["replay"](path,digest(path/"registry.json"),module["S"]["work"]["tokenizer"](tokenizer))
        check(not v["release_qualified"],"research only")
        passed = v["continue_screen"]
        decide(records,path.name,"Eight histories",module["SOURCE"],"Scheduling",
               "What did eight private histories add over ordinary single-session prefix reuse?",
               "16 matched turns, no reuse and one live reader, both arm orders",
               "continue" if passed else "revise",
               ("Expand to mixed inputs with different overlap and natural stops. No simultaneous decode claim."
                if passed else "Keep the candidate experimental. Inspect the failed checks before expanding."))
    for f in sorted(store.glob("pool-*/registry.json")):
        path = f.parent
        fenced = path.name.startswith("pool-fence-")
        module = lib("../../Research/ProjectReclaim/"+("fence" if fenced else "reclaim"))
        v = module["replay"](path,digest(f),tokenizer)
        prefix = "pool-fence-" if fenced else "pool-"
        check(path.name==prefix+str(v["n"]) and not v["release_qualified"],"unexpected pool comparison")
        revision = module["REVISION"] if fenced else module["R"]["REVISION"]
        if fenced:
            check(read(f)["pin"]=="795b7f28fe103c097a63ece20d4527e1c4bd9ff25203a43f2043873af84072f1",
                  "unregistered synchronized pool trial")
        if v["n"]==8192:
            detail = "One pair checks the instrumentation. This does not show repeatability."
            decision = "reference"
        elif v["trial_qualified"] and v["allocator_checks_matched"]:
            detail = "Both measured peaks decreased twice. Verify unseen edits, peak residency and costs separately."
            decision = "continue"
        else:
            detail = "A cache clear did not qualify on the two long pairs. Keep the existing allocator route."
            decision = "retire"
        if fenced:
            detail += " Both arms waited for GPU completion at the two measurement points."
        decide(records,path.name,"Allocator probe",revision,"Memory",
               "Can returning unused MLX buffers reduce the peak during a protected edit?",
               "Same probe and current 2.5 GiB KV budget, no manual pool clearing",
               decision,detail)


    for f in sorted(store.glob("ready-*/registry.json")):
        path = f.parent
        module = lib("../../Research/ProjectReadyCheck/check")
        ctx = module["context"](here.parents[1],tokenizer)
        v = module["replay"](path,digest(f),ctx)
        check(path.name==f'ready-{v["n"]}' and not v["release_qualified"],"unexpected service trial")
        if v["n"]==8192:
            detail = "Control case. Both requests fit. Preserve arrival order."
            decision = "reference"
        elif v["repeated_pair_work_savings"] and v["sampled_memory_gate"]:
            detail = "Both pairs used less active service. Verify under live load with equal final states and a wait bound."
            decision = "continue"
        else:
            detail = "The active-work or memory gate remains open. No change to service order."
            decision = "revise"
        decide(records,path.name,"Service order",module["PROBE"],"Scheduling",
               "Can one authorized replacement proceed while a larger request waits for memory?",
               "Same two requests in strict arrival order and explicit releases",
               decision,detail)


    for f in sorted(store.glob("anchor-*/registry.json")):
        path = f.parent
        module = lib("../../Research/ProjectAnchorCheck/anchor")
        ctx = module["P"]["context"](here.parents[1],tokenizer)
        v = module["replay"](path,digest(f),ctx)
        check(path.name==f'anchor-{v["n"]}' and not v["release_qualified"],"unexpected private suffix comparison")
        exact = v["original_equivalent_on_four_cases"]
        if not exact:
            detail = "A new chunk plan changed original IDs or active KV. Ineligible for the exact path."
        elif not v["sampled_memory_gate"]:
            detail = "The memory or sampling gate did not pass. Keep the original plan."
        else:
            detail = "Both orders matched new fresh controls and the original reader on four prompts. Expand coverage."
        decide(records,path.name,"Private suffix",module["REVISION"],"Memory",
               "Can a stable public boundary retain the old math while admitting a longer question?",
               "Original fresh, new fresh and two loaded orders with matching final state",
               "continue" if exact and v["sampled_memory_gate"] else "revise",detail,
               research+" versus a fixed public boundary and balanced private suffix")

    for f in sorted(store.glob("stop-*/registry.json")):
        path = f.parent
        module = lib("../../Research/ProjectStopCheck/stop")
        ctx = module["context"](here.parents[1],tokenizer)
        v = module["replay"](path,digest(f),ctx)
        check(path.name==f'stop-{v["n"]}' and not v["release_qualified"],"unexpected natural-stop replay")
        passed = v["provisional_screen_passed"]
        decide(records,path.name,"Chat with natural stops",module["PROBE"],"Scheduling",
               "Does one private chat benefit from a prefill interruption when both agents stop normally?",
               "Same requests at 250 ms, FIFO versus first complete chunk, both orders",
               "continue" if passed else "revise",
               ("Both pairs improved chat within the completion and sampling budget. Widen the arrival study."
                if passed else "The provisional screen did not clear every timing, task and sampling requirement."),
               research+" with natural stop at first end marker or 64 IDs")
    path = store/"labels-01"
    if path.is_dir():
        module = lib("../../Research/ProjectCrossover/crossover")
        result = module["replay"](path,digest(path/"registry.json"),tokenizer)
        check(result["plan_sha256"]=="a6a3a740d4a05d0f92220d905e25a8e840aa7a1b4df24c410469c93e10add4c9"
              and not result["release_qualified"],"changed single-label comparison")
        decide(records,path.name,"Matched labels","eb1f79c","Verification",
               "Does changing one station name affect retrieval or an unchanged neighbor?",
               "Stock CLI and 64 forced IDs, four unseen 32K logbooks and two 8K anchors",
               "reference","Paired observations isolate a label edit within each document. The panel is too small for a general claim.")


def rebuild(tokenizer):
    tok = base["classic"]["work"]["tokenizer"](tokenizer)
    refs = controls(tokenizer,tok)
    records = {}
    native(records)
    device_trials(records,tokenizer)
    integration(records,tokenizer,tok)
    diagnostics(records,tokenizer)
    recall(records,tok)
    group_metadata(records,tokenizer)
    match_costs(records,tokenizer)
    positions(records,tokenizer)
    wanted = set(records)
    actual = {p.name for p in store.iterdir() if p.name!=".DS_Store"}
    check(wanted==actual,"unclassified evidence "+repr(sorted(wanted^actual)))
    seen = set()
    return dict(schema=1,release_qualified=False,controls=refs,experiments=records,
                independent_checks=independent(tokenizer),
                inventory_files=sum(v["record_count"] for v in records.values()),
                observed_seconds=round(sum(elapsed(store/k,seen) or 0 for k in sorted(records)),3),
                timing_scope="Recorded process or trial durations, deduplicated by raw trace. Excludes queue waits, builds, regression suite, "
                             "unclocked synthetic studies, model provisioning and outside work. Not billing time.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--write",action="store_true",help="record exact reviewed results in the local catalog")
    args = parser.parse_args()
    result = rebuild(args.tokenizer)
    target = root/"catalog.json"
    if args.write:
        target.write_bytes(encode(result))
    check(target.read_bytes()==encode(result),"catalog drift")
    print(len(result["experiments"]),"experiments,",result["inventory_files"],"files,",digest(target))
