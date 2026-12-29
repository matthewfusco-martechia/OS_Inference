"""Keep rejected device attempts auditable apart from the scored catalog. No device access."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/"catalog.py"))
check,secure,read,parse,encode,receipt=(C[k] for k in ("check","secure","read","parse","encode","receipt"))
ROOT=C["EVIDENCE"].parent/"excluded"
# Exact last completed count and original plan hash, never adjusted by replay.
STOPS={
    "sustained-long-32704-01":("sustained-long",1,"d7e4422327b1f93e95f36d72927541fdfb901315558e99310f82fa2268874d2b"),
    "diag-k32-01":("diagnostic-gap",24,"70e1383f4452f03ea1b3035b4e8b2ffc180761d2f5a9436b0a9172f4a442e02b"),
    "recvdrain-32704-01":("receiver-drain",0,"f4b96c37b39694300baa30f4b2147c395a8af80dd429b403e6abad170211cad5"),
    "v-screen-8192-01":("veto",2,"feaf06066453ed993a8c3dafb3eb9737297a912cc02b587feda201e0ebba64f5"),
    "p-packed-32704-01":("packed",10,"1226d2bae4e77c8059b96d1009f0dca007f50200dc8f18ce046cab9974d551da"),
    "bg-8192-01":("background",0,"bc3d68f06a979e64224ff79e3c5dcfc8337b16a82b061231686f82522178253e"),
    "c-screen-8192-01":("combined",35,"d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559"),
    "query-01":("query",9,"4c88fb43b2bc435269911d181735689a771ed9310b78b2527642438b98ef7216"),
    "ac-01":("preflight",1,"c2d8bfeb3610d9c85a53d6c2717de9949c6b7130bcb803271a3edf19c0ee0025"),
    "mtx-01":("setup",0,"cb353bb71cc16446d444846fbcc22bf01396a38addd9d33f749e1aa4bd3bc6a9"),
    "w-screen-8192-01":("warm",4,"30d4d100b17b228cbeb8f660738c26ecd329d0275975daa3538ce137fe380e8c"),
    "t-edge-32704-01":("transition",8,"3f0b825985f5c41283cc6a4489289756e0e1c5fc8e5043a4ede246a1e696fbae"),
    "reverse-k32-03":("repeat",3,"904d4659d0c369b03d378fdb7f5f50503a6ee7bc95087878f8b27a2ddd5e7582"),
    "reverse-k32-02":("repeat",2,"904d4659d0c369b03d378fdb7f5f50503a6ee7bc95087878f8b27a2ddd5e7582"),
    "reverse-k32-01":("repeat",3,"904d4659d0c369b03d378fdb7f5f50503a6ee7bc95087878f8b27a2ddd5e7582"),
}


def inventory(folder,kind,n,pin,source=False):
    secure(folder)
    names={"plan.json"}
    skip=set()
    if kind=="background":
        check(n==0,"no complete process in the interrupted release")
        names.add("started")
        if source:
            skip.add("private.stderr")
    elif kind=="preflight":
        names.add("audit-original-8192-0.json")
    elif kind=="diagnostic-gap":
        gap=runpy.run_path(str(HERE.parent/"ProjectPanelStop/review.py"))
        check(n==gap["BAD"] and pin==gap["PLAN"],"unexpected diagnostic registration")
        gap["verify_files"](folder)
        names.update(f"{i:02}.{s}.json" for i in range(n+1) for s in ("attempt","result","trace"))
    elif kind in ("repeat","query"):
        for i in range(n):
            names.update(f"{i:02}.{s}.json" for s in ("attempt","trace","result"))
        names.add(f"{n:02}.attempt.json")
    elif kind=="receiver-drain":
        check(n==0,"no qualified receiver pair")
        names.update(("00.started","00.json"))
        if source:
            err=folder/"00.stderr"
            check(err.is_file() and not err.is_symlink() and err.stat().st_size==0,"private receiver diagnostic")
            skip.add("00.stderr")
    elif kind=="veto":
        # The resource guard stopped before the next process could be started.
        names.update(f"{i:02}.{suffix}" for i in range(n) for suffix in ("json","started"))
        if source:
            skip.update(f"{i:02}.stderr" for i in range(n))
    elif kind!="setup":
        names.update(f"{i:02}.json" for i in range(n))
        names.update(f"{i:02}.started" for i in range(n+1))
        # Phase and decoder markers are already in each validated JSON capture.
        if source:
            skip.update(f"{i:02}.stderr" for i in range(n+1))
    if kind=="sustained-long":
        check(n==1 and pin==STOPS["sustained-long-32704-01"][2],"wrong sustained registration")
        if source:
            for i in (0,1):
                err=folder/f"{i:02}.stderr"
                check(err.is_file() and not err.is_symlink() and err.stat().st_size==0,"unexpected diagnostic")
            # Only check the local diagnostic against the observed digest. Never export its paths.
            path=folder.with_suffix(".log-1")
            check(path.is_file() and not path.is_symlink() and path.stat().st_size<=65536,"collector log")
            log=path.read_bytes()
            check(receipt(log)=="d949e8344f594ecca5333001dfbe966a8f9e0f227ec75fc647d743460f7ee9ac"
                  and log.endswith(b"ValueError: change in swap counter\n"),"missing guard stop")
    if kind=="packed" and source:
        # Keep the failed, unreviewed process private. Pin its clocks at export.
        name=f"{n:02}.pending"
        raw=read(folder/name)
        check(receipt(raw)=="591bdd187aef85f2d6ce6e887994fd330125cb39c863ef3a4189841c52d947be",
              "pending result changed")
        row=parse(raw)
        check(row["pin"]==pin and row["index"]==n and row["arm"]=="stock" and
              row["ended_ns"]-row["started_ns"]==446708183000 and row["elapsed_ns"]==93680495917,
              "invalid pending clocks")
        skip.add(name)
    check({p.name for p in folder.iterdir()}==names|skip,"extra or incomplete attempt")
    files={name:read(folder/name) for name in sorted(names)}
    for name,data in files.items():
        if name.endswith(".json"):
            parse(data)
        else:
            check(data==(pin+"\n").encode(),"start marker changed")
    check(receipt(files["plan.json"])==pin,"plan drift")
    if kind in ("repeat","query"):
        last=parse(files[f"{n:02}.attempt.json"])
        check(last==dict(index=n,plan=pin,previous=receipt(files[f"{n-1:02}.trace.json"])),
              "unfinished attempt is not chained")
    if kind=="preflight":
        check(parse(files["audit-original-8192-0.json"])["row"]["before"]["gpu_busy_pct"]==26,
              "different preflight")
    return files


def copy_stops(work,target):
    """Retain the exact records and marker. Diagnostics on stderr stay in the private workspace."""
    for name,(kind,n,pin) in STOPS.items():
        d=target/name
        if d.exists():
            continue
        src=work/name
        if kind in ("setup","preflight"):
            src=src/"records"
        files=inventory(src,kind,n,pin,True)
        d.mkdir(parents=True,mode=0o700)
        for f,blob in files.items():
            with (d/f).open("xb") as out:
                out.write(blob)


def replay(folder,kind,n,pin,files,tokenizer):
    if kind=="diagnostic-gap":
        gap=runpy.run_path(str(HERE.parent/"ProjectPanelStop/review.py"))
        check(n==gap["BAD"] and gap["bundle"](files)==gap["ALL"],"diagnostic closure changed")
        return gap["review"](folder,pin,tokenizer,C["EVIDENCE"])
    if kind=="receiver-drain":
        review=runpy.run_path(str(HERE.parent/"ProjectReceiverDrain/refusal.py"))["review"]
        return review(folder,pin,tokenizer)
    if kind in ("setup","preflight"):
        return {}
    if kind=="sustained-long":
        v=runpy.run_path(str(HERE.parent/"ProjectSustainedLong/study.py"))
        parent=C["EVIDENCE"]/"sustained-8192-01/data"
        s=v["study"](tokenizer,(parent,v["PIN8"],v["STAMP8"]))
        r,index=s.done(folder,pin,n)
        m=r["summary"]
        check(index["files"]=={"00.json":"b0dfc4bd9474ffb590ea6a89ed3cc0d75ee0abcdd550c594b2aa2494f2ccd31b"} and
              index["report_sha256"]=="15b11f98a83b40c2a43e0165dfa4db63d20fd110740c7b40173fc4b25defeca8"
              and n==1 and r["runs"][0]["arm"]=="cancel" and
              r["runs"][0]["wrong_agent_indices"]==[0,2],"changed cancellation record")
        check(m["n"]==32704 and m["attempted"]==8 and m["committed"]==7 and m["cancelled"]==1 and
              m["correct_agents"]==2 and m["correct_chats"]==3 and m["matched_expected_callbacks"]==123 and
              m["resource_checks"] and m["prefix_safe"] and not any(m[k] for k in
              ("all_correct","complete","functional_screen","protocol_screen",
               "paired_p95_established","release_qualified")),"sustained prefix changed")
        # A collector exception kept the second receipt from being written. The failed process
        # has only a spent marker. No public trace can reconstruct the swap count or its origin.
        return dict(attempted_launches=2,registered_launches=3,complete=False,stopped_index=1,
                    collector_stop="system_swap_counter_change",stop_source="private_log_at_export",
                    unrun=1,eligible=False,attempted_requests=8,cancelled=1,committed=7,
                    correct_agents=2,correct_chats=3,matched_callbacks=123,paired_p95_established=False)
    if kind=="background":
        study=runpy.run_path(str(HERE.parent/"ProjectBackgroundCheck/study.py"))
        ctx=study["S"]["context"](study["ROOT"],tokenizer)
        plan=study["read_plan"](ctx,folder,pin)
        check(plan["n"]==8192 and plan["require_ack"] and not plan["timing_eligible"],
              "expected a separate 8K contract")
        return dict(predictions=0,states=0,receipt_complete=False)
    if kind=="combined":
        review=runpy.run_path(str(HERE.parent/"ProjectCombinedStop/review.py"))["review"]
        return review(folder,pin,tokenizer)
    if kind in ("repeat","query"):
        if kind=="query":
            cls=runpy.run_path(str(HERE.parent/"ProjectQueryRecovery/recovery.py"))["Study"]
            study=cls(tokenizer,C["EVIDENCE"]/"first-01"/"data")
        else:
            original=C["EVIDENCE"]/"k32-02"
            first=parse(read(original/"verified.json"))
            cls=runpy.run_path(str(HERE.parent/"ProjectSelective/repeat.py"))["Repeat"]
            study=cls(tokenizer,original/"data",first["plan_sha256"],first["evidence_sha256"])
        # The strict replayer refuses a trailing attempt without a result. Leave the original
        # evidence untouched and check only the completed prefix in a temporary directory.
        with TemporaryDirectory() as tmp:
            for name,data in files.items():
                if name!=f"{n:02}.attempt.json":
                    (Path(tmp)/name).write_bytes(data)
            r=study.replay(Path(tmp),pin,partial=True)
        if kind=="query":
            check(r["processes"]==n and r["partial"] and not r["eligible_for_new_diagnostic"] and
                  not r["release_qualified"] and len(r["comparisons"])==n//2 and
                  r["documents"]["dictionary"]["original_misses_recovered"]==0 and
                  not r["comparisons"][0]["restated_exact"] and not r["failures"] and
                  r["disqualifying_answer_changes"]==[8] and
                  [r["rows"][8][k] for k in ("arm","document","question","status")]==
                  ["restated","logbook","Elm","changed_miss"],"unscored query changed")
            return dict(predictions=64*n,completed_pairs=n//2,observed_documents=r["documents"],
                        disqualifying_answer_changes=r["disqualifying_answer_changes"],failures=r["failures"])
        check(r["processes"]==n and not r["complete"] and not r["failures"] and
              r["forced_ids_checked_against_first"]==64*n and not r["repeat_screen_passed"],
              "wrong recovery trace or unsupported success")
        return dict(predictions=64*n,completed_pairs=n//2)
    if kind=="packed":
        packed=runpy.run_path(str(HERE.parent/"ProjectPathCheck/packed.py"))
        ctx=packed["S"]["context"](packed["ROOT"],tokenizer)
        report,_=packed["done"](ctx,folder,pin,n)
        s=report["summary"]
        check(s["processes"]==n==10 and not s["complete"] and not s["advance"] and
              not s["release_qualified"] and s["predictions"]==462 and s["caches"]==26 and
              s["exact_tasks"]==18 and s["loaded"]==s["timely"]==8,
              "interrupted projection stream drift")
        return dict(predictions=s["predictions"],states=s["caches"],exact_tasks=s["exact_tasks"])
    logic=runpy.run_path(str(HERE.parent/"ProjectPathCheck"/(kind+".py")))
    driver=runpy.run_path(str(HERE.parent/"ProjectPathCheck/sender_study.py"))
    study=driver["Study"](driver["S"]["context"](driver["ROOT"],tokenizer),logic[kind.title()])
    result,_=study.done(folder,pin,n)
    s=result["summary"]
    check(s["processes"]==n and not s["complete"] and not s["release_qualified"],
          "unexpected complete or qualified status")
    if kind=="veto":
        check(n==2 and not s["advance"] and s["standalone"]==2 and s["loaded"]==0 and
              s["delivered_ids"]==14 and s["matched_active_states"]==2 and s["correct_chats"]==2,
              "precommit preflight record changed")
    return dict(predictions=s["delivered_ids"],states=s["matched_active_states"])


def index(root,tokenizer):
    secure(root)
    check({p.name for p in root.iterdir()}==set(STOPS),"wrong excluded entries")
    check(not (set(STOPS)&set(parse(read(root.parent/"catalog.json"))["studies"])),"excluded data scored")
    result={}
    for name,(kind,n,pin) in STOPS.items():
        d=root/name
        files=inventory(d,kind,n,pin)
        info=replay(d,kind,n,pin,files,tokenizer)
        result[name]=dict(completed=n,scored=False,files={k:receipt(b) for k,b in files.items()},**info)
    return encode(result)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--copy-from",type=Path)
    mode.add_argument("--pin")
    args=parser.parse_args()
    path=ROOT.parent/"exclusions.json"
    if args.copy_from:
        copy_stops(args.copy_from,ROOT)
    data=index(ROOT,args.tokenizer)
    if args.copy_from:
        path.write_bytes(data)
    else:
        check(receipt(data)==args.pin and data==read(path),"different excluded records")
    print(receipt(data))


if __name__=="__main__":
    main()
