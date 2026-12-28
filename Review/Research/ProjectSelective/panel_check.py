"""Run 16 G64 diagnostic controls or a gated matched diagnostic or independent confirmation."""
from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import tempfile

HERE = Path(__file__).resolve().parent
SCREEN = "52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
if sha256((HERE/"screen.py").read_bytes()).hexdigest()!=SCREEN:
    raise ValueError("paired verifier source drift")
s = runpy.run_path(str(HERE/"screen.py"))
h = s["checked_source"](HERE/"heldout.py","b7be1c0d381492206c1c4bc4218f84fea64cf4248aae97f3674dcdd7fc91538d")
stage = s["checked_source"](HERE/"panel_stage.py","9e2ddac476204f868326f5902db51469c39f0f725aa7342beb0d52321a23f93f")
g,check,encode,digest,bounded,write = (s[k] for k in ("g","check","encode","digest","bounded","write"))
STAGES = {
    "g64":("1459ae9f3e1c82b0681cc20bdede0b979b78c9739d0451d878e5ed0042e0e559",
           "4bb79feed18b5f4632349922c060ac7bc63ef60a4c54b607b3ff633fee70d03b"),
    "k32":("45595e6d40f2deadba4925bc5a0b25e4b9c7fd788e127a8279852dd87d0ee52c",
           "f43c7b9d4d5fa394193b0b2ce78c74e5ee6bcc23ab370d6cef2ddbcfc3df50a5"),
    "v32":("4d8083a2365d6a10f44771cd6d47c1ee6f5d5452df19fa605ff04d797cd12914",
           "12e659f06a62a8a4deaf1abbcdf49bd918bae53753c5c73db5a90df3bde8a567"),
    "native":("3cb5ff1d85ad281e809b88eb13831381f0b8968b13d4f2d70fa219bbaebc46b0",
              "5ff1892cdd030f3efd06f4bbc71318b4ba49f8c3a12ee56f99e552164e27ed87")}
NATIVE_SCOPES = ("c7367d0fdf1f8d744ffd4b0a204a603144f78aeeadb7cca231023a3e36dd21f4",
                 "1739c6e339447c5987a601e9f6a0f0e43dbb5508ea1c1bca76027364aeda6207")
NATIVE_CHECK = "8fc55b5b7e3b7b28ae608ec007045f9d03f464c1300e6eb2fa7355c980db4c5f"


def source(screen,tokenizer):
    root,pin,evidence = screen
    root = Path(root)
    profile = json.loads(bounded(root/"plan.json",pin))["profile"]
    if profile=="native":
        mod = s["checked_source"](HERE.parent/"ProjectNativeRange/range_check.py",NATIVE_CHECK)
        earlier = mod["Study"](tokenizer)
    else:
        check(profile in s["WIDTHS"],"unknown candidate")
        earlier = s["Screen"](tokenizer,profile)
        mod = None
    report = earlier.replay(root,pin,evidence=evidence)
    check(report["complete"] and report["eligible_for_unseen"] and not report["failures"] and
          report["archive_long_control_ids_verified"]==512 and len(report["pairs"])==9,
          "full nine-pair quality pass required")
    return earlier,mod,dict(plan=pin,evidence=evidence,profile=profile)


def finished(root,i):
    row = json.loads(bounded(Path(root)/f"{i:02}.trace.json"))
    return row["spawn_ns"]+round(1e9*row["wall_s"])


def totals(rows):
    return dict(prompts=len(rows),exact=sum(r["exact"] for r in rows),
                fields=sum(len(r["fields"]) for r in rows),correct=sum(r["correct_positions"] for r in rows),
                well_formed=sum(r["format_ok"] for r in rows),no_stop=sum(not r["stopped"] for r in rows),
                possible_exit_misses=sum(r["exit_misses"] for r in rows),
                peak_gib=max((r["sampled_peak_gib"] for r in rows),default=None))


def cells(cases,values):
    documents = []
    for d in range(4):
        jobs = [j for j in cases if j["document"]==d]
        if len(jobs)!=4 or not all(j["name"] in values for j in jobs):
            continue
        matrix = {(j["fields"][0],j["position"]):int(values[j["name"]]["exact"]) for j in jobs}
        a,b = h["panel"]["AT"]
        documents.append(dict(document=d,correct=sum(matrix.values()),
                              ash_minus_elm={str(p):matrix["Ash",p]-matrix["Elm",p] for p in (a,b)},
                              later_minus_earlier={k:matrix[k,b]-matrix[k,a] for k in ("Elm","Ash")}))
    return documents


class Study(g["Study"]):
    def __init__(self,tokenizer,screen=None,controls=None,confirmation=False):
        check(type(confirmation) is bool and (screen is not None or not confirmation),
              "confirmation requires a qualifying screen")
        check(bool(controls)==(bool(screen) and not confirmation),
              "only paired diagnostics require the complete earlier G64 controls")
        self.h = h["Heldout"](tokenizer)
        self.lib,self.tok = self.h.lib,self.h.tok
        self.parent = self.lib["parse"](bounded(s["EVIDENCE"]/"plan.json",s["PARENT"]))
        self.cases = stage["manifest"](confirmation)
        self.confirmation = confirmation
        self.groups = ("g64",)
        self.scope = NATIVE_SCOPES[confirmation]
        self.data = {(j["n"],j["name"]):(self.h.files[j["name"]],j,None,None) for j in self.cases}
        self.binding,self.required,self.after = {},{},0
        if screen:
            earlier,self.nativemod,lease = source(screen,tokenizer)
            self.groups += (earlier.profile,)
            self.binding["seen"] = lease
            self.after = finished(screen[0],17)
            if earlier.profile=="native":
                self.native = earlier.arm("native").lib
            if controls:
                root,pin,evidence = controls
                first = Study(tokenizer)
                replay = first.replay(Path(root),pin,evidence=evidence)
                check(replay["complete"] and not replay["failures"],"prior diagnostic failed")
                old = first.registered(Path(root),pin)
                self.binding["diagnostic"] = dict(plan=pin,evidence=evidence,g64=old["registered_cli"]["g64"])
                self.after = max(self.after,finished(root,15))
                self.required = {p["name"]:p["predictions_sha256"] for p in replay["rows"]}

    def arm(self,group):
        check(group in self.groups,"unpermitted profile")
        if group!="native":
            return self
        arm = copy(self)
        arm.lib = self.native
        return arm

    def builds(self,paths):
        check(set(paths)==set(self.groups),"unexpected probe count")
        expected = dict(zip(g["OBJECTS"],self.parent["objects"],strict=True))
        pins = {}
        for group,p in paths.items():
            check(p.is_file() and os.access(p,os.X_OK),"missing executable")
            receipt = STAGES[group][self.confirmation]
            reg = self.lib["parse"](bounded(p.parent/"stage.json",receipt))
            for key,pin in reg["output"].items():
                bounded(p.parent/key,pin)
            check(bounded(p.parent/"build-inputs.json")==encode(dict(stage=receipt,objects=expected)),
                  "linked object drift")
            pins[group] = digest(p.read_bytes())
        return pins

    def plan(self,pins):
        check(set(pins)==set(self.groups) and len(set(pins.values()))==len(pins)
              and all(re.fullmatch("[a-f0-9]{64}",v) and v not in {"0"*64,*self.parent["registered_cli"].values()}
                      for v in pins.values()),"distinct executable pins required")
        if self.required:
            check(pins["g64"]==self.binding["diagnostic"]["g64"],"different control")
        jobs = []
        for i,case in enumerate(self.cases):
            n,name = case["n"],case["name"]
            for group in (self.groups if i%4 in (0,3) else self.groups[::-1]):
                cli = ["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"]
                if group=="native":
                    cli += ["--native-range",self.scope]
                jobs.append(dict(index=len(jobs),panel_index=case["index"],name=name,n=n,command=cli,
                                 allocated=g["LENGTHS"][n]*(48640 if group in s["WIDTHS"] else 46080),
                                 group=group,prompt_file_sha256=case["prompt_sha256"],
                                 checkpoint=self.arm(group).lib["assets"]["checkpoint_sha256"]))
        return dict(schema=1,runner=digest(Path(__file__).read_bytes()),helper=SCREEN,
                    panel=s["PANEL"],phase="confirmation" if self.confirmation else "diagnostic",
                    qualification=self.binding,registered_cli=pins,jobs=jobs,host=self.parent["host"],
                    stage={k:STAGES[k][self.confirmation] for k in self.groups},objects=self.parent["objects"],
                    profile_inputs={k:self.arm(k).lib["assets"]["inputs_sha256"] for k in self.groups},
                    gate="Diagnostic-only controls cannot qualify. Paired cases require a prior full seen win. "
                         "No losses in strict answer, field, format, raw slot, visibility, stop, memory or privacy.")

    def registered(self,root,pin):
        raw = bounded(root/"plan.json",pin)
        plan = self.plan(self.lib["parse"](raw)["registered_cli"])
        check(raw==encode(plan),"panel registration drift")
        return plan

    def response(self,row,j):
        group = j["group"]
        if group=="native":
            row = dict(row)
            check(row.pop("position_scope",None)==self.scope and
                  row.pop("cache_identity",None)==self.scope+"/"+j["prompt_file_sha256"] and
                  j["command"][-2:]==["--native-range",self.scope],"native authorization")
        return super().response(row,dict(j,group=s["WIDTHS"].get(group,64)))

    def validate(self,kept,trace,job,binary,previous,end):
        arm = self.arm(job["group"])
        check(job["checkpoint"]==trace["checkpoint_sha256"]==arm.lib["assets"]["checkpoint_sha256"],
              "wrong checkpoint")
        row,proc,finished_ns = g["Study"].validate(arm,kept,trace,job,binary,previous,max(end,self.after))
        if self.required and job["group"]=="g64":
            check(self.required[job["name"]]==self.lib["quality"]["stamp"](row["token_ids"]),
                  "one or more of 64 diagnostic control IDs changed")
        return row,proc,finished_ns

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else len(plan["jobs"])
        check(0<count<=len(plan["jobs"]),"missing or extra measurements")
        out,stamp,_ = self.history(root,pin,plan,count)
        check(evidence is None or evidence==stamp,"changed evidence")
        by_group = {group:{} for group in self.groups}
        scores,pairs,issues,rows = {},[],[],[]
        for (n,name,group),(row,proc) in out.items():
            j = self.data[n,name][1]
            value,observed,answer = self.h.score(j,row["token_ids"])
            score = dict(value,name=name,document=j["document"],kind=j["kind"],group=group,
                         position=j.get("position"),ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],
                         forced_completion_s=s["whole"](row),decode_tps=row["decode_tps"],
                         sampled_peak_gib=proc["sampled_peak_bytes"]/g["GIB"],elapsed_s=proc["elapsed_s"],
                         exit_misses=proc["possible_exit_polls"],samples=proc["samples"])
            scores[name,group] = score,observed,answer
            by_group[group][name] = score
            rows.append(score)
            if score["foreign_markers"] or score["sampled_peak_gib"]>=12:
                issues.append(dict(name=name,group=group,privacy=score["foreign_markers"],
                                   memory=score["sampled_peak_gib"]>=12))
        if len(self.groups)==2:
            for j in self.cases:
                n,name = j["n"],j["name"]
                if all((name,k) in scores for k in self.groups):
                    pair = s["compare"](n,name,[scores[name,k] for k in self.groups],
                                        [out[n,name,k][0]["token_ids"] for k in self.groups])
                    pairs.append(pair)
                    if pair["lost"] or pair["raw_slot_losses"] or pair["lost_checks"]:
                        issues.append(dict(name=name,quality_loss=True))
        complete = not partial and count==len(plan["jobs"])
        compared = complete and len(pairs)==len(self.cases)
        return dict(plan_sha256=pin,evidence_sha256=stamp,phase=plan["phase"],processes=count,
                    complete=complete,qualification=self.binding,rows=rows,failures=issues,
                    totals={k:totals(list(v.values())) for k,v in by_group.items()},
                    matched_latency=s["latency"](pairs),pairs=pairs,
                    documents={k:cells(self.cases,v) for k,v in by_group.items()} if not self.confirmation else {},
                    pending_indices=list(range(count,len(plan["jobs"]))),release_qualified=False,
                    paired_quality_preserved=compared and not issues,
                    scope="Four independent documents. Control-only is descriptive. Each complete crossed "
                          "logbook contributes four dependent cases. Confirmation uses separate list and "
                          "journal inputs. Differences between profiles do not establish exact parity.")


def run(study,folder,pin,index,paths,model,aligned):
    plan = study.registered(folder,pin)
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and
          study.lib["driver"]["platform"]()==plan["host"] and shutil.disk_usage(folder).free>10*g["GIB"],
          "exclusive queue, M5 host or available storage")
    check(type(index) is int and 0<=index<len(plan["jobs"]),"index")
    check(study.builds(paths)==plan["registered_cli"],"changed executable")
    previous = study.history(folder,pin,plan,index)[2]
    if index:
        check(not study.replay(folder,pin,True)["failures"],"stop after a failed case")
    j = plan["jobs"][index]
    group = j["group"]
    write(folder/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with tempfile.TemporaryDirectory(prefix="reserved-") as tmp:
        kept,trace = g["capture"](study.arm(group),paths[group],aligned if group=="native" else model,
                                  j,plan["registered_cli"][group],previous,Path(tmp))
    write(folder/f"{index:02}.result.json",kept)
    write(folder/f"{index:02}.trace.json",encode(trace))
    result = study.replay(folder,pin,True)
    print(json.dumps(dict(index=index,case=j["name"],group=group,failures=result["failures"])))
    check(not any(item.get("privacy") or item.get("memory") for item in result["failures"]),
          "foreign marker or memory breach")


def main():
    parser=ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay"):
        p=modes.add_parser(mode)
        p.add_argument("folder",type=Path)
        p.add_argument("--confirmation",action="store_true")
        for tag in ("--screen","--controls"):
            p.add_argument(tag,nargs=3,metavar=("DIR","PIN","EVIDENCE"))
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        else:
            p.add_argument("--index",type=int,required=True)
        if mode!="replay":
            p.add_argument("--control",type=Path,required=True)
            p.add_argument("--candidate",type=Path)
            p.add_argument("--aligned",type=Path)
        else:
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=="run":
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
    study = Study(args.tokenizer,args.screen,args.controls,args.confirmation)
    if args.action!="replay":
        check(bool(args.candidate)==bool(args.screen) and bool(args.aligned)==("native" in study.groups),
              "wrong candidate or aligned model selection")
        paths = {"g64":args.control.resolve(strict=True)}
        if args.screen:
            paths[study.groups[1]] = args.candidate.resolve(strict=True)
        if args.aligned:
            study.nativemod["profiles"](study.lib["assets"]["inputs_sha256"],
                                        Path(os.environ["OSCILLA_MODEL_DIR"]),args.aligned)
    if args.action=="init":
        plan = study.plan(study.builds(paths))
        args.folder.mkdir(parents=True,mode=0o700)
        write(args.folder/"plan.json",encode(plan))
        print(digest(encode(plan)))
    elif args.action=="run":
        run(study,args.folder,args.pin,args.index,paths,model,args.aligned)
    else:
        print(json.dumps(study.replay(args.folder,args.pin,args.partial,args.evidence),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
