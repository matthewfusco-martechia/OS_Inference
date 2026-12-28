"""Register and replay a fresh, paired, *seen* K-only or V-only precision screen."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import statistics
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT/"docs/prefill/project-cycle/evidence/groups-comparison/records"
PARENT = "51cc47eea26f442e606c191f30e76579bccf06f424c22e88f7be4d20b795e80c"
PANEL = "3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc"
G32 = "1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c"
STAGES = {64:"bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
          "k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637",
          "v32":"4d064f9b502329bedd1ddeb7804ba97f88177b327a5a9ec07b5240ab7d6e57c5"}
WIDTHS = {"k32":{"key":32,"value":64},"v32":{"key":64,"value":32}}
ORDER = ((8192,"baseline"),)+tuple((32704,n) for n in (
    "baseline","agent_b","held_out_dictionary","held_out_logbook",
    "archive_dictionary","archive_logbook","agent_a","chat"))


def checked_source(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered helper")
    return runpy.run_path(str(path))


g = checked_source(ROOT/"Research/ProjectG32Check/g32.py",G32)
check,encode,digest,bounded,write = (g[k] for k in ("check","encode","digest","bounded","write"))


def builds(paths):
    result,objects = {},None
    for group,path in paths.items():
        check(path.is_file() and os.access(path,os.X_OK),"probe executable required")
        stage = json.loads(bounded(path.parent/"stage.json",STAGES[group]))
        for name,pin in stage["output"].items():
            bounded(path.parent/name,pin)
        raw = bounded(path.parent/"build-inputs.json")
        values = json.loads(raw)["objects"]
        check(set(values)==set(g["OBJECTS"]) and raw==encode(dict(stage=STAGES[group],objects=values)),
              "unregistered build")
        check(objects is None or objects==values,"different linked objects")
        objects = values
        result[group] = digest(path.read_bytes())
    return result,[objects[k] for k in g["OBJECTS"]]


def whole(row):
    return row["ttft_s"]+63/row["decode_tps"]


def latency(pairs):
    out = {}
    for n in (8192,32704):
        blocks = [p for p in pairs if p["n"]==n]
        if not blocks:
            continue
        summary = {}
        for metric in ("ttft_s","first_text_s","forced_completion_s","elapsed_s","decode_tps"):
            sample = [(p["control"][metric],p["candidate"][metric]) for p in blocks]
            if any(a is None or b is None for a,b in sample):
                summary[metric] = None
                continue
            a,b = map(statistics.mean,zip(*sample))
            speed = metric=="decode_tps"
            summary[metric] = dict(control_mean=a,candidate_mean=b,candidate_over_control=b/a,
                                   wins=sum((v>u if speed else v<u) for u,v in sample),
                                   pairs=len(sample),deltas=[v-u for u,v in sample])
        out[str(n)] = summary
    return out


def grade(tok,ids,scored,expected,answer):
    # Check the historical six-digit extraction and its strict verdict independently.
    end = next((i for i,u in enumerate(ids) if u in (151643,151645)),64)
    raw = tok.decode(ids[:end],skip_special_tokens=True)
    text = raw.strip()
    extracted = re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    runs = re.findall(r"\d+",text)
    actual = {k:i<len(extracted) and extracted[i]==v for i,(k,v) in enumerate(expected.items())}
    check(scored["fields"]==actual and scored["visible_ids"]==end and answer==text and
          scored["exact"]==(text.split()==list(expected.values())),"scorer divergence")
    return dict(visible_text=raw,expected=expected,stopped=end<64,
                format_ok=len(text.split())==len(expected) and
                all(re.fullmatch("[0-9]{6}",v) is not None for v in text.split()),
                raw_runs=runs,raw_slot_correct={k:i<len(runs) and runs[i]==v
                                                for i,(k,v) in enumerate(expected.items())})


def compare(n,name,scores,streams):
    p = g["compare"](n,name,scores,streams)
    a,b = p["control"],p["candidate"]
    p["raw_slot_losses"] = [k for k,v in a["raw_slot_correct"].items() if v and not b["raw_slot_correct"][k]]
    p["lost_checks"] = [k for k in ("exact","format_ok","visible","stopped") if a[k] and not b[k]]
    end = min(a["visible_ids"],b["visible_ids"])
    last = max(a["visible_ids"],b["visible_ids"])
    p["different_before_either_stop"] = sum(x!=y for x,y in zip(streams[0][:end],streams[1][:end]))
    p["different_after_both_stops"] = sum(x!=y for x,y in zip(streams[0][last+1:],streams[1][last+1:]))
    p["same_forced_ids"] = streams[0]==streams[1]
    return p


class Screen(g["Study"]):
    def __init__(self,tokenizer,profile):
        super().__init__(ROOT,tokenizer)
        self.profile = profile
        self.groups = (64,profile)
        self.parent = self.lib["parse"](bounded(EVIDENCE/"plan.json",PARENT))
        bounded(HERE/"panel.json",PANEL)
        check(self.parent["runner"]==G32 and set(self.data)==set(ORDER),"parent controls")

    def plan(self,pins,objects):
        parent = self.parent
        check(self.profile in WIDTHS and set(pins)==set(self.groups) and
              pins[64]==parent["registered_cli"]["64"] and objects==parent["objects"] and
              pins[self.profile] not in {*parent["registered_cli"].values(),"0"*64,self.lib["CLI"]} and
              re.fullmatch("[a-f0-9]{64}",pins[self.profile]),"registered builds or dependencies")
        stages = {str(k):STAGES[k] for k in self.groups}
        linked = dict(zip(g["OBJECTS"],objects,strict=True))
        jobs = []
        for i,key in enumerate(ORDER):
            n,name = key
            row, = [p for p in parent["jobs"] if (p["n"],p["name"],p["group"])==(*key,64)]
            data,_,predictions,_ = self.data[key]
            check(row["prompt_file_sha256"]==digest(data) and
                  row["control"]["ids_sha256"]==self.lib["quality"]["stamp"](predictions),"prior evidence")
            for group in (self.groups if i==0 or i%4 in (1,0) else self.groups[::-1]):
                size = g["LENGTHS"][n]*(46080 if group==64 else 48640)
                jobs.append(dict(row,index=len(jobs),group=group,allocated=size))
        return dict(parent,schema=2,parent=PARENT,collector=G32,runner=digest(Path(__file__).read_bytes()),
                    reserved=PANEL,profile=self.profile,groups=WIDTHS[self.profile],stage=stages,
                    registered_cli={str(k):v for k,v in pins.items()},
                    build_inputs={k:digest(encode(dict(stage=v,objects=linked))) for k,v in stages.items()},
                    jobs=jobs,target="No new field, raw slot, strict, format, visible or stop loss. More "
                    "fields or exact answers at 32704. Also compare matched TTFT and forced completion. "
                    "No release or exact-profile claim.")

    def registered(self,root,pin):
        raw = bounded(root/"plan.json",pin)
        native = self.lib["parse"](raw)
        plan = self.plan({k:native["registered_cli"][str(k)] for k in self.groups},native["objects"])
        check(raw==encode(plan),"registration drift")
        return plan

    def response(self,row,job):
        if job["group"]==64:
            return super().response(row,job)
        check(job["group"]==self.profile and encode(row["kv_group_size"])==encode(WIDTHS[self.profile]),
              "wrong asymmetric layout")
        # Validate the original native shape with the pair of widths in place of a scalar.
        return super().response(row,dict(job,group=WIDTHS[self.profile]))

    def describe(self,key,result):
        item,observed,answer = super().describe(key,result)
        n,name,_ = key
        case = self.data[n,name][1]
        if name in self.lib["NAMES"]:
            target = dict(zip(case["field_names"],case["expected"],strict=True))
        else:
            prior = self.lib["quality"]["prior"]
            codes,order = prior["records_for_seed"](case["seed"])
            target = {prior["NAMES"][i]:codes[i] for i in order}
        row = result[0]
        detail = grade(self.tok,row["token_ids"],item,target,answer)
        return dict(item,**detail,forced_completion_s=whole(row)),observed,answer

    def replay(self,root,pin,partial=False,evidence=None):
        plan = self.registered(root,pin)
        count = len(list(root.glob("*.trace.json"))) if partial else len(plan["jobs"])
        check(0<count<=len(plan["jobs"]),"missing measurements")
        out,stamp,_ = self.history(root,pin,plan,count)
        check(evidence is None or stamp==evidence,"evidence drift")
        scores,issues,pairs = {},[],[]
        for key,result in out.items():
            n,name,group = key
            scores[key] = self.describe(key,result)
            item = scores[key][0]
            failures = []
            if item["foreign_markers"]:
                failures.append("foreign_ticket")
            if item["sampled_peak_gib"]>=12:
                failures.append("sampled_at_or_above_12_gib")
            if group==64 and item["first_difference_from_archive"] is not None:
                failures.append("control_id_drift")
            if failures:
                issues.append(dict(n=n,name=name,group=group,failures=failures))
        for n,name in ORDER:
            keys = [(n,name,k) for k in self.groups]
            if all(k in scores for k in keys):
                pair = compare(n,name,[scores[k] for k in keys],[out[k][0]["token_ids"] for k in keys])
                pairs.append(pair)
                if pair["lost"] or pair["raw_slot_losses"] or pair["lost_checks"]:
                    issues.append(dict(n=n,name=name,group=self.profile,failures=["quality_loss"]))
        report = self.summarize(pin,stamp,count,pairs,issues,partial)
        report["pending_indices"] = list(range(count,len(plan["jobs"])))
        if count%2:
            j = plan["jobs"][count-1]
            report["unpaired"] = dict(scores[j["n"],j["name"],j["group"]][0],n=j["n"],name=j["name"])
        return report

    def summarize(self,pin,stamp,count,pairs,issues,partial):
        stations = [p for p in pairs if p["name"] not in self.lib["NAMES"]]
        project = [p for p in pairs if p["name"] in self.lib["NAMES"] and p["n"]==32704]
        summary = g["summary"](pin,stamp,count,pairs,issues,partial)
        # Unlike the original screen, baseline and B run first to expose known strict risks.
        for label,subset in (("stations",stations),("project",project)):
            summary[label] = g["summary"](pin,stamp,count,subset,[],True)["long"]
        timings = latency(pairs)
        passed = summary["complete"] and not partial and all(
            timings["32704"][m]["candidate_over_control"]<=1 for m in ("ttft_s","forced_completion_s"))
        return dict(summary,latency=timings,long_time_screen_passed=passed,
                    passed_both_screens=summary["eligible_for_unseen"] and passed,
                    group_sizes=WIDTHS[self.profile])


def run(study,folder,pin,paths,index,model):
    plan = study.registered(folder,pin)
    check(type(index) is int and 0<=index<len(plan["jobs"]),"invalid index")
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue")
    check(study.lib["driver"]["platform"]()==plan["host"] and shutil.disk_usage(folder).free>10*g["GIB"],
          "host or free storage")
    check(encode(study.plan(*builds(paths)))==encode(plan),"changed binary")
    previous = study.history(folder,pin,plan,index)[2]
    if index:
        review = study.replay(folder,pin,True)
        check(not any(item in ("control_id_drift","foreign_ticket","sampled_at_or_above_12_gib")
                      for issue in review["failures"] for item in issue["failures"]),"unsafe earlier attempt")
    job = plan["jobs"][index]
    group = job["group"]
    stem = f"{index:02}"
    write(folder/(stem+".attempt.json"),encode(dict(plan=pin,index=index,previous=previous)))
    with tempfile.TemporaryDirectory(prefix="selective-") as tmp:
        kept,trace = g["capture"](study,paths[group],model,job,
                                  plan["registered_cli"][str(group)],previous,Path(tmp))
    write(folder/(stem+".result.json"),kept)
    write(folder/(stem+".trace.json"),encode(trace))
    report = study.replay(folder,pin,True)
    print(json.dumps(dict(index=index,n=job["n"],case=job["name"],group=group,
                          sampled_peak_gib=trace["sampled_peak_bytes"]/g["GIB"],failures=report["failures"])))
    check(not any(item!="quality_loss" for issue in report["failures"] for item in issue["failures"]),
          "unsafe measurement, see partial replay")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay"):
        p = modes.add_parser(mode)
        p.add_argument("folder",type=Path)
        if mode=="init":
            p.add_argument("--profile",required=True,choices=WIDTHS)
        else:
            p.add_argument("--pin",required=True)
        if mode!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        else:
            p.add_argument("--index",type=int,required=True)
        if mode!="replay":
            p.add_argument("--g64",type=Path,required=True)
            p.add_argument("--candidate",type=Path,required=True)
        else:
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action=="init":
        profile = args.profile
    else:
        profile = json.loads(bounded(args.folder/"plan.json",args.pin))["profile"]
    check(profile in WIDTHS,"unknown profile")
    if args.action=="run":
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
    study = Screen(args.tokenizer,profile)
    if args.action!="replay":
        paths = {64:args.g64.resolve(strict=True),profile:args.candidate.resolve(strict=True)}
    if args.action=="init":
        plan = study.plan(*builds(paths))
        args.folder.mkdir(mode=0o700,parents=True)
        write(args.folder/"plan.json",encode(plan))
        print(digest(encode(plan)))
    elif args.action=="run":
        run(study,args.folder,args.pin,paths,args.index,model)
    else:
        print(json.dumps(study.replay(args.folder,args.pin,args.partial,args.evidence),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
