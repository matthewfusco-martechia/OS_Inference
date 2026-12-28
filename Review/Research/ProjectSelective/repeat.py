"""Reverse each seen pair with exactly the registered binaries after a complete quality win."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal

HERE = Path(__file__).resolve().parent
SCREEN = "52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
if sha256((HERE/"screen.py").read_bytes()).hexdigest()!=SCREEN:
    raise ValueError("unexpected screen source")
s = runpy.run_path(str(HERE/"screen.py"))
g,check,encode,digest,bounded = (s[k] for k in ("g","check","encode","digest","bounded"))


class Repeat(s["Screen"]):
    def __init__(self,tokenizer,folder,pin,evidence):
        profile = json.loads(bounded(folder/"plan.json",pin))["profile"]
        first = s["Screen"](tokenizer,profile)
        self.first = first.replay(folder,pin,evidence=evidence)
        check(self.first["eligible_for_unseen"],"incomplete or failed initial quality comparison")
        self.registration = first.registered(folder,pin)
        results,_,_ = first.history(folder,pin,self.registration,18)
        self.ids = {key:row["token_ids"] for key,(row,_) in results.items()}
        last = first.lib["parse"](bounded(folder/"17.trace.json"))
        self.earliest_ns = last["spawn_ns"]+round(last["wall_s"]*1e9)
        super().__init__(tokenizer,profile)

    def plan(self,pins,objects):
        initial = super().plan(pins,objects)
        check(encode(initial)==encode(self.registration),"different binary, build or panel")
        return dict(initial,runner=digest(Path(__file__).read_bytes()),screen_runner=SCREEN,
                    first_pin=self.first["plan_sha256"],first_evidence=self.first["evidence_sha256"],
                    jobs=[dict(initial["jobs"][i^1],index=i) for i in range(18)],
                    target="Every arm reproduces all 64 predictions. Preserve the quality gate. "
                           "Report both orders, per-input averages and combined means without selection.")

    def validate(self,kept,trace,job,binary,previous,end):
        row,proc,finish = super().validate(kept,trace,job,binary,previous,max(end,self.earliest_ns))
        key = (job["n"],job["name"],job["group"])
        check(self.ids[key]==row["token_ids"],"first or post-stop prediction changed on repeat")
        return row,proc,finish

    def summarize(self,pin,stamp,count,pairs,issues,partial):
        review = super().summarize(pin,stamp,count,pairs,issues,partial)
        complete = review["complete"] and not partial
        by_prompt = []
        all_pairs = []
        for left,right in zip(self.first["pairs"],pairs):
            n = right["n"]
            name = right["name"]
            check((n,name)==(left["n"],left["name"]),"repeat mapping")
            by_prompt.append(dict(n=n,name=name,paired=s["latency"]([left,right])[str(n)]))
            all_pairs.extend((left,right))
        pooled = s["latency"](all_pairs)
        metrics = ("ttft_s","forced_completion_s")
        sizes = ("8192","32704")
        nonregression = complete and all(pooled[n][m]["candidate_over_control"]<=1
                                         for m in metrics for n in sizes)
        each_order = complete and all(t[n][m]["candidate_over_control"]<=1
                    for t in (self.first["latency"],review["latency"]) for m in metrics for n in sizes)
        return dict(review,prior_latency=self.first["latency"],both_orders=pooled,
                    matched_prompts=by_prompt,forced_ids_checked_against_first=count*64,
                    no_mean_loss_either_size=nonregression,no_mean_loss_either_size_in_both_orders=each_order,
                    repeat_screen_passed=each_order and review["eligible_for_unseen"],
                    first_plan=self.first["plan_sha256"],first_evidence=self.first["evidence_sha256"],
                    scope="Previously measured prompts. The pooled and per-order time screens are separate. "
                          "Two observations per arm do not establish a latency distribution.")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay"):
        p = modes.add_parser(mode)
        p.add_argument("folder",type=Path)
        p.add_argument("--first",required=True,type=Path)
        p.add_argument("--first-pin",required=True)
        p.add_argument("--first-evidence",required=True)
        if mode!="init":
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
    if args.action=="run":
        model = Path(os.environ["OSCILLA_MODEL_DIR"])
        args.tokenizer = model/"tokenizer.json"
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
    study = Repeat(args.tokenizer,args.first,args.first_pin,args.first_evidence)
    if args.action!="replay":
        paths = {64:args.g64.resolve(strict=True),study.profile:args.candidate.resolve(strict=True)}
    if args.action=="init":
        plan = study.plan(*s["builds"](paths))
        args.folder.mkdir(mode=0o700,parents=True)
        g["write"](args.folder/"plan.json",encode(plan))
        print(digest(encode(plan)))
    elif args.action=="run":
        s["run"](study,args.folder,args.pin,paths,args.index,model)
    else:
        print(json.dumps(study.replay(args.folder,args.pin,args.partial,args.evidence),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
