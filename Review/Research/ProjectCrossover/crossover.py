"""Fixed station-name intervention on four unseen synthetic maintenance logs.

One stock process per request. Only 'run' invokes the model. All other
operations, including regeneration of every input, are offline checks.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPS = ["Research/ProjectRecall/recall.py"]+["scripts/"+k+".py" for k in (
    "project/quality project/workload project/support long_context context_capacity "
    "compare weight_residency resident_memory").split()]
LIB = "d74702bab2d088193a52f76a99d87202ca9fee96d725418f8076b6a4a704cb2c"
N, SHORT = 32704,8192
STARTS = {N:[1001,5243,9809,14050,18617,22858,27424,31665],
          SHORT:[265,1321,2456,3510,4645,5699,6834,7889]}
TOKENS = {"Elm":64229,"Ash":14595,"Hazel":75379}
LABELS = ("Elm","Ash")
ROLES = ("target","neighbor")
# Document, length, seed, zero-based target slot, codes in physical order,
# then layout (E or A) and question (target or unchanged Hazel).
PANEL = (
    (4,SHORT,931256886,3,"156972 392112 565467 295275 627358 514417 795028 415941","ET AT"),
    (0,N,931256114,3,"297153 535276 835481 122489 718255 852793 929713 895434","ET EH AH AT"),
    (1,N,931256307,4,"971949 759609 621956 950157 956330 248975 607175 614217","AT AH EH ET"),
    (2,N,931256500,4,"746450 289670 413426 224821 278506 423006 437985 417646","EH ET AT AH"),
    (3,N,931256693,3,"766001 106898 457978 617569 625082 557234 508629 384055","AH AT ET EH"),
    (5,SHORT,931257079,4,"169911 108501 259940 574186 376265 150488 889838 480427","AT ET"),
)


class Invalid(ValueError):
    pass


def check(ok,reason):
    if not ok:
        raise Invalid(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def stamp(obj):
    return digest(encode(obj))


def library(repo):
    repo = repo.resolve(strict=True)
    hashes = {}
    for name in DEPS:
        path = repo/name
        check(path.resolve()==path and path.is_file(),"helper location")
        hashes[name] = digest(path.read_bytes())
    check(stamp(hashes)==LIB,"changed recall sources")
    return runpy.run_path(str(repo/DEPS[0]))


def paired(left,right,n,slot,role):
    """Only one record and, when that record is requested, its query may change."""
    sites = [STARTS[n][slot]+3]+([n-48+23] if role=="target" else [])
    check(role in ROLES and slot in (3,4) and len(left)==len(right)==n,"pair dimensions")
    check([i for i,(x,y) in enumerate(zip(left,right)) if x!=y]==sites,"unpaired token")
    check(all(left[i]==TOKENS["Elm"] and right[i]==TOKENS["Ash"] for i in sites),"wrong label")
    return sites


def prepare(r,tok):
    prior = r["prior"]
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    tails = {k:r["single"](tok,k) for k in TOKENS}
    for k,t in tails.items():
        check(len(t)==48 and t[23]==TOKENS[k] and ids(" "+k)==[TOKENS[k]],"token width")
    earlier = [0]+[v[2] for v in r["Q"]["PAIRS"]]
    seen = {c for s in earlier for c in prior["records_for_seed"](s)[0]}
    docs,jobs,prompts = [],[],[]
    for doc,n,seed,slot,values,order in PANEL:
        starts,codes = STARTS[n],values.split()
        check(len(set(codes))==8 and not seen.intersection(codes) and
              tuple(codes)==prior["records_for_seed"](seed)[0],"duplicate or changed codes")
        seen.update(codes)
        base,positions = prior["prompt"](tok,n,seed,document="logbook")
        check(starts==positions and len(base)==n,"record geometry")
        context = base[:-48]
        raw = tok.decode(context,skip_special_tokens=False)
        check(all(raw.count(c)==1 for c in codes) and raw.count("[Station ")==8 and
              raw.count("Elm")==raw.count("Hazel")==1 and "Ash" not in raw,"ambiguous input")
        body = list(context)
        # Assign Hazel and the target to opposite middle slots before the comparison.
        body[starts[7-slot]+3] = TOKENS["Hazel"]
        by_key = {}
        for item in order.split():
            label = LABELS[int(item[0]=="A")]
            role = ROLES[int(item[1]=="H")]
            query = label if role=="target" else "Hazel"
            names = list(prior["NAMES"])
            names[slot],names[7-slot] = label,"Hazel"
            prompt = body+tails[query]
            prompt[starts[slot]+3] = TOKENS[label]
            for pos,name,code in zip(starts,names,codes,strict=True):
                record = ids(f"\n[Station {name}] code = {code}\n")
                check(pos+len(record)<=n-48 and prompt[pos:pos+len(record)]==record,"record drift")
            check(prompt[-48:]==tails[query] and names.count(query)==1 and
                  all(type(x) is int and 0<=x<151936 for x in prompt),"bad query or IDs")
            by_key[label,role] = prompt
            jobs.append(dict(index=len(jobs),document=doc,n=n,width=2044 if n==N else 2048,
                             layout=label,role=role,station=query,position=starts[names.index(query)],
                             expected=codes[names.index(query)],names=names,prompt_sha256=stamp(prompt)))
            prompts.append(prompt)
        edits = {k:paired(by_key["Elm",k],by_key["Ash",k],n,slot,k)
                 for k in (ROLES if n==N else ("target",))}
        docs.append(dict(document=doc,n=n,seed=seed,anchor=n==SHORT,slot=slot,starts=starts,
                         source_sha256=stamp(base),physical_codes=codes,edits=edits))
    check(len(set(j["prompt_sha256"] for j in jobs))==len(jobs)==20,"duplicate or missing input")
    plan = dict(schema=1,script=digest(Path(__file__).read_bytes()),helpers=LIB,
                host=r["HOST"],binary=r["CLI"],profile=r["Q"]["WORK"]["prior"]["PROFILE"],
                command="probe",options=r["OPTIONS"],fresh_process=True,independent_ids_option=False,
                reused_tokens=0,forced_ids=64,
                tokens=TOKENS,documents=docs,jobs=jobs,
                primary="Four 32704-ID logbooks. Count per-document target exact transitions Elm to Ash. "
                        "Report each pair and the unweighted Ash-minus-Elm exact count. No selection.",
                secondary="Neighbor-only response and all-ID drift, bare Maple substitutions, "
                          "and two separate 8192-ID anchors. No cross-length pooling.")
    return plan,prompts


def check_output(r,tok,record,job,prompt):
    """Reconstruct the normalized single-turn stock object at either KV pitch."""
    check(type(record["rows"]) is list and len(record["rows"])==1,"one fresh answer required")
    row, = record["rows"]
    fixed = dict(r["STATIC"],reused_tokens=0,kv_allocated_bytes=((job["n"]+64+1024+511)//512)*512*46080)
    check(type(row) is dict and set(row)==set(fixed)|r["MEASURED"] and
          encode({k:row[k] for k in fixed})==encode(fixed),"stock settings or reuse")
    ids = row["token_ids"]
    check(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<151936 for x in ids),
          "invalid predictions")
    text = tok.decode(ids)
    ttft,tps,visible = row["ttft_s"],row["decode_tps"],row["first_text_s"]
    check(r["positive"](ttft) and r["positive"](tps) and
          all(type(row[k]) is int and 0<row[k]<=r["HOST"]["ram"] for k in
              ("resident_bytes","phys_footprint_peak_bytes")),"measurement")
    last = ttft+63/tps
    check((r["positive"](visible) and ttft<=visible<=last+.5) if text.strip() else visible is None,
          "text timing")
    check(last<=record["elapsed_s"]+.001 and job["prompt_sha256"]==stamp(prompt) and
          record["normalized_sha256"]==stamp(dict(row,prompt_ids=prompt,text=text)),"CLI digest or clock")
    return ids


class Study:
    def __init__(self,repo,tokenizer):
        self.r = library(repo)
        self.tok = self.r["Q"]["WORK"]["tokenizer"](tokenizer)
        self.plan,self.prompts = prepare(self.r,self.tok)
        self.pin = self.r["plan_hash"](self.plan)
        self.docs = {d["document"]:d for d in self.plan["documents"]}

    def init(self,folder):
        folder.mkdir(mode=0o700,parents=True)
        self.r["write"](folder/"plan.json",self.plan)
        return self.pin

    def verify(self,root,pin,count=20):
        check(type(count) is int and 0<=count<=20 and pin==self.pin,"wrong plan pin")
        files = {"plan.json"}|{f"{i:02}.{kind}.json" for i in range(count) for kind in ("attempt","result")}
        check(not root.is_symlink() and {p.name for p in root.iterdir()}==files and
              all(p.is_file() and not p.is_symlink() and p.stat().st_size<1<<20 for p in root.iterdir()),
              "incomplete or unregistered files")
        check((root/"plan.json").read_bytes()==encode(self.plan)+b"\n","changed plan")
        outputs,files,end = [],{"plan.json":pin},0
        for i,job in enumerate(self.plan["jobs"][:count]):
            attempt = dict(index=i,plan=pin)
            for kind in ("attempt","result"):
                name = f"{i:02}.{kind}.json"
                raw = (root/name).read_bytes()
                files[name] = digest(raw)
                obj = self.r["parse"](raw)
                check(raw==encode(obj)+b"\n","noncanonical record")
                if kind=="attempt":
                    check(raw==encode(attempt)+b"\n","wrong attempt")
            fixed = dict(attempt,host=self.r["HOST"],binary=self.r["CLI"],profile=stamp(self.plan["profile"]),
                         power_start="AC Power",power_end="AC Power",swapouts=0)
            check(set(obj)==set(fixed)|{"rows","started","ended","elapsed_s","normalized_sha256"} and
                  encode({k:obj[k] for k in fixed})==encode(fixed),"trial provenance")
            a,b,t = obj["started"],obj["ended"],obj["elapsed_s"]
            check(all(self.r["positive"](x) for x in (a,b,t)) and end<a<b and
                  abs(b-a-t)<.5 and t<=self.r["TIMEOUT"],"overlap or elapsed time")
            outputs.append(check_output(self.r,self.tok,obj,job,self.prompts[i]))
            end = b
        return outputs,files

    def run(self,root,pin,index,cli,model):
        r = self.r
        check(type(index) is int and 0<=index<20 and os.getenv("OS_CORE_QUEUE")==
              os.getenv("OS_LOCAL_M5_QUEUE")=="1" and r["host"]()==r["HOST"],"host or queue")
        self.verify(root,pin,index)
        def identity():
            check(r["file_hash"](cli)==r["CLI"] and all(r["file_hash"](model/f)==h
                  for f,h in self.plan["profile"].items()),"stock binary or checkpoint")
        identity()
        job,prompt = self.plan["jobs"][index],self.prompts[index]
        attempt = dict(index=index,plan=pin)
        with tempfile.TemporaryDirectory(prefix="station-") as tmp:
            path = Path(tmp)/"input.json"
            path.write_bytes(encode(prompt))
            check(r["file_hash"](path)==job["prompt_sha256"],"input drift")
            r["write"](root/f"{index:02}.attempt.json",attempt)
            raw,clocks = r["execute"]([cli,"probe",path,*r["OPTIONS"]],model)
        identity()
        check(r["file_hash"](root/"plan.json")==pin,"plan changed")
        item = {"turns":[{"name":job["station"]}]}
        packet = {"prompts":{job["station"]:prompt}}
        obj = dict(attempt,host=r["HOST"],binary=r["CLI"],profile=stamp(self.plan["profile"]),**clocks,
                   **r["compact"](self.tok,raw,item,packet))
        check_output(r,self.tok,obj,job,prompt)
        r["write"](root/f"{index:02}.result.json",obj)
        self.verify(root,pin,index+1)

    def score(self,outputs):
        events,decoded = {},{}
        for job,ids in zip(self.plan["jobs"],outputs,strict=True):
            doc,role,label = job["document"],job["role"],job["layout"]
            codes = self.docs[doc]["physical_codes"]
            targets = dict(zip(job["names"],codes,strict=True))
            station,position,n = job["station"],job["position"],job["n"]
            # Recall's pre-stop exact rule and diagnostic categories are unchanged.
            item = self.r["grade"](self.tok,ids,station,targets,position)
            check(targets[station]==job["expected"],"wrong answer key")
            # Its fixed 32704 region denominator is not appropriate for the short anchors.
            item["region"] = self.r["REGIONS"][3*position//n]
            events[doc,role,label] = dict(item,index=job["index"],expected=targets[station],
                maple=item["bare_code"] and item["other_station"]=="Maple",ids_sha256=stamp(ids))
            decoded[doc,role,label] = (self.r["visible"](self.tok,ids)[0],ids)

        def pair(doc,role):
            old,new = (events[doc,role,k] for k in LABELS)
            (s,a),(t,b) = (decoded[doc,role,k] for k in LABELS)
            check(old["position"]==new["position"] and old["expected"]==new["expected"],"wrong pair")
            return dict(Elm=old,Ash=new,visible_changed=s!=t,all_ids_equal=a==b,
                        exact_delta=int(new["exact"])-int(old["exact"]),
                        outcome=("both" if old["exact"] and new["exact"] else "elm_only" if old["exact"]
                                 else "ash_only" if new["exact"] else "neither"))
        long = [dict(document=i,target=pair(i,"target"),neighbor=pair(i,"neighbor")) for i in range(4)]
        anchors = [dict(document=i,target=pair(i,"target")) for i in (4,5)]
        def tally(role):
            rows = [v[role] for v in long]
            outcomes = Counter(p["outcome"] for p in rows)
            return dict(documents=4,exact_elm_layout=sum(p["Elm"]["exact"] for p in rows),
                        exact_ash_layout=sum(p["Ash"]["exact"] for p in rows),
                        ash_minus_elm=sum(p["exact_delta"] for p in rows),
                        outcomes={k:outcomes[k] for k in ("both","elm_only","ash_only","neither")},
                        visible_changes=sum(p["visible_changed"] for p in rows),
                        full_id_changes=sum(not p["all_ids_equal"] for p in rows),
                        bare_maple_by_layout={k:sum(p[k]["maple"] for p in rows) for k in LABELS})
        return dict(documents=long,anchors=anchors,target=tally("target"),neighbor=tally("neighbor"),
                    release_qualified=False,
                    scope="Four synthetic logbooks are the primary units. The target label changes in its "
                          "record and its question. The neighbor prompt changes only at that record. "
                          "Location, position-specific code and context are fixed within each document "
                          "but confounded across documents. No length, speed or general accuracy claim.")

    def calculate(self,folder,pin):
        outputs,files = self.verify(folder,pin)
        data = dict(plan_sha256=pin,evidence_sha256=stamp(files),**self.score(outputs))
        index = dict(schema=1,files=files,plan_sha256=pin,report_sha256=self.r["plan_hash"](data))
        return data,index

    def seal(self,root,out,pin):
        check(not out.exists() and not out.is_symlink(),"choose a new package")
        data,index = self.calculate(root,pin)
        receipt = self.r["plan_hash"](index)
        out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            package = Path(tmp)/"sealed"
            (package/"records").mkdir(parents=True,mode=0o700)
            for name,p in index["files"].items():
                raw = (root/name).read_bytes()
                check(digest(raw)==p,"changed trial input")
                (package/"records"/name).write_bytes(raw)
            self.r["write"](package/"verified.json",data)
            self.r["write"](package/"registry.json",index)
            self.replay(package,receipt)
            package.rename(out)
        return receipt

    def replay(self,folder,receipt):
        check(not folder.is_symlink() and {p.name for p in folder.iterdir()}==
              {"records","registry.json","verified.json"} and
              all(not p.is_symlink() for p in folder.iterdir()),"unexpected package")
        raw = (folder/"registry.json").read_bytes()
        check(digest(raw)==receipt,"wrong package stamp")
        data,index = self.calculate(folder/"records",self.r["parse"](raw)["plan_sha256"])
        check(encode(index)+b"\n"==raw and encode(data)+b"\n"==(folder/"verified.json").read_bytes(),
              "changed report or registry")
        return data


def replay(folder,stamp,tokenizer,repo=ROOT):
    return Study(repo,tokenizer).replay(folder,stamp)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","seal","replay"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        p.add_argument("--repo",type=Path,default=ROOT)
        if action=="run":
            p.add_argument("--cli",type=Path,required=True)
            p.add_argument("--index",type=int,choices=range(20),required=True)
        else:
            p.add_argument("--tokenizer",type=Path,required=True)
        if action in ("run","seal"):
            p.add_argument("--pin",required=True)
        if action=="seal":
            p.add_argument("output",type=Path)
        if action=="replay":
            p.add_argument("--stamp",required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        tok = Path(os.environ["OSCILLA_MODEL_DIR"])/"tokenizer.json" if args.action=="run" else args.tokenizer
        study = Study(args.repo,tok)
        if args.action=="init":
            print(study.init(args.folder))
        elif args.action=="run":
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,study.r["interrupt"])
            study.run(args.folder,args.pin,args.index,args.cli.resolve(strict=True),tok.parent)
            print("Verified fresh process",args.index)
        elif args.action=="seal":
            print(study.seal(args.folder,args.output,args.pin))
        else:
            print(json.dumps(study.replay(args.folder,args.stamp),indent=2,allow_nan=False))
    except Exception as exc:
        raise SystemExit(str(exc) if isinstance(exc,Invalid) else "Station check failed ("+type(exc).__name__+")") from None
