"""Crossover of three station labels in two previously evaluated documents.

init and replay are offline. Only run launches a stock CLI process. The
optional --repo selects a trusted checkout or offline review bundle.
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
RECALL = "Research/ProjectRecall/recall.py"
DEPENDENCIES = [RECALL, "Research/ProjectRecall/controls.jsonl"] + [
    "scripts/"+k+".py" for k in ("project/quality project/workload project/support long_context "
                                "context_capacity compare weight_residency resident_memory").split()]
HELPERS = "b2bc7946523cec773581110ac7dd4d2fb9acbf4fa855d8731b5742982bf76977"
PRIMARY = "80f2a851f338468a90d7cb5abf639a5d908b858e9fc583f93e2b08cf95e7405f"
EVIDENCE = "099417f0434a1b576f143b686058cdafd8a9c7d354e4921d149c57255bfe1762"
DISPLAYED = "636bec257de5717aa4c7f6ebd1902bf78233acca98139fdf798dc1738e605210"
LABELS = ("Birch","Elm","Maple")
TOKENS = {"Birch":86988,"Elm":64229,"Maple":43470}
QUERIES = LABELS+("Oak",)
SEQUENCE = ((0,1),(0,2),(1,2),(1,1))
N, WIDTH, REUSE, START = 32704,2044,30660,32656


class Invalid(ValueError):
    pass


def check(ok,message):
    if not ok:
        raise Invalid(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def stamp(obj):
    return digest(encode(obj))


def helpers(repo):
    """Never execute files from a trial folder. Verify the whole recall import set."""
    repo = repo.resolve(strict=True)
    hashes = {}
    for name in DEPENDENCIES:
        path = repo/name
        check(path.is_file() and path.resolve()==path,"unexpected helper path")
        hashes[name] = digest(path.read_bytes())
    check(stamp(hashes)==HELPERS,"unregistered recall sources")
    return runpy.run_path(str(repo/RECALL))


def originals(r,tok,folder):
    plan,packets = r["prepare"](tok)
    answers,pin,end = r["verify"](folder/"records",PRIMARY,plan,packets,tok)
    check(pin==EVIDENCE,"changed original results")
    raw = (folder/"verified.json").read_bytes()
    summary = r["report"](tok,plan,packets,answers)
    check(digest(raw)==DISPLAYED and encode(r["parse"](raw))==
          encode(dict(plan_sha256=PRIMARY,evidence_sha256=pin,**summary)),"changed original scores")
    for doc in summary["documents"]:
        singles = {s["station"]:s for s in doc["singles"]}
        check(singles["Elm"]["bare_code"] and singles["Elm"]["other_station"]=="Maple"
              and all(singles[x]["exact"] for x in ("Birch","Maple","Oak")),"different prior association")
    return plan,packets,answers,end,summary["total"]


def rotate(offset):
    return LABELS[offset:]+LABELS[:offset]


def audit(tok,source,changed,positions,offset):
    """The only differences allowed are one label ID in each selected source record."""
    labels = rotate(offset)
    sites = [positions[k]+3 for k in LABELS]
    check(len(source)==len(changed)==N and changed[START:]==source[START:],"changed question or length")
    check([j for j,(a,b) in enumerate(zip(source,changed,strict=True)) if a!=b]==(sites if offset else []),
          "unexpected token changes")
    for slot,name in zip(sites,labels,strict=True):
        check(changed[slot]==TOKENS[name] and tok.encode(" "+name,add_special_tokens=False).ids==[TOKENS[name]],
              "wrong station token")


def layout(base,packet,answers,doc,offset,index,tok):
    slots = base["positions"]
    check(doc in (0,1) and offset in (0,1,2) and base["index"]==doc and base["split"]=="archive"
          and [slots[n] for n in LABELS]==[5242+doc,14050,22858],"unexpected prior layout")
    labels = rotate(offset)
    mapping = dict(zip(LABELS,labels,strict=True))
    name_at = {x:mapping.get(x,x) for x in slots}
    positions = {name_at[x]:pos for x,pos in slots.items()}
    targets = {name_at[x]:code for x,code in packet["targets"].items()}
    check(len(targets)==len(positions)==len(set(targets.values()))==8,"ambiguous targets")
    turns,prompts,controls = [],{},[]
    previous = []
    for ordinal,(ref,ids) in enumerate(zip(base["turns"],answers,strict=True)):
        question = ref["name"]
        if question not in (*QUERIES,"list"):
            continue
        original = packet["prompts"][question]
        check(stamp(original)==ref["prompt_sha256"],"unpaired prior question")
        changed = original.copy()
        for old,new in mapping.items():
            site = slots[old]+3
            check(original[site]==TOKENS[old],"unexpected source token")
            changed[site] = TOKENS[new]
        audit(tok,original,changed,slots,offset)
        for name,pos in positions.items():
            record = tok.encode(f"\n[Station {name}] code = {targets[name]}\n",add_special_tokens=False).ids
            check(changed[pos:pos+len(record)]==record,"station or code moved")
        check(prompts.setdefault(question,changed)==changed,"list changed between bookends")
        common = next((j for j,(x,y) in enumerate(zip(previous,changed)) if x!=y),len(previous))
        reuse = min(common,N-1)//WIDTH*WIDTH
        check(common<N and reuse==ref["reused"]==(REUSE if previous else 0),"different prefill boundaries")
        turns.append(dict(name=question,source_index=ordinal,source_prompt_sha256=ref["prompt_sha256"],
                          source_ids_sha256=stamp(ids),prompt_sha256=stamp(changed),common=common,reused=reuse))
        controls.append(ids)
        previous = changed
    check(len(turns)==6 and set(prompts)==set(QUERIES)|{"list"} and turns[0]["name"]==turns[-1]["name"]=="list"
          and turns[0]["prompt_sha256"]==turns[-1]["prompt_sha256"] and controls[0]==controls[-1],
          "incomplete list or singleton pairing")
    job = dict(index=index,source_document=doc,document=base["document"],rotation=offset,
               labels=list(labels),positions=positions,changed_offsets=[slots[x]+3 for x in LABELS] if offset else [],
               turns=turns)
    data = dict(prompts=prompts,targets=targets,controls=controls,source_job=packet["job"])
    return job,data


class Study:
    def __init__(self,repo,tokenizer):
        self.r = helpers(repo)
        self.tok = self.r["Q"]["WORK"]["tokenizer"](tokenizer)
        folder = repo/"docs/prefill/project-cycle/evidence/recall"
        base,packets,answers,end,total = originals(self.r,self.tok,folder)
        self.total = total
        def make(doc,offset,i):
            return layout(base["jobs"][doc],packets[doc],answers[doc],doc,offset,i,self.tok)
        self.controls = [make(doc,0,None) for doc in (0,1)]
        self.jobs,self.packets = map(list,zip(*(make(d,s,i) for i,(d,s) in enumerate(SEQUENCE)),strict=True))
        self.plan = dict(schema=1,runner=digest(Path(__file__).read_bytes()),helpers=HELPERS,
                         parent_plan=PRIMARY,parent_evidence=EVIDENCE,parent_displayed=DISPLAYED,primary_end=end,
                         binary=base["binary"],host=base["host"],profile=base["profile"],options=base["options"],
                         command="probe",independent="--independent-ids",length=N,width=WIDTH,limit=64,
                         parent_label_ids=TOKENS,originals=[job for job,_ in self.controls],jobs=self.jobs,
                         interpretation="Changed layouts only. Count a bare six-digit Elm response matching the "
                         "current Maple code, and a bare response for the label at 14050 matching the code at "
                         "22858. Report both, neither and other responses. No causal inference.")
        self.pin = self.r["plan_hash"](self.plan)

    def verify(self,root,pin,count=4):
        r = self.r
        check(pin==self.pin and (root/"plan.json").read_bytes()==encode(self.plan)+b"\n","wrong registration")
        wanted = {"plan.json"}|{f"{i:02}.{part}.json" for i in range(count) for part in ("attempt","result")}
        check({p.name for p in root.iterdir()}==wanted and all(p.is_file() and not p.is_symlink()
              for p in root.iterdir()),"extra or missing records")
        outputs,end = [],self.plan["primary_end"]
        for i in range(count):
            attempt = dict(index=i,plan=pin)
            check((root/f"{i:02}.attempt.json").read_bytes()==encode(attempt)+b"\n","wrong attempt marker")
            record = r["parse"]((root/f"{i:02}.result.json").read_bytes())
            fixed = dict(attempt,host=r["HOST"],binary=r["CLI"],profile=stamp(self.plan["profile"]),
                         power_start="AC Power",power_end="AC Power",swapouts=0)
            check(set(record)==set(fixed)|{"started","ended","elapsed_s","rows","normalized_sha256"} and
                  encode({k:record[k] for k in fixed})==encode(fixed),"incorrect trial metadata")
            a,b,t = record["started"],record["ended"],record["elapsed_s"]
            check(all(r["positive"](v) for v in (a,b,t)) and end<=a<b and abs(b-a-t)<.5 and t<=r["TIMEOUT"],
                  "overlap or invalid clocks")
            ids = r["unpack"](self.tok,record,self.jobs[i],self.packets[i])
            check(ids[0]==ids[-1],"fresh and reused list IDs differ")
            outputs.append(ids)
            end = b
        return outputs,stamp({k:r["file_hash"](root/k) for k in wanted})

    def run(self,root,pin,index,cli,model):
        r = self.r
        check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and r["host"]()==r["HOST"],
              "host or queue mismatch")
        self.verify(root,pin,index)
        def identity():
            check(r["file_hash"](cli)==r["CLI"] and all(r["file_hash"](model/k)==v
                  for k,v in self.plan["profile"].items()),"stock CLI or checkpoint changed")
        job,packet = self.jobs[index],self.packets[index]
        identity()
        attempt = dict(index=index,plan=pin)
        with tempfile.TemporaryDirectory(prefix="positions-") as tmp:
            command = [cli,"probe"]
            for i,turn in enumerate(job["turns"]):
                path = Path(tmp)/f"{i:02}.ids.json"
                path.write_bytes(encode(packet["prompts"][turn["name"]]))
                check(r["file_hash"](path)==turn["prompt_sha256"],"changed question")
                if i:
                    command.append("--independent-ids")
                command.append(path)
            r["write"](root/f"{index:02}.attempt.json",attempt)
            raw,clocks = r["execute"](command+r["OPTIONS"],model)
        identity()
        record = dict(attempt,host=r["HOST"],binary=r["CLI"],profile=stamp(self.plan["profile"]),
                      **clocks,**r["compact"](self.tok,raw,job,packet))
        r["unpack"](self.tok,record,job,packet)
        r["write"](root/f"{index:02}.result.json",record)
        self.verify(root,pin,index+1)

    def score(self,job,packet,batch):
        r = self.r
        check(len(batch)==6 and batch[0]==batch[-1],"unequal list controls")
        changed = []
        for turn,ids,source in zip(job["turns"],batch,packet["controls"],strict=True):
            differences = [i for i,(a,b) in enumerate(zip(ids,source,strict=True)) if a!=b]
            answer = r["visible"](self.tok,ids)[0]
            changed.append(dict(name=turn["name"],ids_sha256=stamp(ids),different_ids=len(differences),
                                first_difference=differences[0] if differences else None,
                                same_visible=answer==r["visible"](self.tok,source)[0]))
        targets,pos = packet["targets"],job["positions"]
        ordered = packet["source_job"]["request_order"]
        score = r["prior"]["score"](self.tok,batch[0],records=([targets[x] for x in ordered],range(8)))
        single = []
        for turn,ids in zip(job["turns"][1:-1],batch[1:-1],strict=True):
            label = turn["name"]
            item = r["grade"](self.tok,ids,label,targets,pos[label])
            returned = label if item["exact"] else item["other_station"] if item["bare_code"] else None
            single.append(dict(item,matched_label=returned,matched_position=pos.get(returned)))
        return dict(document=job["document"],rotation=job["rotation"],labels=job["labels"],
                    original_comparison=changed,singles=single,pattern=pattern(single),
                    list_positions=score["correct_positions"],list_exact=score["exact_answer"])

    def replay(self,root,pin,evidence=None):
        outputs,checksum = self.verify(root,pin)
        check(evidence is None or evidence==checksum,"changed evidence")
        original = [self.score(job,p,p["controls"]) for job,p in self.controls]
        trials = [self.score(job,p,b) for job,p,b in zip(self.jobs,self.packets,outputs,strict=True)]
        oak_crosscheck = {}
        for doc in ("dictionary","logbook"):
            rows = [t for t in original+trials if t["document"]==doc]
            oak = [c for t in rows for c in t["original_comparison"] if c["name"]=="Oak"]
            oak_crosscheck[doc] = dict(identical_ids=len({c["ids_sha256"] for c in oak})==1,
                                      identical_visible=all(c["same_visible"] for c in oak))
        return dict(plan_sha256=pin,evidence_sha256=checksum,parent_evidence=EVIDENCE,
                    prior_all_documents=self.total,originals=original,trials=trials,changed=summarize(trials),
                    new_processes=4,changed_layout_singles=16,matched_fresh_reused_ids=256,oak=oak_crosscheck,
                    release_qualified=False,
                    scope="Historical controls and two seen documents, with fixed physical codes. "
                          "Moving labels changes context. Absolute position, code, neighboring text and chunk "
                          "remain linked. Birch and Oak have prior correct answers. Neither is a neutral standard.")


def pattern(single):
    elm, = [s for s in single if s["station"]=="Elm"]
    middle, = [s for s in single if s["position"]==14050]
    label = elm["matched_label"]=="Maple"
    position = middle["matched_position"]==22858
    return dict(elm_to_maple=label,middle_to_late=position,
                outcome="both" if label and position else "label_only" if label else
                "position_only" if position else "neither",
                elm_exact=elm["exact"],middle_exact=middle["exact"])


def summarize(trials):
    items = [item for t in trials for item in t["singles"]]
    def tally(subset):
        return dict(count=len(subset),exact=sum(x["exact"] for x in subset),
                    nonbare=sum(not x["bare_code"] for x in subset))
    return dict(layouts=len(trials),patterns=dict(Counter(t["pattern"]["outcome"] for t in trials)),
                elm_to_maple=sum(t["pattern"]["elm_to_maple"] for t in trials),
                middle_to_late=sum(t["pattern"]["middle_to_late"] for t in trials),
                by_station={name:tally([x for x in items if x["station"]==name]) for name in QUERIES},
                by_position={str(pos):tally([x for x in items if x["position"]==pos])
                             for pos in sorted({s["position"] for s in items})},
                oak_all_ids_unchanged=sum(c["different_ids"]==0 for t in trials
                                          for c in t["original_comparison"] if c["name"]=="Oak"))


def replay(folder,pin,tokenizer,repo=ROOT,evidence=None):
    return Study(repo,tokenizer).replay(folder,pin,evidence)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","replay"):
        p = modes.add_parser(action)
        p.add_argument("folder",type=Path)
        p.add_argument("--repo",type=Path,default=ROOT)
        if action!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        if action!="init":
            p.add_argument("--pin",required=True)
        if action=="run":
            p.add_argument("--cli",type=Path,required=True)
            p.add_argument("--index",type=int,choices=range(4),required=True)
        if action=="replay":
            p.add_argument("--evidence")
    a = parser.parse_args()
    os.umask(0o077)
    try:
        tokenizer = a.tokenizer if a.action!="run" else Path(os.environ["OSCILLA_MODEL_DIR"])/"tokenizer.json"
        study = Study(a.repo,tokenizer)
        if a.action=="init":
            a.folder.mkdir(mode=0o700,parents=True)
            study.r["write"](a.folder/"plan.json",study.plan)
            print(study.pin)
        elif a.action=="run":
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,study.r["interrupt"])
            study.run(a.folder,a.pin,a.index,a.cli.resolve(strict=True),tokenizer.parent)
            print(f"Verified paired lists and four single queries for trial {a.index}")
        else:
            print(json.dumps(study.replay(a.folder,a.pin,a.evidence),indent=2,allow_nan=False))
    except Exception as exc:
        raise SystemExit(str(exc) if isinstance(exc,Invalid) else "Position check failed ("+type(exc).__name__+")") from None
