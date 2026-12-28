"""Bind two previously seen logbooks to the frozen K32 screen and G64 controls."""
from hashlib import sha256
from pathlib import Path
import runpy
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SCREEN="52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
STAGE="5811a6aafeed278cc7719f0377ad903f343f5480318a13a878d0bf5619f395d0"
N=32704
CASES=("held_out_logbook","archive_logbook")
ARMS=(64,"k32")
INDICES=(8,9,12,13)


def load(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("helper identity")
    return runpy.run_path(str(path))


s=load(HERE.parent/"ProjectSelective/screen.py",SCREEN)
stage=load(HERE/"stage.py",STAGE)
g=s["g"]
check,digest,encode,bounded,write=(g[k] for k in ("check","digest","encode","bounded","write"))
lib=g["library"](ROOT)
stamp=lib["quality"]["stamp"]


def valid(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}",x) and x!="0"*64


def inputs(tok):
    # Only the two logbooks from the old wording experiment. No dictionary or new panel.
    for text in [" ",*"0123456789","012345 678901"]:
        ids=[220 if c==" " else 15+int(c) for c in text]
        check(tok.encode(text,add_special_tokens=False).ids==ids and tok.decode(ids)==text,
              "unexpected digit or separator encoding")
    quality=lib["quality"]
    src=quality["prior"]
    wording=lib["parse"](bounded(quality["REGISTERED"],lib["STUDY"]))
    data={}
    for job in wording["jobs"]:
        if job["arm"]!="original" or job["document"]!="logbook":
            continue
        name=job["split"]+"_logbook"
        check(name in CASES and (N,name) not in data,"logbook inventory")
        tokens,sites=src["prompt"](tok,N,job["seed"],document="logbook")
        raw=encode(tokens)[:-1]
        check(lib["valid_ids"](tokens,N) and sites==job["record_starts"] and stamp(tokens)==job["prompt_sha256"]
              and digest(raw)==stage["PROMPTS"][f"{N}/{name}"],"registered document drift")
        data[N,name]=(raw,job,None,None)
    check(len(data)==2,"missing logbook")
    return data


def old_plan(parent,binary):
    """Reproduce screen.py's registration, using only the immutable preceding job descriptors."""
    check(valid(binary) and binary not in {*parent["registered_cli"].values(),lib["CLI"]},"K32 registration")
    jobs=[]
    for i,key in enumerate(s["ORDER"]):
        old,=[x for x in parent["jobs"] if (x["n"],x["name"],x["group"])==(*key,64)]
        for arm in (ARMS if i%4 in (0,1) else ARMS[::-1]):
            jobs.append(dict(old,index=len(jobs),group=arm,
                             allocated=g["LENGTHS"][key[0]]*(46080 if arm==64 else 48640)))
    stages={str(k):s["STAGES"][k] for k in ARMS}
    objects=dict(zip(g["OBJECTS"],parent["objects"],strict=True))
    return dict(parent,schema=2,parent=s["PARENT"],collector=s["G32"],runner=SCREEN,
                reserved=s["PANEL"],profile="k32",groups=s["WIDTHS"]["k32"],stage=stages,
                registered_cli={"64":parent["registered_cli"]["64"],"k32":binary},jobs=jobs,
                build_inputs={k:digest(encode(dict(stage=v,objects=objects))) for k,v in stages.items()},
                target="No new field, raw slot, strict, format, visible or stop loss. More "
                       "fields or exact answers at 32704. Also compare matched TTFT and forced completion. "
                       "No release or exact-profile claim.")


class Prior(s["Screen"]):
    def __init__(self,tokenizer,screen):
        folder,pin,evidence=screen
        root=Path(folder)
        check(valid(pin) and valid(evidence) and not root.is_symlink(),"prior identifiers")
        self.tok,self.lib,self.profile=lib["work"]["tokenizer"](tokenizer),lib,"k32"
        self.data=inputs(self.tok)
        parent=lib["parse"](bounded(s["EVIDENCE"]/"plan.json",s["PARENT"]))
        raw=bounded(root/"plan.json",pin)
        plan=old_plan(parent,lib["parse"](raw)["registered_cli"]["k32"])
        check(raw==encode(plan) and plan["checkpoint"]==lib["assets"]["checkpoint_sha256"],"prior plan")
        self.objects=dict(zip(g["OBJECTS"],plan["objects"],strict=True))
        self.blocked={lib["CLI"],*parent["registered_cli"].values(),*plan["registered_cli"].values()}
        count=len(list(root.glob("*.trace.json")))
        check(14<=count<=len(plan["jobs"]),"prior K32 screen required through row 13")
        files={"plan.json":pin}
        prev,end=pin,0
        self.controls={}
        for i,j in enumerate(plan["jobs"][:count]):
            blobs=[]
            for suffix in ("attempt","result","trace"):
                key=f"{i:02}.{suffix}.json"
                data=bounded(root/key)
                files[key]=digest(data)
                blobs.append(data)
            attempt,result,trace=blobs
            check(attempt==encode(dict(plan=pin,index=i,previous=prev)),"prior attempt")
            t=lib["parse"](trace)
            arm=j["group"]
            binary=plan["registered_cli"][str(arm)]
            lib["fields"](t,"prior trace",index=i,binary_sha256=binary,previous_sha256=prev,command=j["command"])
            check(type(t["spawn_ns"]) is int and t["spawn_ns"]>end and lib["positive"](t["wall_s"]),
                  "prior chronology")
            if i in INDICES:
                name=j["name"]
                check((j["n"],name) in self.data and
                      j["prompt_file_sha256"]==digest(self.data[N,name][0]),"different source input")
                row,proc,end=self.validate(result,t,j,binary,prev,end)
                ids=row["token_ids"]
                check(proc["sampled_peak_bytes"]<12*g["GIB"],"prior memory limit")
                if arm==64:
                    check(stamp(ids)==j["control"]["ids_sha256"],"unassisted G64 control drift")
                self.controls[name,arm]=(ids,dict(index=i,prior_ids=stamp(ids),result=t["result_sha256"]))
            else:
                # Other trials are included in the external evidence pin, not rescored.
                end=t["spawn_ns"]+round(t["wall_s"]*1e9)
            prev=digest(trace)
        check(set(self.controls)=={(c,a) for c in CASES for a in ARMS},"prior pairs")
        check(set(files)=={p.name for p in root.iterdir()} and digest(encode(files))==evidence,
              "prior evidence drift")
        self.after=end
        self.binding=dict(plan=pin,evidence=evidence,executables=plan["registered_cli"],
                          rows_bound=count,rows_replayed=list(INDICES))
