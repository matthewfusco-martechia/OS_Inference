"""Fresh 4-bit G64 paired probe. The candidate uses the aligned unscaled position profile."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import copy, deepcopy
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
SCRIPTS = HERE.parent/"ProjectSelective"
SCREEN = "52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca"
STAGER = "def915e8c48d7986ff323f83a219f578dd5d6e2ad09d96a32c78090a8b1f1e3e"
RECEIPT = "2a0a6d8671a8e833bce1a754642e88aac8de0756c5876db0dcc6d9f1acea10c5"
PROFILE = "native"
if sha256((SCRIPTS/"screen.py").read_bytes()).hexdigest()!=SCREEN:
    raise ValueError("changed screen source")
s = runpy.run_path(str(SCRIPTS/"screen.py"))
st = s["checked_source"](HERE/"stage.py",STAGER)
scope = st["SCOPE"]
g,check,encode,digest,bounded,write = (s[k] for k in ("g","check","encode","digest","bounded","write"))


def profiles(inputs,control,aligned):
    """Only the immutable configuration differs. No modification or checkpoint copy."""
    shared = {}
    for key,pin in inputs.items():
        if key=="config.json":
            continue
        a,b = control/key,aligned/key
        if key.endswith(".safetensors"):
            check(a.samefile(b),"weights are not shared across profiles")
        else:
            # The immutable 128K folder links its tokenizer files to the aligned profile.
            for p in (a,b):
                check(p.is_file() and 0<p.stat().st_size<64<<20 and digest(p.read_bytes())==pin,
                      "metadata differs")
        shared[key] = pin
    a = json.loads(bounded(control/"config.json",inputs["config.json"]))
    b = json.loads(bounded(aligned/"config.json",st["CONFIG"]))
    check(a["max_position_embeddings"]==131072 and b["max_position_embeddings"]==40960 and
          a["rope_scaling"]=={"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768} and
          b["rope_scaling"] is None and
          encode(b)==encode(dict(a,max_position_embeddings=40960,rope_scaling=None)),
          "additional model differences")
    return {**shared,"config.json":st["CONFIG"]}


def inspect_native(folder,binary,assets,stamp):
    """Apply the same open-descriptor and pathname checks to the native identity."""
    with ExitStack() as stack:
        files = {}
        for name,path in [("probe",binary)]+[(key,folder/key) for key in assets["order"]]:
            fd = os.open(path,os.O_RDONLY|os.O_NONBLOCK|os.O_CLOEXEC)
            f = stack.enter_context(os.fdopen(fd,"rb"))
            files[name] = (path,f,stamp(os.fstat(fd)))
        for name,(_,f,_) in files.items():
            h = sha256()
            while block := f.read(4<<20):
                h.update(block)
            if name=="probe":
                binary_pin = h.hexdigest()
            else:
                check(h.hexdigest()==assets["inputs_sha256"][name],"aligned checkpoint changed")
        for path,f,initial in files.values():
            check(initial==stamp(os.fstat(f.fileno()))==stamp(path.stat()),"input changed during capture")
    return dict(assets,binary_sha256=binary_pin)


def builds(paths):
    pins,objects = s["builds"]({64:paths[64]})
    cli = paths[PROFILE]
    check(cli.is_file() and os.access(cli,os.X_OK),"native probe required")
    receipt = json.loads(bounded(cli.parent/"stage.json",RECEIPT))
    for name,pin in receipt["output"].items():
        bounded(cli.parent/name,pin)
    native_linked = encode(dict(stage=RECEIPT,objects=dict(zip(g["OBJECTS"],objects,strict=True))))
    check(bounded(cli.parent/"build-inputs.json")==native_linked,"different linked dependencies")
    return {**pins,PROFILE:digest(cli.read_bytes())},objects


class Study(s["Screen"]):
    def __init__(self,tokenizer):
        super().__init__(tokenizer,PROFILE)
        assets = self.lib["assets"]
        table = {**assets["inputs_sha256"],"config.json":st["CONFIG"]}
        frames = b"".join((32).to_bytes(4,"big")+bytes.fromhex(table[k]) for k in assets["order"])
        check(digest(frames)==st["CHECKPOINT"] and len(table)==10,"native fingerprint")
        self.native_assets = dict(assets,inputs_sha256=table,checkpoint_sha256=st["CHECKPOINT"],execution=scope)

    def arm(self,group):
        check(group in self.groups,"unknown arm")
        if group==64:
            return self
        # The original sampler reads a study-local checkpoint. Keep the two identities separate.
        native = copy(self)
        def inspect(folder,binary):
            return inspect_native(folder,binary,self.native_assets,self.lib["reg"]["stamp"])
        native.lib = dict(self.lib,assets=self.native_assets,reg=dict(self.lib["reg"],inspect=inspect))
        return native

    def plan(self,pins,objects):
        old = deepcopy(self.parent)
        check(set(pins)==set(self.groups) and pins[64]==old["registered_cli"]["64"] and
              objects==old["objects"] and re.fullmatch("[a-f0-9]{64}",pins[PROFILE]) and
              pins[PROFILE] not in {*old["registered_cli"].values(),"0"*64,self.lib["CLI"]},
              "build registration")
        jobs = []
        for i,key in enumerate(s["ORDER"]):
            n,name = key
            source, = [j for j in old["jobs"] if (j["n"],j["name"],j["group"])==(*key,64)]
            prompt,_,control,_ = self.data[key]
            check(digest(prompt)==source["prompt_file_sha256"] and
                  self.lib["quality"]["stamp"](control)==source["control"]["ids_sha256"] and
                  n+64<=32768 and source["allocated"]==g["LENGTHS"][n]*46080,"control or length drift")
            for group in (self.groups if i%4 in (0,1) else self.groups[::-1]):
                native = group==PROFILE
                extra = ["--native-range",scope] if native else []
                jobs.append(dict(source,index=len(jobs),group=group,command=source["command"]+extra,
                                 checkpoint=st["CHECKPOINT"] if native else old["checkpoint"],
                                 policy="native" if native else "yarn4"))
        linked = dict(zip(g["OBJECTS"],objects,strict=True))
        stages = {"64":st["CONTROL"],PROFILE:RECEIPT}
        return dict(old,schema=3,runner=digest(Path(__file__).read_bytes()),collector=s["G32"],
                    paired_screen=SCREEN,parent=s["PARENT"],profile=PROFILE,native_domain=dict(st["DOMAIN"]),
                    native_scope=scope,native_inputs=dict(self.native_assets["inputs_sha256"]),
                    stage=stages,registered_cli={str(k):v for k,v in pins.items()},
                    build_inputs={k:digest(encode(dict(stage=v,objects=linked))) for k,v in stages.items()},
                    jobs=jobs,target="Position policy only. Fresh G64. No loss of any field, raw slot, "
                    "strict, format, visible or stop result, more long fields or strict successes. "
                    "Measure first ID and forced completion separately. No numerical parity claim.")

    def response(self,row,job):
        native = job["group"]==PROFILE
        check(job["n"] in (8192,32704) and job["n"]+64<=32768 and
              job["allocated"]==g["LENGTHS"][job["n"]]*46080,"unsupported size or cache")
        if native:
            row = dict(row)
            check(row.pop("position_scope",None)==scope and
                  row.pop("cache_identity",None)==scope+"/"+job["prompt_file_sha256"] and
                  job["command"][-2:]==["--native-range",scope],"unbound cache or position policy")
        return g["Study"].response(self,row,dict(job,group=64))

    def validate(self,kept,trace,job,binary,previous,end):
        arm = self.arm(job["group"])
        check(trace["checkpoint_sha256"]==job["checkpoint"]==arm.lib["assets"]["checkpoint_sha256"],
              "crossed checkpoint")
        return g["Study"].validate(arm,kept,trace,job,binary,previous,end)

    def summarize(self,pin,stamp,count,pairs,issues,partial):
        report = g["summary"](pin,stamp,count,pairs,issues,partial)
        for label,is_project in (("project",True),("stations",False)):
            subset = [p for p in pairs if p["n"]==32704 and (p["name"] in self.lib["NAMES"])==is_project]
            report[label] = g["summary"](pin,stamp,count,subset,[],True)["long"]
        times = s["latency"](pairs)
        no_loss = report["complete"] and not partial and all(
            times["32704"][m]["candidate_over_control"]<=1 for m in ("ttft_s","forced_completion_s"))
        return dict(report,latency=times,long_time_screen_passed=no_loss,
                    passed_both_screens=report["eligible_for_unseen"] and no_loss,position_scope=scope,
                    scope="G64 in both arms. Control 4x YaRN, candidate aligned native frequencies. "
                          "Fresh processes only, same BF16 current chunks, total at most 32768. "
                          "No exact-engine, user latency, reuse, cache-content or release claim.")


def run(study,root,pin,paths,index,models):
    plan = study.registered(root,pin)
    check(type(index) is int and 0<=index<len(plan["jobs"]),"index")
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1","exclusive M5 queue")
    check(study.lib["driver"]["platform"]()==plan["host"] and shutil.disk_usage(root).free>10*g["GIB"],
          "host or storage")
    check(encode(study.plan(*builds(paths)))==encode(plan),"changed probe")
    previous = study.history(root,pin,plan,index)[2]
    if index:
        review = study.replay(root,pin,True)
        check(not review["failures"],"previous failure, stop the screen")
    job = plan["jobs"][index]
    group = job["group"]
    write(root/f"{index:02}.attempt.json",encode(dict(plan=pin,index=index,previous=previous)))
    with tempfile.TemporaryDirectory(prefix="positions-") as tmp:
        kept,trace = g["capture"](study.arm(group),paths[group],models[group],job,
                                  plan["registered_cli"][str(group)],previous,Path(tmp))
    write(root/f"{index:02}.result.json",kept)
    write(root/f"{index:02}.trace.json",encode(trace))
    review = study.replay(root,pin,True)
    print(json.dumps(dict(index=index,n=job["n"],case=job["name"],policy=job["policy"],
                          sampled_peak_gib=trace["sampled_peak_bytes"]/g["GIB"],failures=review["failures"])))
    check(not any(item!="quality_loss" for issue in review["failures"] for item in issue["failures"]),
          "control, memory or privacy failure")


def main():
    parser = ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    for mode in ("init","run","replay"):
        p=modes.add_parser(mode)
        p.add_argument("folder",type=Path)
        if mode!="init":
            p.add_argument("--pin",required=True)
        if mode!="run":
            p.add_argument("--tokenizer",type=Path,required=True)
        else:
            p.add_argument("--index",type=int,required=True)
        if mode!="replay":
            p.add_argument("--g64",type=Path,required=True)
            p.add_argument("--candidate",type=Path,required=True)
            p.add_argument("--aligned",type=Path,required=True)
        else:
            p.add_argument("--partial",action="store_true")
            p.add_argument("--evidence")
    args=parser.parse_args()
    os.umask(0o077)
    if args.action!="replay":
        models={64:Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True),
                PROFILE:args.aligned.resolve(strict=True)}
        paths={64:args.g64.resolve(strict=True),PROFILE:args.candidate.resolve(strict=True)}
    if args.action=="run":
        args.tokenizer=models[64]/"tokenizer.json"
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,g["interrupted"])
    study=Study(args.tokenizer)
    if args.action!="replay":
        check(profiles(study.lib["assets"]["inputs_sha256"],models[64],models[PROFILE])==
              study.native_assets["inputs_sha256"],"unexpected profiles")
    if args.action=="init":
        plan = study.plan(*builds(paths))
        args.folder.mkdir(mode=0o700,parents=True)
        write(args.folder/"plan.json",encode(plan))
        print(digest(encode(plan)))
    elif args.action=="run":
        run(study,args.folder,args.pin,paths,args.index,models)
    else:
        print(json.dumps(study.replay(args.folder,args.pin,args.partial,args.evidence),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
