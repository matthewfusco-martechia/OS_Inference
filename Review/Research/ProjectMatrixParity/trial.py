"""One-use comparison of SME and Metal synthetic partial sums. No throughput gate or launch rights."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import time

HERE = Path(__file__).resolve().parent
STAGER = HERE.parent/"ProjectHalfExact/stage.py"
SOURCES = {"capture.metal":"241f26e9f6cbaf90539edd76a43a8b9780073429faed02ef3bc0549757dcf4a3",
           "capture.mm":"db03bfe0fe928e1ea6ea96e7fe7136c293eb694995ebf81e435054649b86f92d",
           "build.sh":"76272ccc65ebf153e593e15c3a6aa52ee7453551dc45f50f28363283ac528efc",
           "sme.cpp":"b2f99ffc1c862fa6d34d6055e6410b07c3a35a1712e760f077cf711fa377633a"}
GEN = "f45144477064a7f513cb1970960d09b6975d39a6c24a56471c9e0b9a33cd1d44"
ARMS = ("metal","sme")
LIMIT = 20
FLAGS = ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")


def require(value,reason):
    if not value:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def enc(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(path,pin=None):
    require(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<=16<<20,"untrusted input")
    data = path.read_bytes()
    require(pin is None or sha(data)==pin,"changed "+path.name)
    return data


def write(path,data):
    with path.open("xb") as f:
        f.write(data)


def load(path,pin):
    read(path,pin)
    return runpy.run_path(str(path))


H = load(STAGER,"e7f0e27b90eaf77b8686f9e8a028777be842764ed146c9d455179d81bd3b82bf")
Q = load(HERE.parent/"ProjectK16Cases/cases.py","f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc")
M = load(HERE.parent/"ProjectSMEParity/fixture.py","d07b6088d74917da88df4fa9607b81589eef82395a839d4691637e60cd575c7c")


def sources():
    return {k:read((HERE.parent/"ProjectSMEParity" if k=="sme.cpp" else HERE)/k,v)
            for k,v in SOURCES.items()}


def stage(root,vendor):
    H["sdk"]()
    files=sources()
    shader = H["shader"](vendor)
    require(sha(shader)==H["PROGRAM"],"unregistered helper")
    head = shader.split(b"// One certificate for a complete")[0]
    files["registered.metal"]=head+files.pop("capture.metal")
    require(sha(files["registered.metal"])==GEN,"changed Metal program")
    root.mkdir(mode=0o700)
    for name,raw in files.items():
        write(root/name,raw)


@lru_cache(None)
def suite():
    x,answer=M["mapping"]()
    cases=[("mapping",x),*Q["cases"]()]
    data={}
    for name,raw in cases:
        ref=answer if name=="mapping" else Q["oracle"](name)
        require(name not in data and 0<len(raw)<=1088*1536 and len(raw)%1536==0,"shape")
        n=len(raw)//1536
        require(ref is None or len(ref)==n*2048,"oracle shape")
        data[name]=(raw,ref)
    require(sum(len(v[0]) for v in data.values())==1433*1536,"extent")
    return data


def plan(binaries):
    sources()
    require(set(binaries)==set(ARMS) and len(set(binaries.values()))==2 and
            all(isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h) and h!="0"*64 for h in binaries.values()),
            "binary identity")
    return dict(schema=1,host="Apple M5 Pro",ram=48<<30,power="AC Power",swapouts=0,
                source=SOURCES,helper=H["H"].HELPER,registered_metal=GEN,
                runner=sha(read(HERE/"trial.py")),binaries=binaries,suite=Q["PIN"],
                layout=Q["summary"]()["abi"],step=16,deadline_s=LIMIT,arms=ARMS,
                jobs=[dict(name=k,input_sha256=sha(x),panels=len(x)//1536,
                           oracle=sha(y) if y is not None else None) for k,(x,y) in suite().items()],
                stop="First failed process, oracle or FP32 prefix including signed zero",
                synthetic=True,weights=False,dispatch=False,ttft=False)


def binaries(root):
    H["sdk"]()
    for file,pin in dict(SOURCES,**{"registered.metal":GEN}).items():
        if file!="capture.metal":
            read(root/file,pin)
    return {arm:sha(read(root/(arm+"-parity"))) for arm in ARMS}


def register(root):
    raw=enc(plan(binaries(root)))
    box=root/"records"
    box.mkdir(mode=0o700)
    write(box/"plan.json",raw)
    return sha(raw)


def output(raw,n):
    require(type(raw) is bytes and len(raw)==n*2048 and
            all((w&0x7f800000)!=0x7f800000 for w, in struct.iter_unpack("<I",raw)),
            "invalid output")
    return [sha(raw[i:i+2048]) for i in range(0,len(raw),2048)]


def trace(name,a,b):
    x,y=suite()[name]
    n=len(x)//1536
    hashes=[output(v,n) for v in (a,b)]
    targets=output(y,n) if y is not None else hashes[0]
    wrong=[i for i,t in enumerate(targets) if hashes[0][i]!=t or hashes[1][i]!=t]
    sample=None
    if wrong:
        j=wrong[0]
        sample=dict(index=j,**{key:v[j*2048:(j+1)*2048].hex() for key,v in zip(ARMS,(a,b),strict=True)})
    if name!="mapping":
        require(Q["verify"](name,a,b)["passed"] is (not wrong),"check disagreement")
    return dict(name=name,metal=hashes[0],sme=hashes[1],sample=sample)


def compare(row,name):
    x,control=suite()[name]
    n=len(x)//1536
    require(row["name"]==name and set(row)=={"name","sample",*ARMS},"unknown case")
    for k in ARMS:
        require(type(row[k]) is list and len(row[k])==n and
                all(type(h) is str and re.fullmatch(r"[a-f0-9]{64}",h) and h!="0"*64 for h in row[k]),"prefixes")
    wanted=output(control,n) if control is not None else row["metal"]
    mismatches=[i for i,h in enumerate(wanted) if any(row[k][i]!=h for k in ARMS)]
    sample=row["sample"]
    result=dict(name=name,panels=n,exact_control=control is not None,passed=not mismatches,
                failed_panels=len(mismatches),first=None)
    if not mismatches:
        require(sample is None,"unexpected counterexample")
        return result
    j=mismatches[0]
    require(type(sample) is dict and set(sample)=={"index",*ARMS} and
            type(sample["index"]) is int and sample["index"]==j,"wrong first mismatch")
    words={}
    for key in ARMS:
        block=bytes.fromhex(sample[key])
        require(block.hex()==sample[key] and output(block,1)[0]==row[key][j],"witness")
        words[key]=struct.unpack("<512I",block)
    if control is not None:
        words["oracle"]=struct.unpack_from("<512I",control,j*2048)
    bad=[i for i in range(512) if len({v[i] for v in words.values()})>1]
    require(bad,"identical witness")
    i=bad[0]
    result["first"]=dict(panel=j,k=(j+1)*16,row=i//32,column=i%32,words_different=len(bad),
                         bits={k:f"{v[i]:08x}" for k,v in words.items()})
    return result


def classify(rows,failed=None):
    jobs=list(suite())
    n=len(rows)
    require(type(rows) is list and 0<=n<=len(jobs),"attempt count")
    checked=[]
    for i,raw in enumerate(rows):
        require(not checked or checked[-1]["passed"],"continued after mismatch")
        checked.append(compare(raw,jobs[i]))
    ok=all(t["passed"] for t in checked)
    if failed is not None:
        require(ok and n<len(jobs) and set(failed)=={"name","arm","code","problem"} and
                failed["arm"] in ARMS and failed["name"]==jobs[n] and
                failed["problem"] in ("exit","stderr","extent","timeout","invalid") and
                type(failed["code"]) is int and -255<=failed["code"]<=255 and
                (failed["code"]!=0)==(failed["problem"]=="exit"),"unbound process failure")
        disposition="interrupted"
    elif not ok:
        disposition="oracle_failure" if checked[-1]["exact_control"] else "arithmetic_mismatch"
    else:
        require(n==len(jobs),"unsealed prefix")
        disposition="identical_fixture_words"
    return dict(disposition=disposition,checked=checked,pending=jobs[n+int(failed is not None):],
                failure=failed,words_per_arm=sum(x["panels"]*512 for x in checked),
                compared=n,all_cases=n==len(jobs),model_loaded=False,reader_eligible=False,
                timing_eligible=False,dispatch=False,release=False)


def run_once(root,arm,x):
    count=len(x)//1536
    args=["./"+arm+"-parity",str(count)]
    env={k:os.environ[k] for k in ("HOME","TMPDIR","LANG","PATH",*FLAGS) if k in os.environ}
    try:
        child=subprocess.run(args,cwd=root,input=x,env=env,capture_output=True,timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return None,dict(arm=arm,problem="timeout",code=0)
    code=child.returncode
    expected=b"" if arm=="metal" else f"SME_PARITY 1 {count} 64 0 0\n".encode("ascii")
    problem="exit" if code else "stderr" if child.stderr!=expected else (
        "extent" if len(child.stdout)!=2048*count else "")
    if not problem:
        try:
            output(child.stdout,count)
        except ValueError:
            problem="invalid"
    if problem:
        write(root/("failure-"+arm+".private"),child.stderr)
        return None,dict(arm=arm,problem=problem,code=code)
    return child.stdout,None


def execute(root,pin):
    require(all(os.environ.get(k)=="1" for k in FLAGS),"exclusive AC queue")
    data=enc(plan(binaries(root)))
    box=root/"records"
    require(sha(data)==pin and read(box/"plan.json")==data and
            {f.name for f in box.iterdir()}=={"plan.json"},"unspent plan")
    power,swaps=H["D"].state()
    require(power=="AC Power","AC required")
    first=time.monotonic_ns()
    write(box/"started.json",enc(dict(pin=pin)))
    events,failed=[],None
    for k,(x,ref) in suite().items():
        inputs=[]
        for arm in ARMS:
            raw,reason=run_once(root,arm,x)
            if reason:
                failed=dict(name=k,**reason)
                break
            inputs.append(raw)
        if failed:
            break
        row=trace(k,*inputs)
        events.append(row)
        write(box/f"{len(events)-1:02}.json",enc(row))
        if not compare(row,k)["passed"]:
            break
    after,end=H["D"].state()
    duration=time.monotonic_ns()-first
    require(data==enc(plan(binaries(root))),"changed stage")
    last=classify(events,failed)
    clock=dict(start=power,finish=after,swapouts=end-swaps,duration_ns=duration)
    write(box/"terminal.json",enc(dict(pin=pin,attempts=len(events),clock=clock,
                                      verdict=last["disposition"],failed=failed)))
    return replay(box,pin)


def replay(box,pin,evidence=None):
    files={}
    def take(name):
        raw=read(box/name)
        obj=json.loads(raw)
        require(raw==enc(obj),"noncanonical")
        files[name]=sha(raw)
        return obj
    record=take("plan.json")
    require(files["plan.json"]==pin and enc(record)==enc(plan(record["binaries"])),"registration")
    require(enc(take("started.json"))==enc(dict(pin=pin)),"start")
    t=take("terminal.json")
    n=t["attempts"]
    require(type(n) is int and 0<=n<=len(suite()),"count")
    result=classify([take(f"{j:02}.json") for j in range(n)],t["failed"])
    c=t["clock"]
    require(set(c)=={"start","finish","swapouts","duration_ns"} and c["start"]=="AC Power"
            and c["finish"] in ("AC Power","Battery Power") and type(c["swapouts"]) is int
            and c["swapouts"]>=0 and type(c["duration_ns"]) is int and c["duration_ns"]>0,"clock")
    require(set(files)=={p.name for p in box.iterdir()} and
            enc(t)==enc(dict(pin=pin,attempts=n,clock=c,verdict=result["disposition"],failed=result["failure"])),
            "terminal")
    stamp=sha(enc(files))
    require(evidence is None or stamp==evidence,"evidence")
    return dict(result,pin=pin,evidence=stamp,clock=c,
                observed_on_ac=c["finish"]=="AC Power" and c["swapouts"]==0)


def main():
    p=ArgumentParser(description=__doc__)
    opt=p.add_subparsers(dest="mode",required=True)
    for name in ("stage","register","execute","replay"):
        s=opt.add_parser(name)
        s.add_argument("folder",type=Path)
        if name=="stage":
            s.add_argument("--vendor",type=Path,default=H["DEP"])
        if name in ("execute","replay"):
            s.add_argument("--pin",required=True)
        if name=="replay":
            s.add_argument("--evidence",required=True)
    a=p.parse_args()
    os.umask(0o077)
    root=a.folder.absolute()
    require(root.resolve()==root,"alias")
    if a.mode=="stage":
        stage(root,a.vendor.absolute())
        print(GEN)
    elif a.mode=="register":
        print(register(root))
    else:
        data=execute(root,a.pin) if a.mode=="execute" else replay(root/"records",a.pin,a.evidence)
        print(enc(data).decode("ascii"),end="")
        if data["disposition"]!="identical_fixture_words" or not data["observed_on_ac"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
