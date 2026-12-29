"""One private attempt at a time. Only 'run' can launch an engine."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns, time_ns
import os
import re
import runpy
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"replay.py"))
W,ARCHIVE,SLOTS,INPUTS=(R[k] for k in ("W","ARCHIVE","SLOTS","INPUTS"))
read,sha,ordinary,encode,same,require=(R[k] for k in ("read","sha","ordinary","encode","same","require"))
NS,POLL,GAP,LIMIT,REAP=(R[k] for k in ("NS","POLL","GAP","LIMIT","REAP"))
GGUF="Qwen3-14B-Q4_K_M.gguf"
MLX="scripts/first_read/backend_mlx.py"
EXTRA={  # Aligned checkpoint metadata, scripts/project/registration.py.
    "tokenizer_config.json":"253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "special_tokens_map.json":"76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "added_tokens.json":"c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "merges.txt":"8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def put(path,data):
    with path.open("xb") as f:
        os.fchmod(f.fileno(),0o600)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stamp(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns


def inventory(a):
    m=read(a.manifest)
    require(sha(encode(m))==a.manifest_pin,"private build authorization")
    R["check_build"](m)
    stage=read(a.stage/"stage.json")
    require(sha(encode(stage))==R["STAGE"] and stage["archive"]==W["BUNDLE"],"overlay")
    files={a.stage/k:h for k,h in stage["output"].items()}
    files[a.stage/"stage.json"]=R["STAGE"]
    files[a.manifest]=a.manifest_pin
    py=a.backend/"venv/bin/python"
    for role,p in (("original",a.original),("llama",a.llama),("python",py)):
        require(p not in files and os.access(p,os.X_OK),"missing or repeated executable")
        files[p]=m[role]
    for k,h in INPUTS.items():
        family,leaf=k.split("/",1)
        if family=="Qwen3-14B-4bit-128K":
            files[a.profile/leaf]=h
        if family=="bin":
            files[a.backend/"build/bin"/leaf]=h
        if family=="backend" and leaf in (GGUF,"requirements.lock"):
            files[a.backend/leaf]=h
    files.update({a.profile/k:h for k,h in EXTRA.items()})
    require({p.name for p in a.profile.glob("*.safetensors")}==
            {p.name for p in files if p.suffix==".safetensors"},"extra model file")
    dylibs=a.backend/"build/bin"
    require(set(dylibs.glob("*.dylib"))=={p for p in files if p.parent==dylibs},"library inventory")
    require(all(files[p]==m[k] for p,k in ((a.original,"original"),(a.llama,"llama"),(py,"python")))
            and len({p.resolve() for p in (a.original,a.llama,py)})==3,"aliased executable")
    tags={}
    for p,h in files.items():
        target=p.resolve(strict=True)
        require(target.is_file() and (target==p or p==py or
                (p.parent==dylibs and target.parent==dylibs)),"unexpected redirect")
        with p.open("rb") as f:
            before=stamp(os.fstat(f.fileno()))
            d=sha256()
            while block:=f.read(4<<20):
                d.update(block)
            require(d.hexdigest()==h and before==stamp(os.fstat(f.fileno())),"runtime digest")
        tags[p]=before
    require(all(stamp(p.stat())==v for p,v in tags.items()),"modified asset")
    return m,tags


def prepared(tok,job):
    """Capture only the exact input to the pinned public verifier's digest()."""
    source=HERE.parents[1]/"scripts/first_read/backend_verify.py"
    require(sha(ordinary(source))==R["DOCUMENT"],"document definition")
    api=runpy.run_path(str(source))
    prompt=[]
    def capture(ids):
        prompt.append(ids)
        return api["digest"](ids)
    doc=api["document"]
    doc.__globals__["digest"]=capture  # isolated runpy namespace, original generator unchanged
    s=SLOTS[job["index"]]
    words=[]
    if s["task"]=="dictionary":
        words=[w for w in Path("/usr/share/dict/web2").read_text().splitlines()
               if w.isascii() and w.isalpha() and w.islower() and 5<=len(w)<=12]
    evidence=doc(tok,words,s["n"],s["task"],s["seed"])
    require(same(evidence,{k:s[k] for k in ("prompt_sha256","expected","record_positions")}),"document")
    ids,=prompt
    data=encode(ids)[:-1]
    require(sha(data)==job["prompt"] and len(ids)==job["n"]
            and all(type(t) is int and 0<=t<151936 for t in ids),"unapproved stimulus")
    return data


def command(a,job,stimulus):
    paths=dict(OS=a.original,LLAMA=a.llama,PY=a.backend/"venv/bin/python",IDS=stimulus,
               MLX=a.stage/MLX,PROFILE=a.profile,GGUF=a.backend/GGUF)
    return [str(paths.get(x,x)) for x in job["command"]]


def child_env(profile):
    env={k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG")}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OSCILLA_MODEL_DIR=str(profile),OS_REQUIRE_POWER="1",
               OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",OS_PREFILL_TRIAL="off",OS_DECODE_TRIAL="standard")
    return env


def sysread(*args,timeout=1):
    return subprocess.check_output(args,text=True,errors="replace",timeout=timeout,
               stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL).strip()


def state():
    source=sysread("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1]
    vm=sysread("/usr/bin/vm_stat")
    return source,int(re.search(r"^Swapouts:\s*(\d+)",vm,re.M)[1])


def health(base):
    power,swaps=state()
    return "power" if power!="AC Power" else "swap" if swaps!=base else "ok"


def preflight():
    require(sys.platform=="darwin" and os.uname().machine=="arm64" and
            all(os.environ.get(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")),
            "requires isolated M5 AC queue")
    host=dict(cpu=sysread("/usr/sbin/sysctl","-n","machdep.cpu.brand_string"),
              ram_bytes=int(sysread("/usr/sbin/sysctl","-n","hw.memsize")))
    power,swaps=state()
    require(host==ARCHIVE["host"] and power=="AC Power","wrong host or power")
    return swaps


def idle():
    lines=sysread("/usr/sbin/iostat","-w","1","-c","3",timeout=8).splitlines()
    cpu=[int(line.split()[-4]) for line in lines[-2:]]
    info=sysread("/usr/sbin/ioreg","-r","-c","IOAccelerator","-d","1",timeout=8)
    gpu=max(map(int,re.findall(r'"Device Utilization %"=(\d+)',info)))
    require(len(cpu)==2 and min(cpu)>=65 and max(cpu)<=100 and gpu<=15,"busy")
    return [*cpu,gpu]


def counters(text):
    found={}
    for line in text.splitlines():
        match=re.fullmatch(r"\s*"+r"(\d+) B\s+"*5+r"\d+\s+(TOTAL|mapped file)\s*",line)
        if match:
            require(match[6] not in found,"ambiguous process")
            found[match[6]]=list(map(int,match.groups()[:5]))
    return found["TOTAL"]+found.get("mapped file",[0]*5)


def watch(proc,start,base,stop,trace):
    """Keep external sampling off the delivery thread. No callback waits for a sample."""
    previous=0
    try:
        while not stop.wait(max(0,(POLL+previous-(monotonic_ns()-start))/NS)):
            if monotonic_ns()-start<previous+POLL:
                continue
            if proc.poll() is not None:
                return
            fault=health(base)
            if fault!="ok":
                trace["fault"]=fault
                return
            if stop.is_set() or proc.poll() is not None:
                return
            # The footprint subprocess is synchronous. A sample's timestamp is
            # its completion, not this dispatch offset. Keep both for replay.
            dispatched=monotonic_ns()-start
            try:
                raw=sysread("/usr/bin/footprint","-p",str(proc.pid),"-f","bytes","--swapped","--wired")
                cols=counters(raw)
                size=R["estimate"](cols)
            except (subprocess.CalledProcessError,KeyError):
                trace["starts"].append(dispatched)
                trace["miss"]=monotonic_ns()-start
                if proc.poll() is None:
                    trace["fault"]="sampler"
                return
            t=monotonic_ns()-start
            trace["starts"].append(dispatched)
            trace["samples"].append([t,*cols])
            if size>=LIMIT or t-previous>GAP:
                trace["fault"]="budget" if size>=LIMIT else "coverage"
                return
            previous=t
    except Exception:
        trace["fault"]="sampler"


class Frames:
    def __init__(self,sock):
        self.sock=sock
        self.digest=sha256()
    def recv(self,n):
        raw=self.sock.recv(n)
        self.digest.update(raw)
        return raw
    def __getattr__(self,name):
        return getattr(self.sock,name)


class Group:
    """One new session per request. Never signal a caller's process group."""
    def __init__(self,child,stop,start):
        self.child=child
        self.stop=stop
        self.start=start
        self.exit_seen_ns=None
        self.lock=threading.Lock()
        self.ended=None
    def __getattr__(self,name):
        return getattr(self.child,name)
    def observed(self,code):
        if code is not None:
            # Either thread can be first to observe/reap the child. The main
            # thread might still be draining socket bytes at that point.
            t=monotonic_ns()-self.start
            with self.lock:
                if self.exit_seen_ns is None or t<self.exit_seen_ns:
                    self.exit_seen_ns=t
        return code
    def poll(self):
        return self.observed(self.child.poll())
    def kill(self):
        if self.poll() is None:
            try:
                os.killpg(self.child.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
    def wait(self):
        result=self.observed(self.child.wait(timeout=REAP/NS))
        self.ended=time_ns()
        self.stop.set()
        return result


def collect(cmd,env,job,mark,decode,base,idle_sample,cancel,*,sampler=watch,on_spawn=None):
    """Private child FD only. The untrusted text streams never enter a receipt."""
    m=dict(idle=idle_sample,starts=[],samples=[],miss=None,fault=None,post="unavailable",
           wall_ns=0,reaped=False,exit_seen_ns=None)
    stop=threading.Event()
    slot,mode=SLOTS[job["index"]],job["policy"]
    require(not job["blocked"] and not cancel.is_set(),"inadmissible attempt")
    parent,fd=socket.socketpair(socket.AF_UNIX,socket.SOCK_STREAM)
    frames=Frames(parent)
    group=thread=row=None
    try:
        options=W["options"](mode,fd.fileno())
        wall=time_ns()
        start=monotonic_ns()
        try:
            child=subprocess.Popen(cmd,env={**env,**options},pass_fds=(fd.fileno(),),
                start_new_session=True,close_fds=True,stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            group=Group(child,stop,start)
        except (OSError,ValueError,subprocess.SubprocessError):
            row=W["failed"](slot,mode,"spawn",monotonic_ns()-start,None,0)
        finally:
            fd.close()
        if group:
            if on_spawn is not None:
                on_spawn(child.pid)
            thread=threading.Thread(target=sampler,args=(group,start,base,stop,m),daemon=True)
            thread.start()
            def safe():
                # The sampler must not silently disappear during a live attempt.
                last=m["samples"][-1][0] if m["samples"] else 0
                elapsed=monotonic_ns()-start
                if not m["fault"] and abs(elapsed-(time_ns()-wall))>=NS//10:
                    m["fault"]="coverage"  # e.g. sleep on a monotonic clock that stops
                if not m["fault"] and elapsed-last>GAP:
                    m["fault"]="coverage"
                return m["fault"] is None
            row=W["observe"](group,frames,start,slot,mode,decode,cancelled=cancel.is_set,safe=safe)
    except Exception as error:
        m["fault"]="reap" if isinstance(error,subprocess.TimeoutExpired) else "interrupted"
    finally:
        parent.close()
        fd.close()
        stop.set()
        if group and group.ended is None:
            group.kill()
            try:
                group.wait()
            except subprocess.TimeoutExpired:
                m["fault"]="reap"
        if group:
            m["reaped"]=group.ended is not None
        m["wall_ns"]=max(0,(group.ended if m["reaped"] else time_ns())-wall)
        if thread and thread.ident is not None:
            thread.join(timeout=4)
            if thread.is_alive():
                # A mutating trace cannot be sealed safely. Leave the durable
                # attempt marker terminal and require supervisor intervention.
                raise RuntimeError("sampler incomplete, retain attempt marker")
        if group:
            m["exit_seen_ns"]=group.exit_seen_ns
    if row is None:
        if group is None:
            row=W["failed"](slot,mode,"spawn",monotonic_ns()-start,None,0)
        else:
            # A missing wait result is terminal. Never fabricate an exit code.
            if group.returncode is None:
                raise RuntimeError("reap incomplete, retain attempt marker")
            row=W["failed"](slot,mode,"observer",monotonic_ns()-start,group.returncode,0)
    h=frames.digest.hexdigest()
    if row["status"]=="ok":
        try:
            R["check_clock"](row,job,decode,h)
        except Exception:
            row=W["failed"](slot,mode,"wire",row["elapsed_ns"],row["returncode"],len(row["events"]))
    return dict(ticket=mark,wire_sha256=h,clock=row,monitor=m)


def live(a,on_spawn=None):
    if a.mode=="init":
        require(not a.root.exists(),"new study directory required")
        base=preflight()
        m,_=inventory(a)
        tok,_=R["tokenizer"](a.profile/"tokenizer.json")
        plan=R["registration"](m,secrets.token_hex(32))
        seen=set()
        for j in plan["jobs"]:
            if j["prompt"] not in seen:
                prepared(tok,j)
                seen.add(j["prompt"])
        require(len(seen)==8 and health(base)=="ok","setup guard")
        a.root.mkdir(mode=0o700)
        put(a.root/"plan.json",encode(plan))
        print(sha(encode(plan)))
        return 0
    tok,decode=R["tokenizer"](a.profile/"tokenizer.json")
    plan,facts=R["review"](a.root,a.pin,decode)
    i=facts["observed"]
    require(plan["manifest"]==a.manifest_pin==sha(ordinary(a.manifest))
            and i==a.index and i<48 and facts["terminal"] is None and
            not (a.root/"seal.json").exists() and a.root.stat().st_mode&0o077==0,"not next authorized job")
    j=plan["jobs"][i]
    mark=R["ticket"](a.pin,facts["last"],j)
    started,out=(a.root/f"{i:02}.{suffix}" for suffix in ("started","json"))
    if j["blocked"]:
        # CPU-only archive exclusion. No host commands, weights, lock or child.
        put(started,encode(mark))
        record=R["blocked"](mark,j)
    else:
        base=preflight()
        m,tags=inventory(a)
        require(same(plan["build"],m),"unregistered executable manifest")
        cancel=threading.Event()
        for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(s,lambda *_:cancel.set())
        with tempfile.TemporaryDirectory(dir=a.root.parent,prefix="clock-input-") as tmp:
            stimulus=Path(tmp)/"input.json"
            data=prepared(tok,j)
            put(stimulus,data)
            cmd=command(a,j,stimulus)
            load=idle()
            require(health(base)=="ok" and not cancel.is_set() and all(stamp(p.stat())==s for p,s in tags.items())
                    and ordinary(stimulus)==data,"preflight changed")
            put(started,encode(mark))
            record=collect(cmd,child_env(a.profile),j,mark,decode,base,load,cancel,on_spawn=on_spawn)
            monitor=record["monitor"]
            try:
                monitor["post"]=health(base)
                if not all(stamp(p.stat())==s for p,s in tags.items()) or ordinary(stimulus)!=data:
                    monitor["post"]="identity"
                if cancel.is_set():
                    monitor["post"]="interrupted"
            except Exception:
                monitor["post"]="unavailable"
    put(out,encode(record))
    result=R["result"](record,mark,j,decode)
    print(encode(dict(result,receipt=sha(encode(record)))).decode(),end="")
    return int(result["attempted"] and not result["execution_ok"])


def main(on_spawn=None):
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for name in ("init","run","status","seal","replay"):
        q=modes.add_parser(name)
        q.add_argument("root",type=Path)
        if name!="init":
            q.add_argument("--pin",required=True)
        if name in ("init","run"):
            for k in ("manifest","stage","original","llama","backend","profile"):
                q.add_argument("--"+k,type=Path,required=True)
            q.add_argument("--manifest-pin",required=True)
            if name=="run":
                q.add_argument("--index",required=True,type=int)
        else:
            q.add_argument("--tokenizer",required=True,type=Path)
            if name=="replay":
                q.add_argument("--evidence",required=True)
    a=p.parse_args()
    if a.mode in ("init","run"):
        require(a.root.is_absolute() and a.root.resolve()==a.root and ".build" in a.root.parent.parts,
                "private directory below .build")
        return live(a,on_spawn=on_spawn)
    _,decode=R["tokenizer"](a.tokenizer.resolve(strict=True))
    root=a.root.absolute()
    if a.mode=="replay":
        result=R["replay"](root,a.pin,a.evidence,decode)
    else:
        _,result=R["review"](root,a.pin,decode,allow_torn=True)
        if a.mode=="seal":
            put(root/"seal.json",encode({k:result[k] for k in ("pin","evidence","observed","terminal")}))
    print(encode(result).decode(),end="")
    return int(result["terminal"] is not None or (a.mode!="status" and not result["complete"]))


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        # Never print private model, prompt or dependency paths.
        sys.exit("Invalid observer input or state ("+type(e).__name__+")")
