"""One explicitly approved cutover attempt. No CLI or import-time device activity."""
import os
from pathlib import Path
import runpy
import secrets
import shutil
import stat
import subprocess
import time
from hashlib import sha256


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECK = HERE.parent / "ProjectFallbackAudit/check.py"
CHECK_SHA = "ac5b46b2f9e433ac8dbc828af4bba940f698b33aed5080cb81f8dc224b2b56a1"
DRIVERS = "bf2e069c8bff22dbc8467bfc8be38e1fe1bde4a35d402c6441cdd387b9ccc8b5"
FLAGS = ("OS_CORE_QUEUE", "OS_LOCAL_M5_QUEUE", "OS_REQUIRE_POWER")
LIMIT, FREE, SECOND = 12 << 30, 10 << 30, 10**9
MAX_OUTPUT = 16384
REASONS = set(("guard interrupted lock path permissions file_size changed fixture probe load power storage "
               "swap archive output coverage sampling estimate peak command stderr input timeout exit "
               "registration").split())


class Stop(ValueError):
    """Only fixed local error codes cross the evidence boundary."""


def need(ok, code):
    if not ok:
        raise Stop(code)


need(CHECK.resolve() == CHECK and sha256(CHECK.read_bytes()).hexdigest() == CHECK_SHA, "checker")
C = runpy.run_path(str(CHECK))
digest, encode, parse, R = (C[k] for k in ("digest","encode","parse","R"))
CLASSIC = R["classic"]
CODE = digest(Path(__file__).read_bytes())
scripts = [ROOT/"scripts"/(n+".py") for n in
           ("project/campaign","context_capacity","compare","weight_residency","resident_memory")]
need(C["inventory"](ROOT,scripts)==DRIVERS,"sampler")
D = runpy.run_path(str(scripts[0]))


def physical(p, directory=False, private=False):
    p = Path(p)
    need(p.is_absolute() and p.resolve(strict=True)==p, "path")
    s = p.lstat()
    need((stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode)) and
         not s.st_mode & 0o022, "permissions")
    if private:
        need(s.st_uid==os.geteuid() and stat.S_IMODE(s.st_mode)==(0o700 if directory else 0o600)
             and (directory or s.st_nlink==1),"permissions")
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def read(path, *, private=True):
    first=physical(path,private=private)
    need(0 < first[2] <= 4 << 20, "file_size")
    with path.open("rb") as f:
        raw=f.read(first[2]+1)
        now=os.fstat(f.fileno())
    need((now.st_dev,now.st_ino)==first[:2] and len(raw)==first[2]
         and physical(path,private=private)==first,"changed")
    return raw


def put(folder, name, value):
    """A partial file or orphan start permanently blocks this slot."""
    raw=encode(value)
    fd=os.open(folder/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        need(f.write(raw)==len(raw),"short_write")
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(folder,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def authorized(held):
    need(callable(held) and all(os.environ.get(k)=="1" for k in FLAGS)
         and held() is True, "lock")


def stamp(probe,fixtures,model,plan):
    physical(model,directory=True) # The ten individual inputs may be aliases.
    physical(fixtures,directory=True)
    physical(fixtures/"8192",directory=True)
    need(digest(read(fixtures/"manifest.json",private=False))==plan["manifest_sha256"] and
         digest(read(fixtures/"8192/baseline.json",private=False))==plan["prompt_sha256"],"fixture")
    physical(probe)
    need(probe.name=="project-probe" and os.access(probe,os.X_OK),"probe")
    C["sources"]()
    return digest(encode(R["inspect"](model,probe)))


def load_ok(data):
    need(type(data) is dict and set(data)=={"cpu_idle_pct","gpu_busy_pct"} and
         type(data["cpu_idle_pct"]) is list and len(data["cpu_idle_pct"])==2 and
         all(type(v) is int and 0<=v<=100 for v in [*data["cpu_idle_pct"],data["gpu_busy_pct"]]),"load")
    return data["gpu_busy_pct"]<=15


def resources(folder,g):
    need(D["power"]()=="AC Power","power")
    free=shutil.disk_usage(folder).free
    g["free"]=min(g["free"],free) if g["free"] is not None else free
    need(free>FREE,"storage")
    obs=D["capacity"]["sample"](0,time.monotonic())
    pair=[obs[k] for k in ("swapouts_pages","swapins_pages")]
    need(all(type(n) is int and n>=0 for n in pair),"swap")
    if g["swap_begin"] is None:
        g["swap_begin"]=pair
    g["swap_end"]=pair
    need(pair==g["swap_begin"],"swap")


def empty(folder,stamp):
    need(physical(folder,directory=True,private=True)==stamp and not os.listdir(folder),"archive")


def check_event(e,i):
    """Accept only path-free native fields. The separate audit judges all values."""
    need(type(e) is dict and set(e)==(C["EVENT"]|C["FALLBACK"] if i else C["EVENT"]),"output")
    need(e["run"]==C["COMMANDS"][i][2]+"-0" and e["case"]=="baseline" and
         e["route"] in C["VERIFY"]["ROUTES"] and
         e["reason"] in ("","no compatible prefix","archive unavailable or rejected") and
         C["pin_ok"](e["prompt_sha256"]) and C["pin_ok"](e["cache_sha256"]),"output")
    need(type(e["ids"]) is list and len(e["ids"])<=64 and
         all(type(v) is int and 0<=v<151936 for v in e["ids"]),"output")
    for k in set(e)-{"run","case","route","reason","ids","prompt_sha256","cache_sha256"}:
        need(e[k] is None or type(e[k]) in (int,float,bool),"output")
    return e


def event(raw,i):
    need(type(raw) is bytes and 0<len(raw)<=MAX_OUTPUT and raw.endswith(b"\n")
         and raw.count(b"\n")==1 and b"\r" not in raw,"output")
    return check_event(parse(raw.decode("utf8")),i)


def observe(child,row,g):
    """At most one miss, only after clean exit with the original response already complete."""
    g["attempted"]+=1
    origin=row["start_ns"]
    try:
        s=D["observe"](child.pid,origin/SECOND)
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
        g["missed"].append(round((time.monotonic_ns()-origin)/SECOND,6))
        need(child.poll()==0,"sampling")
        return
    peak=CLASSIC["estimate"](s)
    need(peak==D["estimate"](s)["estimated_resident_bytes"],"estimate")
    g["samples"].append(s)
    g["peak"]=max(g["peak"],peak)
    need(g["peak"]<LIMIT,"peak")


def streams(child,output,row,final):
    # No stderr is persisted or forwarded. Detect overflow even on an incomplete line.
    err=child.stderr.read(1)
    row["stderr_empty"]=not err
    need(not err,"stderr")
    for _ in range(2):
        chunk=child.stdout.read(MAX_OUTPUT+1)
        if chunk:
            output.extend(chunk)
            need(len(output)<=MAX_OUTPUT,"output")
        if not final:
            return
        if chunk==b"" and err==b"":
            return
    raise Stop("output")


def _capture(folder,probe,fixtures,model,archive,row,g,held,plan):
    i=row["index"]
    need(row["approved"] is True and row["command"]==C["COMMANDS"][i] and
         (archive is None)==(i==0) and row["before"]==plan["registration_sha256"]
         and row["pin"]==digest(encode(plan)) and probe.name=="project-probe","command")
    cmd=[str(probe),str(fixtures),*C["COMMANDS"][i]]
    env={k:v for k,v in os.environ.items() if k in ("HOME","TMPDIR","LANG",*FLAGS)}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OSCILLA_MODEL_DIR=str(model))
    if archive is not None:
        env["OS_RESEARCH_ARCHIVE"]=str(archive)
    authorized(held)
    source=physical(probe)
    need(D["file_hash"](probe)==plan["binary_sha256"] and physical(probe)==source,"probe")
    resources(folder,g)
    row["status"]="launch"
    wall=time.time_ns()
    row["start_ns"]=time.monotonic_ns()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                          bufsize=0,env=env,close_fds=True) as child:
        row.update(launched=True,status="exit")
        try:
            need(child.args==cmd,"command")
            os.set_blocking(child.stdout.fileno(),False)
            os.set_blocking(child.stderr.fileno(),False)
            if i:
                row["stdin_bytes"]=child.stdin.write(secrets.token_bytes(32))
                need(row["stdin_bytes"]==32,"input")
            child.stdin.close()
            output=bytearray()
            while child.poll() is None:
                try:
                    child.wait(timeout=.75)
                    break
                except subprocess.TimeoutExpired:
                    pass
                streams(child,output,row,False)
                resources(folder,g)
                need(time.monotonic_ns()-row["start_ns"]<640*SECOND,"timeout")
                observe(child,row,g)
                if g["missed"]:
                    break
            need(child.returncode==0,"exit")
            row["status"]="output"
            streams(child,output,row,True)
            row["event"]=event(bytes(output),i)
        finally:
            if child.poll() is None:
                child.kill()
            row["exit_code"]=child.wait()
            row["end_ns"]=time.monotonic_ns()
            g["wall_ns"]=time.time_ns()-wall
    row["status"]="postflight"


def blank():
    return dict(loads=[],free=None,swap_begin=None,swap_end=None,ac=False,wall_ns=None,
                attempted=0,missed=[],samples=[],peak=0,reason=None)


def coverage(row,g,binary):
    """Data from successful receipts only. Keep every missed sweep visible."""
    i,e=row["index"],row["event"]
    need(set(g)==set(blank()) and g["reason"] is None and g["ac"] is True,"guard")
    need(type(g["free"]) is int and g["free"]>FREE,"storage")
    need(type(g["loads"]) is list and 1<=len(g["loads"])<=(1 if i==0 else 3)
         and all(load_ok(v)==(j==len(g["loads"])-1) for j,v in enumerate(g["loads"])),"load")
    need(type(g["swap_begin"]) is list and len(g["swap_begin"])==2 and
         all(type(v) is int and v>=0 for v in g["swap_begin"]) and
         encode(g["swap_begin"])==encode(g["swap_end"]),"swap")
    elapsed=row["end_ns"]-row["start_ns"]
    need(type(elapsed) is int and 0<elapsed<=640*SECOND and type(g["wall_ns"]) is int,"timeout")
    trace=dict(command=row["command"],binary_sha256=binary,elapsed_s=elapsed/SECOND,
               wall_s=g["wall_ns"]/SECOND,power_start="AC Power",power_end="AC Power",swapouts=0,
               samples=g["samples"],attempted=g["attempted"],missed=g["missed"],sampled_peak_bytes=g["peak"])
    last=(e["entry_ns"]-row["start_ns"])/SECOND+e["since_entry_s"]
    p=CLASSIC["process"](trace,row["command"],binary,last)
    need(p["samples"]>=2 and p["missed_polls"]==p["possible_exit_polls"]<=1,"sampling")
    need(type(e["peak_mlx_bytes"]) is int and 0<e["peak_mlx_bytes"]<LIMIT and
         p["sampled_below_12_gib"] is True,"peak")
    times=[s["seconds"] for s in g["samples"]]
    need(max(b-a for a,b in zip([0.]+times,times+[p["elapsed_s"]]))<=1.5 and
         (not g["missed"] or p["elapsed_s"]-g["missed"][0]<.5) and
         any(e["clock_ns"]<=row["start_ns"]+s*SECOND<=e["clock_ns"]+e["total_s"]*SECOND
             for s in times),"coverage")
    return dict(samples=len(times),exit_misses=len(g["missed"]),sampled_peak_bytes=g["peak"],
                mlx_peak_bytes=e["peak_mlx_bytes"])


def read_record(folder,name):
    raw=read(folder/name)
    obj=parse(raw)
    need(raw==encode(obj),"encoding")
    return obj


def history(folder,pin):
    physical(folder,directory=True,private=True)
    plan=read_record(folder,"plan.json")
    C["review"](plan,[],pin)
    need(plan["collector_sha256"]==CODE,"collector")
    names={p.name for p in folder.iterdir()}-{"plan.json"}
    rows,meters=[],[]
    prior=reason=None
    swaps=None
    for i in range(2):
        marker=f"{i:02}.started"
        terminal=f"{i:02}.json"
        if not names:
            break
        need(marker in names,"order")
        start=dict(pin=pin,index=i,previous=prior)
        need(encode(read_record(folder,marker))==encode(start),"marker")
        names.remove(marker)
        need(terminal in names,"orphan_start")
        rec=read_record(folder,terminal)
        names.remove(terminal)
        need(set(rec)=={"start_sha256","row","guard"} and
             rec["start_sha256"]==digest(encode(start)),"terminal")
        r,g=rec["row"],rec["guard"]
        rows.append(r)
        result=C["review"](plan,rows,pin)
        if result["passed"] or result["status"]=="incomplete":
            need(swaps is None or swaps==g["swap_begin"],"swap")
            meters.append(coverage(r,g,plan["binary_sha256"]))
            swaps=g["swap_end"]
        else:
            reason=g["reason"]
            need(reason is None or type(reason) is str and reason in REASONS,"reason")
            need(not names,"attempt_after_stop")
        prior=digest(encode(rec))
    need(not names,"inventory")
    result=C["review"](plan,rows,pin)
    result.update(resources=meters,terminal_sha256=prior,guard_reason=reason)
    return plan,rows,result,swaps


def rows(folder,pin):
    return history(Path(folder),pin)[1]


def replay(folder,pin):
    return history(Path(folder),pin)[2]


def _stop(row,g,error):
    if g["reason"] is not None:
        return
    code=error.args[0] if type(error) is Stop and error.args else "guard"
    if type(code) is not str or code not in REASONS:
        code="guard"
    if not isinstance(error,Exception):
        row["status"]=code="interrupted"
    elif code in ("exit","timeout","output"):
        row["status"]=code
    elif code in ("stderr","input"):
        row["status"]="output"
    elif row["launched"] and row["status"]!="output":
        row["status"]="postflight"
    g["reason"]=code


def collect(*,folder,plan,pin,registration,index,fixtures,probe,model,held,approved=False):
    """One authorized index only. The supervisor is responsible for original lock and build proof."""
    need(approved is True,"disabled")
    authorized(held)
    folder,fixtures,probe,model=map(Path,(folder,fixtures,probe,model))
    bound,prior,state,swaps=history(folder,pin)
    need(type(index) is int and state["next_index"]==index and
         encode(bound)==encode(plan) and digest(encode(registration))==bound["registration_sha256"],
         "unregistered")
    start=dict(pin=pin,index=index,previous=state["terminal_sha256"])
    row=dict(index=index,pin=pin,command=bound["commands"][index],approved=True,launched=False,
             exit_code=None,status="preflight",stderr_empty=None,before=None,after=None,
             start_ns=None,end_ns=None,stdin_bytes=0,archive=None,event=None)
    g=blank()
    scratch=folder/"01.empty" if index else None
    empty_stamp=None
    put(folder,f"{index:02}.started",start)
    try:
        authorized(held)
        resources(folder,g)
        need(swaps is None or swaps==g["swap_begin"],"swap")
        row["before"]=stamp(probe,fixtures,model,bound)
        need(row["before"]==bound["registration_sha256"],"registration")
        for _ in range(3 if index else 1):
            load=D["capacity"]["compare"]["pre_run_load"]()
            ready=load_ok(load)
            g["loads"].append(load)
            if ready:
                break
        need(ready,"load")
        if scratch is not None:
            scratch.mkdir(mode=0o700)
            empty_stamp=physical(scratch,directory=True,private=True)
            empty(scratch,empty_stamp)
            row["archive"]=dict(private=True,empty_before=True,empty_after=False,same_dir=False)
        _capture(folder,probe,fixtures,model,scratch,row,g,held,bound)
    except BaseException as exc:
        _stop(row,g,exc)
    finally:
        if empty_stamp is not None:
            try:
                empty(scratch,empty_stamp)
                scratch.rmdir()
                row["archive"].update(empty_after=True,same_dir=True)
            except BaseException as exc:
                _stop(row,g,exc)
        if row["launched"]:
            try:
                authorized(held)
                resources(folder,g)
                row["after"]=stamp(probe,fixtures,model,bound)
                need(row["after"]==row["before"],"registration")
                authorized(held)
                resources(folder,g)
                g["ac"]=True
            except BaseException as exc:
                _stop(row,g,exc)
        if g["reason"] is None:
            try:
                # A well-formed but wrong native answer must remain independently auditable.
                checked=C["review"](bound,prior+[dict(row,status="ok")],pin)
                if checked["status"]!="failed":
                    coverage(row,g,bound["binary_sha256"])
                row["status"]="ok"
            except BaseException as exc:
                _stop(row,g,exc)
        put(folder,f"{index:02}.json",dict(start_sha256=digest(encode(start)),row=row,guard=g))
    return replay(folder,pin)
