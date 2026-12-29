"""The final command boundary shared by the inert test and AC adapter."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
IDLE = HERE.parent/"ProjectAC/idle.py"
LOW = HERE.parents[1]/"scripts/first_read/low_run.py"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked_ids(path,n,digest):
    require(path.is_file() and not path.is_symlink(),"ids file")
    ids = json.loads(path.read_bytes())
    require(type(ids) is list and len(ids)==n and
            all(type(x) is int and 0<=x<151936 for x in ids),"invalid ids")
    raw = json.dumps(ids,separators=(",",":")).encode()
    require(sha256(raw).hexdigest()==digest,"wrong prompt")


class Boundary:
    """Limit compare.run's local subprocess binding to one specific probe."""
    def __init__(self, exe, binary, n, prompt, spawn, preflight):
        self.exe, self.binary = exe, binary
        self.n, self.prompt = n,prompt
        self.spawn,self.preflight = spawn,preflight
        self.used = False

    def __getattr__(self,k):
        # compare.pre_run_load uses ordinary check_output to poll host load.
        return getattr(subprocess,k)

    def Popen(self,command,*,stdout):
        require(not self.used,"second probe")
        self.used = True
        require(len(command)==7 and command[0]==self.exe and command[1]=="probe"
                and command[3:]==["--max-tokens","64","--kv-bits","4"],"different invocation")
        self.preflight()
        checked_ids(Path(command[2]),self.n,self.prompt)
        require(self.exe.is_absolute() and self.exe.resolve()==self.exe and
                self.exe.is_file() and sha256(self.exe.read_bytes()).hexdigest()==self.binary,"binary")
        return self.spawn(lambda:subprocess.Popen(command,stdout=stdout))


class ACDriver:
    """Reserved for a trusted owner. Never exposed through a CLI or constructed by tests.

    Requires a new independent, held resident/route assurance for the child.
    No such owner or memory bound is supplied by this package.
    """
    fixture = False

    def __init__(self, data, private):
        self.data, self.private = data, Path(private).resolve(strict=True)

    def run(self,job,spawn):
        require(sys.platform=="darwin" and sys.flags.isolated and sys.flags.dont_write_bytecode,
                "isolated host only")
        d, label, spec, t = self.data,job["label"],job["spec"],job["ticket"]
        c, plan = d["c"],d["plan"]
        work = self.private/t["name"]
        work.mkdir(mode=0o700)  # burned even on preflight failure
        (work/".started").touch(exist_ok=False)
        c["host"](plan,True)
        require(c["encode"](c["plan"]())==c["encode"](plan),"driver changed")
        exe = Path.cwd()/spec["build"]/"oscilla"
        require(not spec["headers"] and sha256(IDLE.read_bytes()).hexdigest()==plan["gate"]
                and sha256(LOW.read_bytes()).hexdigest()==plan["scripts"]["low_run.py"],"registration")
        gate = runpy.run_path(str(IDLE))["gated"]
        gate.__globals__["sys"] = SimpleNamespace(argv=["idle.py",str(work)])
        runner = runpy.run_path(str(LOW))["run"]
        original_env = dict(os.environ)
        model = original_env["OSCILLA_MODEL_DIR"]
        settings = dict(spec["settings"],OS_DECODE_TRIAL="standard",OS_PREFILL_TRIAL="off")

        def recheck():
            # Device authorization, loaded identity, ledger revision, both route
            # bounds, pressure, immutability and lock ownership are separately
            # rechecked by owner.consume, at the actual spawn below.
            require(dict(os.environ)==dict(original_env,**settings) and
                    os.environ.get("OS_REQUIRE_POWER")=="1" and os.environ["OSCILLA_MODEL_DIR"]==model,
                    "process environment changed")
            require(os.sysconf("SC_PAGE_SIZE")==t["page"] and
                    int(subprocess.check_output(["/usr/sbin/sysctl","-n","hw.memsize"]))==t["ram"]
                    and c["run"]["power"]()==t["power"],"host changed")

        boundary = Boundary(exe,spec["binary"],t["n"],t["prompt"],spawn,recheck)

        def gated(path):
            ctx = gate(path)
            ctx["compare"]["run"].__globals__["subprocess"] = boundary
            return ctx

        # Only the just-imported runner's private module dictionary changes.
        # Preserve its own AC load sampler, CLI, stderr and raw memory samples.
        runner.__globals__["runpy"] = SimpleNamespace(run_path=gated)
        clock = c["run"]["clock"]("start")
        try:
            runner("m5",work,label,spec)
        finally:
            for k in settings:
                if k in original_env:
                    os.environ[k] = original_env[k]
                else:
                    os.environ.pop(k,None)
        clock.update(c["run"]["clock"]("end"))
        require(boundary.used,"missed launch fence")
        c["host"](plan,True)
        parse = c["parse"]
        row = parse((work/(label+"-report.json")).read_bytes())
        expected = d["entries"][t["name"]]["row"]["marker"]
        require((work/(label+".stderr")).read_text().splitlines()==
                ([" ".join(expected)] if expected else []),"unexpected dispatch proof")
        samples = c["run"]["collect"](work/(label+".json"),row)
        ready = [parse(line) for line in (work/"readiness.jsonl").read_bytes().splitlines()]
        record = dict(clock=clock,row=row,samples=samples,readiness=ready)
        with (work/"attempt.json").open("xb") as f:
            f.write(c["encode"](record))
        return record
