"""Device-only sampler. Receipts are revalidated by the CPU reader before retention."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import time

PHASES = {"prepare","preflight","power_or_swap","spawn","process","timeout","footprint",
          "exit","postflight","route","stdout","verify","stage","interrupted"}


def sync_write(path,raw):
    # The exclusive attempt marker always predates process creation.
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build(c,cli,pin,old):
    check,bounded,lib=c["check"],c["bounded"],c["lib"]
    check(c["valid"](pin) and cli.name=="oscilla" and cli.is_file() and
          not cli.is_symlink() and os.access(cli,os.X_OK),"unregistered probe")
    root=cli.parent
    stage=lib["parse"](bounded(root/"stage.json",pin))
    lib["fields"](stage,"fast-K32 stage",schema=1,profile="fast-k32",
                  parent_stage=c["s"]["STAGES"]["k32"],prompts=c["PROMPTS"],
                  m5_parent=c["M5"],audit_format="oscilla-kv-v1",
                  kv_group_size={"key":32,"value":64},row_bytes=48640,kv_bits=4,forced_predictions=64)
    check(c["digest"](c["encode"](stage["m5_sources"]))==
          "e59b788ea49eb50eb7397d88dffc9cc523baddc9f4fd3d2a6f5755a9ea564d72",
          "different M5 source set")
    output=stage["output"]
    check(c["digest"](c["encode"]({k:v for k,v in output.items() if k.startswith("Sources/")}))==
          "f8fbba16771d4804fc3d22fd9c6b7f5b1ec1cd562551ce981c85ac2135919e31",
          "different native decoder")
    check({"build.sh","Sources/OscillaEngine/Engine.cpp",
           "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift",
           "Apps/BaselineBench/Sources/oscilla/Command.swift"}<=output.keys(),"missing staged sources")
    for name,expected in output.items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts and c["valid"](expected)
              and (root/name).resolve()==root.resolve()/name,"unsafe staged path")
        bounded(root/name,expected)
    check(bounded(root/"build-inputs.json")==c["encode"](dict(stage=pin,objects=old.objects)),
          "Release object drift")
    h=sha256()
    with cli.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def capture(c,study,model,cli,job,binary,prev,folder,state):
    g,lib,check=c["g"],c["lib"],c["check"]
    driver=lib["driver"]
    stimulus=folder/job["command"][1]
    raw,err=folder/"stdout",folder/"stderr"
    c["write"](stimulus,study.data[job["n"],job["name"]][0])
    cmd=[cli,"probe",stimulus,*job["command"][2:]]
    env={k:v for k,v in os.environ.items() if k in ("TMPDIR","HOME","LANG","PATH")}
    env.update(OSCILLA_MODEL_DIR=str(model),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1",**job["env"])
    def attest():
        lease=lib["reg"]["inspect"](model,cli)
        check(lease["binary_sha256"]==binary and lease["checkpoint_sha256"]==c["kv"]["CHECKPOINT"]
              and lease["inputs_sha256"]==lib["assets"]["inputs_sha256"]
              and c["digest"](stimulus.read_bytes())==job["prompt_file_sha256"],"input identity")
    state["phase"]="preflight"
    base=driver["system_swaps"]()
    attest()
    def power():
        state["phase"]="power_or_swap"
        check(driver["system_swaps"]()==base and driver["power"]()=="AC Power","power or swap change")
    power()
    t=dict(index=job["index"],command=job["command"],binary_sha256=binary,previous_sha256=prev,
           checkpoint_sha256=c["kv"]["CHECKPOINT"],power_start="AC Power",preflight_swapouts=0,
           attempted=0,samples=[],missed=[],exit_poll=False)
    with raw.open("xb") as out, err.open("xb") as log:
        state["phase"]="spawn"
        start=time.monotonic()
        t["spawn_ns"]=time.time_ns()
        with subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=log) as child:
            try:
                while child.poll() is None:
                    state["phase"]="process"
                    try:
                        child.wait(timeout=.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    state["phase"]="timeout"
                    check(time.monotonic()-start<g["TTL"],"elapsed guard")
                    power()
                    state["phase"]="footprint"
                    t["attempted"]+=1
                    try:
                        t["samples"].append(driver["observe"](child.pid,start))
                    except (subprocess.SubprocessError,OSError,ValueError,KeyError):
                        t["missed"].append(round(time.monotonic()-start,6))
                        t["exit_poll"]=lib["observed_exit"](child,raw)
                        check(t["exit_poll"],"unconfirmed missed sample")
                        break
                state.update(phase="exit",code=child.returncode)
                check(child.returncode==0,"nonzero exit")
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        t.update(elapsed_s=time.monotonic()-start,wall_s=(time.time_ns()-t["spawn_ns"])/1e9)
    state["phase"]="postflight"
    attest()
    power()
    state["phase"]="route"
    side=c["bounded"](err)
    info=c["stderr"](side,job)
    state["phase"]="stdout"
    data=c["bounded"](raw)
    row=lib["parse"](data)
    study.response(row,job)
    kept=g["substitute"](data,row,g["EMPTY"])
    t.update(power_end="AC Power",swapouts=0,result_sha256=c["digest"](data),
             sampled_peak_bytes=max(map(lib["classic"]["estimate"],t["samples"]),default=0))
    return kept,dict(t,route=info,stderr_sha256=c["digest"](side),exit_code=0)
