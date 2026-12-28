"""Frozen controls, process contract and independent K32 cache and role verification."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
AUDIT = "1fe5a097782895e913507a79222f9b76d5a2546ecf16d4fd618e37f5c4f31c5d"
PIN = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
M5 = "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82"
N = 32704
CASES = ("agent_a","agent_b","archive_logbook","archive_dictionary")
ARMS = ("reference","native")
PROMPTS = {
    "32704/agent_a":"52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
    "32704/agent_b":"541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    "32704/archive_logbook":"229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "32704/archive_dictionary":"05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69",
}
ORDER = [(name,arm,audit) for audit in (True,False) for i,name in enumerate(CASES)
         for arm in (ARMS if bool(i%2)!=audit else ARMS[::-1])]
helper = HERE.parent/"ProjectActiveKV/audit.py"
if helper.resolve()!=helper or sha256(helper.read_bytes()).hexdigest()!=AUDIT:
    raise ValueError("unregistered audit verifier")
audit = runpy.run_path(str(helper))
s,g,kv,lib = (audit[k] for k in ("s","g","kv","lib"))
check,digest,encode,bounded,write = (g[k] for k in ("check","digest","encode","bounded","write"))
stamp = lib["quality"]["stamp"]
valid = kv["stamp"]
LIMIT = 12*g["GIB"]


def inputs(tok):
    """Recover precisely these two historical station prompts and two private-agent fixtures."""
    manifest,files = lib["work"]["generate"](tok)
    check(digest(lib["work"]["manifest_bytes"](manifest))==lib["PROJECT"],"wrong project workload")
    out = {}
    for case in manifest["cases"]:
        name = case["name"]
        if name in CASES and case["size"]==N:
            out[N,name] = (files[case["path"]],case,None,None)
    quality = lib["quality"]
    jobs = lib["parse"](bounded(quality["REGISTERED"],lib["STUDY"]))["jobs"]
    for case in jobs:
        name = case["split"]+"_"+case["document"]
        if name in CASES and case["arm"]=="original":
            ids,positions = quality["prior"]["prompt"](tok,N,case["seed"],document=case["document"])
            check(positions==case["record_starts"] and stamp(ids)==case["prompt_sha256"],"station layout")
            out[N,name] = (encode(ids)[:-1],case,None,None)
    for name in CASES:
        raw = out[N,name][0]
        check(lib["valid_ids"](lib["parse"](raw),N) and digest(raw)==PROMPTS[f"{N}/{name}"],
              "registered prompt drift")
    return out


def score(tok,name,case,ids):
    official,_,answer = lib["evaluate"](tok,name,case,ids)
    if name in lib["NAMES"]:
        targets = dict(zip(case["field_names"],case["expected"],strict=True))
    else:
        prior = lib["quality"]["prior"]
        codes,order = prior["records_for_seed"](case["seed"])
        targets = {prior["NAMES"][i]:codes[i] for i in order}
    detail = s["grade"](tok,ids,official,targets,answer)
    end = official["visible_ids"]
    streams = [answer,tok.decode(ids),tok.decode(ids,skip_special_tokens=False)]
    leaked = any(v in text for k,v in lib["work"]["SECRETS"].items()
                 if k!=case.get("session") for text in streams)
    return dict(visible_ids=end,stop_id=ids[end] if end<64 else None,
                through_stop_sha256=stamp(ids[:end+1]),ids_sha256=stamp(ids),
                visible=bool(answer),foreign_marker=leaked,strict=official["exact"],
                format_ok=detail["format_ok"],correct=official["correct_positions"],
                fields=official["fields"],raw_slots=detail["raw_slot_correct"])


class Prior(s["Screen"]):
    """Reconstruct only four seen pairs, binding all other records by the external evidence pin."""
    def __init__(self,tokenizer,screen):
        folder,pin,expected = screen
        root = Path(folder)
        check(pin==PIN and valid(expected) and root.is_dir() and not root.is_symlink(),"expected K32-02")
        self.tok,self.lib,self.profile = lib["work"]["tokenizer"](tokenizer),lib,"k32"
        self.data = inputs(self.tok)
        parent = lib["parse"](bounded(s["EVIDENCE"]/"plan.json",s["PARENT"]))
        raw = bounded(root/"plan.json",pin)
        binary = lib["parse"](raw)["registered_cli"]["k32"]
        old = audit["prior_plan"](parent,"k32",binary)
        check(encode(old)==raw and old["checkpoint"]==kv["CHECKPOINT"],"K32-02 registration drift")
        self.objects = dict(zip(g["OBJECTS"],old["objects"],strict=True))
        self.blocked = {lib["CLI"],binary,*parent["registered_cli"].values()}
        count = len(list(root.glob("*.trace.json")))
        check(count==18,"expected completed K32-02 records")
        files = {"plan.json":pin}
        rows = []
        end,prev = 0,pin
        for i,j in enumerate(old["jobs"]):
            blobs = []
            for suffix in ("attempt","result","trace"):
                filename = f"{i:02}.{suffix}.json"
                data = bounded(root/filename)
                files[filename] = digest(data)
                blobs.append(data)
            started,kept,trace = blobs
            check(started==encode(dict(index=i,plan=pin,previous=prev)),"prior attempt chain")
            t = lib["parse"](trace)
            name,arm = j["name"],j["group"]
            cli = old["registered_cli"][str(arm)]
            lib["fields"](t,"prior trace",index=i,binary_sha256=cli,previous_sha256=prev,command=j["command"])
            check(type(t["spawn_ns"]) is int and t["spawn_ns"]>end and lib["positive"](t["wall_s"]),
                  "prior chronology")
            if name in CASES:
                raw,case,_,_ = self.data[N,name]
                check(j["n"]==N and digest(raw)==j["prompt_file_sha256"],"wrong earlier input")
                row,proc,end = self.validate(kept,t,j,cli,prev,end)
                check(proc["sampled_peak_bytes"]<LIMIT,"previous memory breach")
                ids = row["token_ids"]
                grade = score(self.tok,name,case,ids)
                check(not grade["foreign_marker"],"unrelated ticket in prior answer")
                if arm==64:
                    check(grade["ids_sha256"]==j["control"]["ids_sha256"],"previous control drift")
                else:
                    check(arm=="k32","wrong arithmetic profile")
                    self.data[N,name] = (raw,case,ids,dict(index=i,result=t["result_sha256"],score=grade))
                rows.append(i)
            else:
                end = t["spawn_ns"]+round(1e9*t["wall_s"])
            prev = digest(trace)
        check(rows==[4,5,10,11,12,13,14,15] and all(x[2] for x in self.data.values()),"previous pairs")
        check(set(files)=={p.name for p in root.iterdir()} and digest(encode(files))==expected,
              "K32-02 evidence mismatch")
        self.after=end
        self.binding=dict(plan=pin,evidence=expected,executable=binary,rows_bound=count,rows_replayed=rows)


def job(i,prior):
    name,arm,audit_on = ORDER[i]
    raw,_,_,source = prior.data[N,name]
    return dict(index=i,n=N,name=name,arm=arm,audit=audit_on,group="k32",prior=source,
                allocated=kv["PITCH"][N]*kv["ROW_BYTES"],prompt_file_sha256=digest(raw),
                command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                env=dict(OS_FAST_K32=arm,OS_FAST_K32_AUDIT=str(int(audit_on))))


def sidecar(record,j):
    native = j["arm"]=="native"
    proof = record["active_kv"]
    expected = dict(schema=1,arm=j["arm"],audit=j["audit"],n=N,reused=0,limit=64,width=2044,
                    chunks=16,pitch=33792,kg=32,vg=64,active=N+63,appends=40*17,
                    projections=39*5*16 if native else 0,tails=39*5 if native else 0,
                    histories=39*15 if native else 0,history_tails=39 if native else 0,
                    fused=39*16 if native else 0,prompt_sha256=j["prompt_file_sha256"],
                    active_kv=proof if j["audit"] else None)
    check(encode(record)==encode(expected),"wrong route or counters")
    if j["audit"]:
        return kv["verify"](proof,"k32",j["prompt_file_sha256"],N)
    return None


def stderr(raw,j):
    check(raw.startswith(b"M5_K32 "),"missing route receipt")
    obj=lib["parse"](raw[7:])
    check(b"M5_K32 "+encode(obj)==raw,"noncanonical stderr or extra diagnostics")
    sidecar(obj,j)
    return obj
