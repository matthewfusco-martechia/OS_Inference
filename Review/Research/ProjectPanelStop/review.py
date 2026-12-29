"""Archive an incomplete diagnostic, retaining the failed observation unchanged."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"ProjectSelective/panel_check.py"
PLAN="70e1383f4452f03ea1b3035b4e8b2ffc180761d2f5a9436b0a9172f4a442e02b"
COLLECTOR="c59c81cb8d01dd1a84c0574511849efec3a1696e4f9f8e41eeebacfd04bd5fa8"
PREFIX="e7a527b9ff4ba7b757d34d268c6c08b662044d56b54280bd28a95dbdec8a6713"
ALL="31d247cd3c8d061574cd6df08a9da45a723cd756fbbd0f0544a58aff217fffdf"
SEEN=("da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10",
      "ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b")
CONTROL=("25b98a396f8b5c2a7653d0cae2efb0b2aa187120c006332eea0c84fe5121e15a",
         "58cc80a68fcb9d1cdef64c1d766c6590dbf960776a6e6168d67e50c6b1e0430f")
LIMIT=1.5
BAD=24
TOTAL=32


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return sha256(b).hexdigest()


def encode(o):
    return (json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def bundle(files):
    return digest(encode({k:digest(v) for k,v in files.items()}))


def verify_files(folder):
    """Pin the failed job too. The prefix receipt alone could conceal a later attempt."""
    folder=Path(folder).absolute()
    check(folder.resolve(strict=True)==folder and folder.is_dir(),"wrong panel folder")
    names={"plan.json"}|{f"{i:02}.{s}.json" for i in range(BAD+1)
                         for s in ("attempt","trace","result")}
    check({f.name for f in folder.iterdir()}==names,"diagnostic attempts")
    files={}
    for name in sorted(names):
        path=folder/name
        check(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<2**20,"unsafe capture")
        files[name]=path.read_bytes()
    check(bundle(files)==ALL and digest(files["plan.json"])==PLAN,"changed stopped evidence")
    prefix={k:b for k,b in files.items() if not k.startswith("24.")}
    check(bundle(prefix)==PREFIX,"wrong diagnostic prefix")
    p=json.loads(files["plan.json"])
    check(p["phase"]=="diagnostic" and len(p["jobs"])==TOTAL and p["runner"]==COLLECTOR,
          "wrong diagnostic phase")
    for i in range(BAD+1):
        row=json.loads(files[f"{i:02}.result.json"])
        check(row["prompt_ids"] is None and row["text"] is None and len(row["token_ids"])==64,
              "missing redaction")
    prev=digest(files["23.trace.json"])
    t=json.loads(files["24.trace.json"])
    check(files["24.attempt.json"]==encode(dict(plan=PLAN,index=BAD,previous=prev)) and
          t["previous_sha256"]==prev and t["index"]==BAD and len(t["samples"])==t["attempted"]==71
          and t["missed"]==[] and not t["exit_poll"] and t["swapouts"]==0,"wrong failed attempt")
    return prefix,intervals(t)


def intervals(t):
    stamps=[0]+[x["seconds"] for x in t["samples"]]+t["missed"]+[t["elapsed_s"]]
    gaps=[b-a for a,b in zip(stamps,stamps[1:])]
    check(all(x>0 for x in gaps),"timestamp order")
    bad=[(i,round(g*10**9)) for i,g in enumerate(gaps) if g>LIMIT]
    check(bad==[(56,2468518000),(70,1673325000)],"different observation gap")
    return dict(first_interval=bad[0][0],intervals_over_limit=len(bad),worst_gap_ns=max(v for _,v in bad),
                limit_ns=1500000000)


def review(folder,pin,tokenizer,bank):
    check(SOURCE.resolve()==SOURCE and digest(SOURCE.read_bytes())==COLLECTOR and pin==PLAN,"panel authority")
    prefix,summary=verify_files(folder)
    q=runpy.run_path(str(SOURCE))
    check(q["g"]["MAX_GAP"]==LIMIT,"changed measurement rule")
    trial=q["Study"](Path(tokenizer),(Path(bank)/"k32-02/data",*SEEN),(Path(bank)/"panel-01/data",*CONTROL))
    # Reproduce the refusal first, before extracting any incomplete statistics.
    try:
        trial.replay(Path(folder),pin,partial=True)
    except q["g"]["Invalid"] as err:
        check(str(err)=="trial 24 failed unobserved memory interval","different panel failure")
    else:
        raise ValueError("failed measurement accepted")
    with TemporaryDirectory() as raw:
        tmp=Path(raw).resolve()
        for name,content in prefix.items():
            (tmp/name).write_bytes(content)
        r=trial.replay(tmp,pin,partial=True,evidence=PREFIX)
    check(r["processes"]==BAD and len(r["pairs"])==12 and not r["failures"] and
          r["phase"]=="diagnostic" and not r["complete"] and not r["paired_quality_preserved"] and
          not r["release_qualified"] and r["pending_indices"]==list(range(BAD,TOTAL)),
          "paired prefix cannot qualify")
    strict={k:t["exact"] for k,t in r["totals"].items()}
    check(strict=={"g64":9,"k32":11},"changed strict answers")
    return dict(attempted=BAD+1,unattempted=TOTAL-BAD-1,failed_index=BAD,reason="unobserved memory interval",
                verified_pairs=12,prefix_strict=strict,prefix_evidence=PREFIX,all_files=ALL,
                complete=False,qualification=False,timing_eligible=False,confirmation_eligible=False,**summary)
