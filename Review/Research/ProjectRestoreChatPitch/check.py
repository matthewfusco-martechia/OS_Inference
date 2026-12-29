"""Supplement after the correct independent supervisor has replayed the RK controls.
Never imports data, opens a checkpoint, reconstructs answers or grants admission.
"""
from copy import deepcopy
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
L = runpy.run_path(str(HERE/"ledger.py"))
Q = runpy.run_path(str(HERE.parent/"ProjectRestoreCapCheck/study.py"))
need, encode = L["need"], Q["encode"]


def parent(report, reference, pin, evidence):
    """All five independent K32 controls, including both public edits, must pass first."""
    q = report["quality"]
    need(report["pin"]==pin and report["evidence"]==evidence and Q["C"]["sha"](pin)
         and Q["C"]["sha"](evidence) and report["complete"] is True
         and report["profile"]==S["S"]["PROFILE"] and report["size"]==32704
         and report["quality_prerequisite"] is True and report["fresh_only"] is True
         and report["forced_ids"]==512 and len(report["jobs"])==5
         and q["complete"] is True and q["eligible"] is True and q["misses"]==[]
         and set(q["cases"])==set(S["S"]["JOBS"][:4])
         and all(c["k32"]["strict_stop"] is True for c in q["cases"].values())
         and q["ticket_scored"] is False and reference["plan"]==pin
         and report["jobs"][4]["match_sha256"]==Q["fingerprints"](reference),
         "RK parity or edited quality pending")


def compare(reference, row, arm, active_delta):
    """Same 04 receipt. Timing and process guards stay with the separate supervisor."""
    need(arm in ("stock","tight") and row["chat_pitch"]==arm,"wrong arm")
    pitch = L["CAPACITY"][arm]
    paid = L["owned"](pitch,row["owner_bytes"])
    pre = sum(L["sizes"](pitch)) + L["SLACK"]
    need(len(row["turns"])==len(row["admissions"])==1 and
         len(row["turns"][0]["ids"])==256 and row["action"]=="fresh-chat" and
         row["run"]=="32704-service-04" and row["size"]==32704 and row["fit"] is False and
         row["disk"]=={} and row["turns"][0]["slot"]==2 and
         L["integer"](active_delta)==paid and paid<=pre,"ticket")
    result=deepcopy(row)
    usage=result["turns"][0]["usage"]
    need(usage["allocated_bytes"]==paid and usage["active_tokens"]==2303 and
         usage["current_private_bytes"]==L["ROW"]*2303,"backing")
    usage["allocated_bytes"]=L["RESERVE"]
    q=result["admissions"][0]
    for key in ("tail_bytes","extra_bytes","peak_bytes","required_bytes"):
        need(L["integer"](q[key])==pre, "missing precharge")
        q[key]=L["RESERVE"]
    need(q["chat_reserve_bytes"]==L["RESERVE"] and q["ceiling_bytes"]==L["LIMIT"]
         and Q["fingerprints"](result)==Q["fingerprints"](reference),"control mismatch")
    return dict(pitch=pitch, logical_bytes=pitch*L["ROW"], owned_bytes=paid,
                aligned_bytes=sum(L["sizes"](pitch)), reserved_before=pre, active_bytes=L["ACTIVE"]*L["ROW"],
                live_admission=False,archive_qualified=False)
