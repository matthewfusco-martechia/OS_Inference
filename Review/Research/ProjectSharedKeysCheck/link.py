"""Cross-check K32 state, measured memory and cancellation before reporting."""
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
LEDGER=runpy.run_path(str(HERE.parent/"ProjectSharedKeys/ledger.py"))
STAGE="cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"


def require(ok):
    if not ok:
        raise ValueError("shared K32 review disagrees with execution")


def verify(folder,meta,doc):
    """Only called after the primary verifier replays and checks the evidence stamp."""
    p=json.loads((folder/"plan.json").read_bytes())
    require(doc["pin"]==meta["pin"] and doc["stamp"]==meta["evidence"] and
            doc["stage_sha256"]==p["stage"]==STAGE and p["commands"]==LEDGER["commands"]() and
            p["row_bytes"]==LEDGER["ROW"]==48640 and doc["n"]==32704 and
            doc["profile"]=="sharedk32" and doc["timing_eligible"] is doc["release_qualified"] is False and
            doc["complete"] is doc["contract_verified"] is (not meta["stopped"]) and
            bool(doc["failures"]) is meta["stopped"])
    runs=doc["runs"]
    require(len(runs)<=14 and doc["verified"]==len(runs))
    for i,r in enumerate(runs):
        row=json.loads((folder/f"{i:02}.json").read_bytes())
        independent=LEDGER["verify"](i,row["events"])
        require(r["index"]==row["index"]==i and independent["retained_bytes"]==r["retained"] and
                independent["max_required_bytes"]==r["required"] and
                r["count"]==r["exact"]==len(row["events"]) and
                r["cancelled_prefix_ids"]==(4 if i==8 else 0))
        if not r["failures"]:
            require(r["sampled_peak_bytes"]<12<<30 and not r["missed_polls"] and r["max_gap_s"]<=1.5)
    if doc["complete"]:
        require(doc["controls_verified"] is True and len(runs)==14 and not doc["pending"] and
                doc["predictions"]==1017 and doc["cache_audits"]==30 and
                doc["matched_predictions"]==762 and doc["matched_active_caches"]==24 and
                doc["cancelled_prefix_ids"]==4 and doc["total_delivered_ids"]==1021 and
                doc["summary"]["exact"]==24 and doc["summary"]["deferrals"]==2 and
                doc["summary"]["cancelled_retried"]==1 and
                max(r["required"] for r in runs)==1805<<20 and runs[10]["retained"]==1768161280 and
                all(not r["failures"] for r in runs))
    else:
        require(all(f["index"] in (len(runs)-1,len(runs)) for f in doc["failures"]))
    return doc
