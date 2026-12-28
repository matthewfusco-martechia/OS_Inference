"""Offline admission and slot tests. Mock IDs and clocks carry no performance weight."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import runpy
import tempfile
import unittest

here = Path(__file__).resolve().parent
c = runpy.run_path(str(here/"ceiling.py"))
guard = "5179c89b0c90068560e369575da3fd3976d90cc291a6e1da99779ff4f79e2616"


def setUpModule():
    global source, index
    source = runpy.run_path(str(here/"report_test.py"),init_globals=dict(TOKENIZER=TOKENIZER))
    source["setUpModule"]()
    w = c["work"]
    index = c["classic"]["verify"]["fixture"](w["tokenizer"](TOKENIZER),w["FROZEN"])


def mock(root,n):
    emit = source["emit"]
    controls = {}
    for phase in ("controls","edits"):
        folder = source["phase_folder"](root,phase,n,source["PROBE"])
        for f in folder.glob("*.trace.json"):
            trace = json.loads(f.read_bytes())
            trace.update(power_start="AC Power",power_end="AC Power")
            f.write_bytes(emit(trace))
        for line in (folder/"results.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            if row["route"]=="fresh":
                controls[row["case"]] = row
    target = root/f"{n}-ceiling"
    target.mkdir()
    plan = json.loads((folder/"plan.json").read_bytes())
    plan.update(phase="ceiling",schedule=c["SCHEDULE"],binary_sha256=source["PROBE"])
    raw = (json.dumps(plan,indent=2,sort_keys=True)+"\n").encode()
    (target/"plan.json").write_bytes(raw)
    trace.update(command=c["SCHEDULE"][0],binary_sha256=source["PROBE"],elapsed_s=50.,wall_s=50.)
    (target/f"{n}-ceiling-00.trace.json").write_bytes(emit(trace))
    rows, slots = [], {}
    for i,g in enumerate(c["geometry"](index,n)):
        if g["action"]=="reset":
            slots.clear()
        elif g["action"]=="dropchat":
            del slots["2"]
        ctr = controls[g["name"]]
        row = {k:v for k,v in ctr.items() if k in c["COMMON"]}
        clock = i*3.3+.5
        row.update(before=slots.copy(),allocation=g["allocation"],command=g["op"],route="ceiling",
                   slot=g["slot"],sequence=i,run=f"{n}-ceiling-00-{i}",request_from_spawn_s=clock,
                   since_entry_s=clock+3-.04,spawn_visible_s=None if i else clock+1.01)
        if g["admitted"]:
            row.update(state="complete",cache_sha256=ctr["cache_sha256"],reused=g["reused"],
                       processed=row["length"]-g["reused"],prefix_used=g["shared"],allocated_bytes=g["retained"])
            slots[str(g["slot"])] = row["cache_sha256"]
        else:
            row.update(state="deferred",ids=[],ttft_s=None,visible_s=None,total_s=0)
        row["after"] = slots.copy()
        rows.append(row)
    (target/"results.jsonl").write_bytes(b"".join(map(emit,rows)))
    return sha256(raw).hexdigest(),rows,controls


class Ceiling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_32k_estimates(self):
        actions = list(c["geometry"](index,32704))
        self.assertEqual([g["allocation"]["required"]/2**20 for g in actions],[
            1575,1687.5,1687.5,1800,2632.5,3262.5,2542.5,2542.5,2520,2520,1575])
        self.assertEqual([i for i,g in enumerate(actions) if not g["admitted"]],[4,5])
        self.assertEqual([g["reused"] for g in actions[6:]], [16352,30660,14308,30660,0])

    def test_replay(self):
        for n in (8192,32704):
            pin,_,_ = mock(self.root,n)
            result = c["replay"](self.root,n,pin,TOKENIZER)
            self.assertEqual(result["matched_ids"],(11 if n==8192 else 9)*64)
            self.assertFalse(result["release_qualified"])
            with self.assertRaises(ValueError):
                c["replay"](self.root,n,"0"*64,TOKENIZER)

    def test_no_state_loss_no_implicit_release(self):
        _,rows,controls = mock(self.root,32704)
        for i,values in ((4,{"after":{}}),(5,{"ids":[123]}),(6,{"reused":14308}),
                         (7,{"cache_sha256":"c"*64}),(8,{"before":rows[7]["after"]}),
                         (9,{"allocation":rows[7]["allocation"]}),(10,{"state":"deferred"}),
                         (10,{"prefix_used":2046}),(0,{"unaudited":"unexpected"})):
            changed = deepcopy(rows)
            changed[i].update(values)
            with self.assertRaises(ValueError):
                c["compare"](32704,changed,index,controls)

    def test_foreign_control(self):
        pin,_,_ = mock(self.root,8192)
        for folder in ("8192-controls","8192-edits"):
            target = self.root/folder
            for f in [target/"plan.json",*target.glob("*.trace.json")]:
                doc = json.loads(f.read_bytes())
                doc["binary_sha256"] = guard
                f.write_bytes(source["emit"](doc))
        with self.assertRaisesRegex(ValueError,"wrong fresh probe"):
            c["replay"](self.root,8192,pin,TOKENIZER)

    def test_preflight_separates_arms(self):
        binary = "c"*64
        pins = {c["trial_pin"](b,n) for b in (guard,binary) for n in (8192,32704)}
        self.assertEqual(len(pins),4)
        with self.assertRaises(ValueError):
            c["trial_pin"](binary,32768)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = p.parse_args().tokenizer
    unittest.main(argv=[__file__])
