"""No inference. Mutate copies of public controls including synthetic K32 dimensions."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"study.py"))
R = runpy.run_path(str(HERE/"panel.py"))
Q,S,M = P["Q"],P["S"],P["M"]
F,encode,parse,digest,put = (P[k] for k in ("F","encode","parse","digest","put"))
ap = ArgumentParser(add_help=False)
ap.add_argument("--tokenizer",type=Path)
args,rest = ap.parse_known_args()


def build():
    b = deepcopy(S["baseline"]())
    b.update(binary="e"*64,stage_sha256=digest(encode(S["receipt"]())))
    for k in S["CHANGED"]:
        b["objects"][k] = digest(k.encode())
    return b


class Source(unittest.TestCase):
    def test_flags(self):
        for i in range(5):
            env = P["environment"](HERE,HERE,i,"7"*64)
            self.assertEqual(env[P["FLAG"]],"1")
            self.assertFalse({"OS_RESEARCH_ARCHIVE","OS_PROJECT_RESTORE_FIT","OS_RESTORE_TILE"} & set(env))
        for i in (True,-1,5,6,9):
            with self.assertRaises(ValueError):
                P["environment"](HERE,HERE,i,"7"*64)

    def test_identity(self):
        generated = build()
        S["validate_build"](generated)
        for k in ("release","objects"):
            wrong = deepcopy(generated)
            wrong[k].pop(next(iter(wrong[k])))
            with self.assertRaises(ValueError):
                S["validate_build"](wrong)

    def test_stop_before_archive(self):
        self.assertEqual(P["supervise"].__globals__["JOBS"],
            ("fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat"))
        self.assertEqual((S["ROW"],S["RESERVE"]),(48640,124518400))
        self.assertEqual(P["N"],32704)

    def test_display_checks_original_scores(self):
        ref=M["controls"]((R["DecimalRuns"](),{}))
        self.assertEqual(digest(encode(ref)),M["CONTROL_SET"])
        self.assertEqual(R["DecimalRuns"]().decode([16,18,220,22,151645]),"13 7#")


@unittest.skipUnless(args.tokenizer,"supply --tokenizer for linked offline verification")
class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = F["context"](args.tokenizer)
        cls.refs = M["controls"](cls.ctx)
        cls.plan = P["plan"](build(),cls.ctx,cls.refs)
        cls.pin = digest(encode(cls.plan))

    def fixture(self,i,previous):
        # This is a procedural receipt, deliberately retaining two wrong edited
        # G64 predictions to prove that a clean run need not earn quality credit.
        bank = Q["DOCUMENTS"]
        item = parse((bank/"rc-32704-01"/"data"/f"{i:02}.json").read_bytes())
        item["trace"]["binary_sha256"] = self.plan["build"]["binary"]
        item["start"] = F["marker"](self.pin,i,previous)
        row = item["row"]
        row["plan"] = self.pin
        turn = row["turns"][0]
        if i<2:
            prior = parse((bank/"sharedk32-32704-01"/"data"/f"{i:02}.json").read_bytes())["events"][0]
            turn["ids"] = prior["ids"]
            h = prior["cache_sha256"]
        else:
            h = digest(f"synthetic-{i}".encode())
        row["snapshots"][-1][str(turn["slot"])] = h
        usage = turn["usage"]
        pitch = (2560 if i==4 else 32768)*48640
        active = usage["active_tokens"]*48640
        usage.update(cache_sha256=h,allocated_bytes=pitch,private_bytes=active,current_private_bytes=active)
        row["admissions"][0].update(tail_bytes=pitch,extra_bytes=pitch,peak_bytes=pitch,
            required_bytes=pitch+(0 if i==4 else 124518400),chat_reserve_bytes=124518400)
        marks = item["phases"]["marks"]
        marks[3]["active"] = marks[2]["active"]+pitch
        return item

    def run_trial(self,change=None,stop=None):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            put(folder/"plan.json",self.plan)
            put(folder/"started",dict(pin=self.pin))
            previous = self.pin
            end = dict(pin=self.pin,reason="",verified=5,cleaned=True)
            for i in range(5):
                rec = self.fixture(i,previous)
                put(folder/f"{i:02}.started",rec["start"])
                if stop==i:
                    previous = digest(encode(rec["start"]))
                    end.update(verified=i,reason="busy",failed_guard=dict(sampled_peak_bytes=0,gpu_busy_pct=[75]))
                    break
                if change is not None:
                    change(i,rec)
                put(folder/f"{i:02}.json",rec)
                previous = digest(encode(rec))
            put(folder/"terminal.json",dict(end,previous=previous))
            r = P["inspect"](folder,self.pin,self.refs,self.ctx)[2]
            meta = dict(pin=self.pin,evidence=r["evidence"],stopped=stop is not None)
            self.assertEqual(encode(R["display_replay"](folder,meta,Q["DOCUMENTS"])),encode(r))
            with self.assertRaises(ValueError):
                R["display_replay"](folder,dict(meta,stopped=not meta["stopped"]),Q["DOCUMENTS"])
            return r

    def test_display_never_grants(self):
        for stop in (None,0,2,4):
            r = self.run_trial(stop=stop)
            def show(row):
                return R["view"]("sample",row,str,lambda header,lines:str(lines))
            text = show(r)
            self.assertIn("No archive",text)
            self.assertIn("answer miss" if stop is None else "stopped · busy",text)
            for key in ("quality_prerequisite","live_admission","timing_eligible","release_qualified"):
                with self.assertRaises(ValueError):
                    show(dict(r,**{key:True}))

    def test_completed_misses(self):
        result = self.run_trial()
        self.assertEqual(result["forced_ids"],512)
        self.assertTrue(result["complete"] and result["fresh_only"])
        self.assertFalse(any(result[k] for k in ("quality_prerequisite","restoration_tested",
                         "release_qualified","timing_eligible","live_admission","chat_quality_assessed")))
        self.assertEqual([r["allocated_bytes"] for r in result["jobs"]],[1520<<20]*4+[124518400])

    def test_stop_visible(self):
        for i in (0,1,3,4):
            r = self.run_trial(stop=i)
            self.assertFalse(r["complete"] or r["quality_prerequisite"])
            self.assertEqual((r["terminal"]["reason"],len(r["jobs"])),("busy",i))

    def test_no_budget_or_answer_substitutions(self):
        def flip(i,rec):
            if i==1:
                rec["row"]["turns"][0]["ids"][63] += 1
        def old(i,rec):
            if i==2:
                rec["row"]["admissions"][0]["chat_reserve_bytes"] = 117964800
        def load(i,rec):
            if i==4:
                rec["row"]["turns"][0]["usage"]["reused"] = 1
        for fn in (flip,old,load):
            with self.assertRaises(ValueError):
                self.run_trial(fn)

    def test_closed_lifetime(self):
        for phase in (2,3,4,5):
            def alter(i,rec):
                if i==3:
                    rec["phases"]["marks"][phase]["active"] -= 1
            with self.assertRaises(ValueError):
                self.run_trial(alter)


if __name__=="__main__":
    unittest.main(argv=["test_study.py",*rest])
