"""Only sealed calibration rows and synthetic clocks. No live trial or model files."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import json
import runpy
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
D = SimpleNamespace(**runpy.run_path(str(HERE/"stage.py")))
G, P = D.G, D.G.P
pack = P.compact
FIXTURE = G.PREVIOUS/"test_follow.py"
if P.digest(FIXTURE) != "fc5e0d7c41654230264895f7f71239801a6409e54f84643a9f167a03c4747719":
    raise ValueError("fixture drift")
fixture = runpy.run_path(str(FIXTURE))["fixture"]


def examples():
    rows, plan, pin, _ = fixture()
    for i in (0, 2):
        tr = rows[i]["trace"]
        end = (60 if i else 500)*10**6
        tr["calls"] = [[1,3,4,30_000,31_000], [2,1,3,5_000_000,49_000_000],
                       [2,5,0,6_000_000,45_000_000], [2,2,3,50_000_000,52_000_000],
                       [2,3,3,52_000_000,end]]
        tr["commands"] = [[1,4,end+1_000_000,end+10_000_000,end+100_000_000,end+120_000_000]]
    return rows, plan, pin


@contextmanager
def archive(data):
    rows, plan, pin = data
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp)
        (path/"plan.json").write_bytes(pack(plan)+b"\n")
        raw = b"".join(pack(r)+b"\n" for r in rows)
        (path/"rows.jsonl").write_bytes(raw)
        evidence = P.T.sha(raw)
        (path/"seal.sha256").write_text(evidence+"\n")
        yield path, pin, evidence


def trial():
    rows = examples()[0]
    future = []
    for i, on in enumerate(G.ORDER):
        x = deepcopy(rows[2 if on else 0])
        dur = x["end"]["monotonic_ns"] - x["start"]["monotonic_ns"]
        for field in ["monotonic_ns", "unix_ns"]:
            x["start"][field] = (i+1)*40_000_000_000
            x["end"][field] = x["start"][field]+dur
        tr = x["trace"]
        tr["stop_ns"] = x["result"]["warm"]["phase"]["elapsed_ns"]["native_return"]+10_000
        if on:
            tr["requests"][0][3] = 1
            tr["calls"] = [[0,1,3,-140_000_000,-135_000_000], [0,5,0,-139_000_000,-136_000_000],
                           [0,2,3,-132_000_000,-130_000_000], [0,3,3,-130_000_000,-110_000_000],
                           [1,3,4,30_000,31_000]]
        start = 400_000_000
        charge = dict(on=on, mask=4, hits=[0,0,0,10 if on else 0,0,0,0], commits=0,
                      begin_ns=250_000_000, end_ns=300_000_000 if on else 250_001_000,
                      startup_ns=start, until_ns=start+tr["between_ns"]+
                      x["result"]["warm"]["phase"]["elapsed_ns"]["native_return"]+100,
                      cpu_ns=[0,100_000_000,120_000_000 if on else 100_001_000,
                              180_000_000,1_000_000_000,1_200_000_000 if on else 1_400_000_000])
        x.update(prime=charge,index=i,pin="a"*64,binary="c"*64)
        future.append(x)
    return future


class TestGate(unittest.TestCase):
    def test_accept_and_reject(self):
        with archive(examples()) as args:
            g = G.prerequisite(*args)
            self.assertTrue(g["eligible_for_design"])
            self.assertEqual(g["selected"],[3])
            self.assertEqual(g["first_direct_ns"], 489_000_000)
            self.assertEqual(g["direct_delta_ns"],440_000_000)
            self.assertFalse(g["promotion"] or g["launch"])
        # Previously approved synthetic parent threshold alone cannot authorize priming.
        with archive(fixture()[:3]) as args:
            g = G.prerequisite(*args)
            self.assertTrue(g["parent_crossed"])
            self.assertFalse(g["eligible_for_design"])

    def test_require_complete_verified(self):
        with archive(examples()) as (folder,pin,evidence):
            with self.assertRaises(ValueError):
                G.prerequisite(folder,pin,"9"*64)
            with self.assertRaises(ValueError):
                G.prerequisite(folder,"9"*64,evidence)
            (folder/"seal.sha256").unlink()
            with self.assertRaises(ValueError):
                G.prerequisite(folder,pin,evidence)
        data = examples()
        data[0][1]["result"]["warm"]["token_ids"] = [0]
        with archive(data) as args, self.assertRaises(ValueError):
            G.prerequisite(*args)

    def test_wrong_causes(self):
        for defect in ("pending","prior","early","parallel","late","changed","clear","negative"):
            data = examples()
            tr = data[0][0]["trace"]
            if defect == "pending":
                tr["commands"].append([0]*6)
            if defect == "prior":
                tr["requests"][1][3] = 1
            if defect == "early":
                tr["commands"][0][2] = 8_000_000
            if defect == "parallel":
                tr["calls"].append([2, 1, 5, 8_000_000, 490_000_000])
            if defect == "late":
                tr["calls"][-1][3] = 495_000_000
            if defect == "changed":
                tr["requests"][2][3] += 1
            if defect == "clear":
                tr["calls"].append([1,4,3,60_000,61_000])
            if defect == "negative":
                tr["calls"][-1][-1] = 53_000_000
            with self.subTest(defect), archive(data) as args:
                self.assertFalse(G.prerequisite(*args)["eligible_for_design"])

    def test_pricing(self):
        with archive(examples()) as args:
            r = G.assess(*args, trial(), "a"*64, "c"*64)
            self.assertTrue(r["survives_falsification"])
            self.assertFalse(r["promotion"])
            row = r["observations"][1]
            self.assertEqual(row["prime_wall_ns"],50_000_000)
            self.assertEqual(row["prime_cpu_ns"],20_000_000)
            self.assertEqual(row["follow_visible_with_prime_ns"]-row["follow_visible_ns"],50_000_000)
            for i in (1,2):
                t = trial()
                t[i]["prime"]["begin_ns"] = 1
                result = G.assess(*args, t, "a"*64, "c"*64)
                self.assertIn("charged_under_target",result["pairs"][i-1]["failed"])
                self.assertFalse(result["survives_falsification"])
            t = trial()
            t[2]["prime"]["cpu_ns"][-1] += 1_000_000_000
            result = G.assess(*args, t, "a"*64, "c"*64)
            self.assertIn("cpu_protected",result["pairs"][1]["failed"])

    def test_no_credit_for_displacement_or_noncausal_gain(self):
        with archive(examples()) as args:
            result = G.assess(*args,trial(),"a"*64,"c"*64)
            off, on = result["observations"][:2]
            for bad in (dict(on,prime_wall_ns=off["follow_visible_ns"]-on["follow_visible_ns"]),
                        dict(on,pre_submit_ns=off["pre_submit_ns"]),
                        dict(on,follow_visible_ns=off["follow_visible_ns"]+1)):
                self.assertIn("gain_after_charge",G.compare(off,bad)["failed"])
            for change in ("work", "extra", "wrong prompt"):
                t = trial()
                if change == "work":
                    t[1]["trace"]["commands"][0][1] -= 1
                if change == "extra":
                    t[1]["extra"] = 7
                if change == "wrong prompt":
                    t[1]["result"]["warm"]["prompt_sha256"] = "d"*64
                with self.assertRaises(ValueError):
                    G.assess(*args, t, "a"*64, "c"*64)

    def test_invalid_trials(self):
        with archive(examples()) as args:
            for key, value in (("commits",1),("on",False),("mask",3),("hits",[0]*7),
                               ("until_ns",10),("cpu_ns",[0]*6),("startup_ns",1),
                               ("begin_ns",290_000_000)):
                t = trial()
                t[1]["prime"][key] = value
                with self.subTest(key), self.assertRaises(ValueError):
                    G.assess(*args,t,"a"*64,"c"*64)
            for t in (trial()[:3], list(reversed(trial()))):
                with self.assertRaises(ValueError):
                    G.assess(*args,t,"a"*64,"c"*64)

    def test_source_templates(self):
        # Only inert anchors, no third-party source tree required.
        swift = {"Command.swift":b"""static func main() async {
let env = ProcessInfo.processInfo.environment
var output = try runTurn { ids }
guard let trace = osc_follow_report(),
next["phase"] = fields""", "headers/TraceAPI.h":b""}
        files = {P.T.DEVICE:b"""extern "C" void osc_follow_turn(uint64_t start) {
starts[i] = start;
return kernel_it->second.get();
buffer_->commit();""", D.QUANTIZED:b"original"}
        v, c = D._overlay(swift, files, [1,3])
        self.assertIn(b"mask = 5;", c[P.T.DEVICE])
        self.assertEqual(c[D.QUANTIZED], b"original"+D.PREPARE.encode())
        self.assertNotIn("dispatch", D.PREPARE)
        self.assertLess(v["Command.swift"].index(b"osc_prime_prepare"),v["Command.swift"].index(b"runTurn"))
        for fields in ([],[4],[1,1],[True]):
            with self.assertRaises(ValueError):
                D._overlay(swift, files, fields)


if __name__=="__main__":
    unittest.main()
