"""Offline generation, source checks, historical replay and temporary synthetic trials."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
panel = runpy.run_path(str(HERE/"panel.py"))
api = runpy.run_path(str(HERE/"screen.py"))
stage = runpy.run_path(str(HERE/"stage.py"))
enc,sha,g = api["encode"],api["digest"],api["g"]


def synthetic(folder,study,edits=None,count=18):
    # Keep the real control answer. Give the candidate exact synthetic answers,
    # except where a negative test deliberately corrupts a field or trace.
    profile = study.profile
    pins = {64:study.parent["registered_cli"]["64"],profile:"a"*64}
    plan = study.plan(pins,study.parent["objects"])
    raw = enc(plan)
    pin = previous = sha(raw)
    (folder/"plan.json").write_bytes(raw)
    for j in plan["jobs"][:count]:
        index,n,name,group = (j[k] for k in ("index","n","name","group"))
        change = (edits or {}).get(index)
        old, = [v for v in study.parent["jobs"] if (v["n"],v["name"],v["group"])==(n,name,64)]
        def prior(suffix):
            return json.loads((api["EVIDENCE"]/f'{old["index"]:02}.{suffix}.json').read_bytes())
        row = prior("result")
        t = prior("trace")
        row["prompt_ids"] = json.loads(study.data[n,name][0])
        if group!=64:
            row["kv_group_size"] = dict(api["WIDTHS"][profile])
            row["kv_allocated_bytes"] = j["allocated"]
            case = study.data[n,name][1]
            if name in study.lib["NAMES"]:
                codes = case["expected"]
            else:
                records,order = study.lib["quality"]["prior"]["records_for_seed"](case["seed"])
                codes = [records[i] for i in order]
            answer = " ".join(codes)
            if change=="labels":
                answer = "ACTIVE "+answer
            if change=="wrong":
                answer = "000000"+answer[6:]
            ids = study.tok.encode(answer,add_special_tokens=False).ids
            row["token_ids"] = ids+[151645]*(64-len(ids))
            row["ttft_s"] -= 0.02
        if change=="tail":
            row["token_ids"][-1] = 12 if row["token_ids"][-1]!=12 else 13
        if change=="leak":
            row["token_ids"][-6:] = study.tok.encode("839527",add_special_tokens=False).ids
        if change=="stop":
            row["token_ids"] = [198 if v==151645 else v for v in row["token_ids"]]
        if change=="layout":
            row["kv_group_size"] = 32
        if change=="prompt":
            row["prompt_ids"][167] += 1
        if change=="allocation":
            row["kv_allocated_bytes"] += 4
        if change=="swap":
            t["swapouts"] = 1
        if change=="slow":
            row["ttft_s"] += 0.02
            row["decode_tps"] *= 0.8
        row["text"] = study.tok.decode(row["token_ids"])
        raw = g["swift"](row)+b"\n"
        t.update(index=index,previous_sha256=previous,binary_sha256=pins[group],
                 result_sha256=sha(raw),spawn_ns=(index+1)*100_000_000_000)
        if change=="overlap":
            t["spawn_ns"] -= 95_000_000_000
        name = f"{index:02}"
        (folder/(name+".attempt.json")).write_bytes(enc(dict(plan=pin,index=index,previous=previous)))
        (folder/(name+".result.json")).write_bytes(g["substitute"](raw,row,g["EMPTY"]))
        (folder/(name+".trace.json")).write_bytes(enc(t))
        previous = sha(enc(t))
    return pin


class Selective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = api["Screen"](TOKENIZER,"k32")

    def test_frozen(self):
        _,lib,recall = panel["helpers"]()
        registry,files = panel["frozen"](self.study.tok,lib,recall)
        self.assertEqual(sha(enc(registry)),api["PANEL"])
        self.assertEqual(len(files),20)
        rows = {(j["fields"][0],j["position"]):json.loads(files[j["name"]]) for j in registry["jobs"][:4]}
        panel["geometry"](rows)
        rows["Elm",14050][14049] += 1
        with self.assertRaises(ValueError):
            panel["geometry"](rows)

    def test_layout(self):
        host,metal = stage["source"]()
        base = host["render"](64)[0]
        for p,(kg,vg) in stage["LAYOUTS"].items():
            files,manifest = stage["render"](p)
            self.assertEqual(sha(manifest),api["STAGES"][p])
            m = json.loads(manifest)
            self.assertEqual(m["prompts"],host["PROMPTS"])
            self.assertEqual(m["row_bytes"],48640)
            self.assertEqual(m["kv_group_size"],dict(key=kg,value=vg))
            self.assertEqual({k for k in base if files[k]!=base[k]},
                             {host["COMMAND"],host["PROMPT"],*metal["PINS"]})
            swift = files[host["PROMPT"]].decode()
            self.assertIn(f"write(keys, 0, {kg})",swift)
            self.assertIn(f"write(values, 3, {vg})",swift)
            self.assertNotIn("packed.updateQuantized",swift)
            self.assertNotIn("groupSize: packed.groupSize",swift)
            code = files[metal["KERNEL"]].decode()
            self.assertEqual(code.count("osc_unpack_narrow("+("kc" if p=="k32" else "vc")),2)
            self.assertIn("size(c.kv_heads*2,3),size(32)",files[metal["BACKEND"]].decode())
            for pitch in (9728,33792):
                for t in (0,pitch-1024,pitch-1):
                    # Every packed byte is written once, each coefficient index matches attention.
                    seen = set()
                    for x in range(16):
                        for y in range(3):
                            k = (y<2)==(p=="k32")
                            width = kg if k else vg
                            tile = 2*x+y if y<2 else x
                            heads = 128//width
                            dest = ((tile//heads)*pitch+t)*heads+tile%heads
                            for d in range(0,width,2):
                                offset = tile*width+d
                                head,channel = divmod(offset,128)
                                row = head*pitch+t
                                b = dest*(width//2)+d//2
                                self.assertEqual(dest,row*heads+(channel//4)//(width//4))
                                self.assertEqual(b,row*64+channel//2)
                                self.assertNotIn((k,b),seen)
                                seen.add((k,b))
                    self.assertEqual(len(seen),1024)

    def test_prior(self):
        s = g["Study"](api["ROOT"],TOKENIZER)
        prior = s.replay(api["EVIDENCE"],api["PARENT"],
                         evidence="a5adab41783c7b860ad8565e8e9f406e6c4505cbdcb98ab0cc6e304117bc1b42")
        self.assertEqual(prior["archive_long_control_ids_verified"],512)
        self.assertEqual([r["name"] for r in prior["failures"]],["baseline","agent_b"])
        self.assertFalse(prior["eligible_for_unseen"])

    def test_full(self):
        for s in (self.study,api["Screen"](TOKENIZER,"v32")):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                pin = synthetic(folder,s)
                result = s.replay(folder,pin)
                self.assertTrue(result["passed_both_screens"])
                self.assertEqual(result["long"]["candidate"]["correct"],48)
                self.assertEqual(result["long"]["control"]["correct"],28)
                self.assertEqual(result["stations"]["fields"],32)
                self.assertEqual(result["project"]["fields"],16)
                self.assertEqual(result["archive_long_control_ids_verified"],512)
                self.assertFalse(result["release_qualified"])
                self.assertFalse(s.replay(folder,pin,True)["eligible_for_unseen"])
                with self.assertRaises(ValueError):
                    s.replay(folder,pin,evidence="d"*64)

    def test_issues(self):
        for i,bad,tag in ((0,"tail","control_id_drift"),(1,"leak","foreign_ticket"),
                          (3,"labels","quality_loss"),(4,"stop","quality_loss"),(3,"wrong","quality_loss")):
            with self.subTest(bad=bad), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                pin = synthetic(folder,self.study,{i:bad},6)
                result = self.study.replay(folder,pin,True)
                self.assertFalse(result["eligible_for_unseen"])
                self.assertIn(tag,result["failures"][0]["failures"])
                if bad=="labels":
                    self.assertEqual(result["pairs"][1]["lost"],[])
                    self.assertTrue(result["pairs"][1]["strict_loss"])
                if bad=="stop":
                    self.assertIn("stopped",result["pairs"][2]["lost_checks"])
                with self.assertRaises(ValueError):
                    self.study.replay(folder,pin)

    def test_metadata(self):
        for bad in ("layout","allocation","prompt","swap","overlap"):
            with self.subTest(bad=bad), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                pin = synthetic(folder,self.study,{1:bad},2)
                with self.assertRaises(ValueError):
                    self.study.replay(folder,pin,True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = p.parse_args().tokenizer
    unittest.main(argv=["screen_test"])
