"""Synthetic report-and-receipt tests. No device, tokenizer, archive, or panel inputs."""
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
import unittest

m = runpy.run_path(str(Path(__file__).with_name("review.py")))
digest,compact = m["digest"],m["compact"]


def fake(folder,control=None,count=None,change=None):
    folder.mkdir()
    groups = ["g64","k32"] if control else ["g64"]
    def save(path,obj):
        raw = compact(obj)+b"\n"
        path.write_bytes(raw)
        return digest(raw)
    cli = {k:("a" if k=="g64" else "b")*64 for k in groups}
    bind = dict(diagnostic=dict(plan=control[1],evidence=control[2],g64=cli["g64"]),
                seen=dict(plan="c"*64,evidence="d"*64,profile="k32")) if control else {}
    if change=="identity":
        cli["g64"]="e"*64
    jobs = []
    for i in range(16):
        for k in (groups if i%4 in (0,3) else groups[::-1]):
            name = f"reserved_{i:02}"
            jobs.append(dict(index=len(jobs),name=name,n=32704,panel_index=i,group=k,
                         allocated=33792*(48640 if k in m["WIDTHS"] else 46080),
                         prompt_file_sha256=digest(name.encode()),command=["probe",name],checkpoint=m["DEFAULT"]))
    plan = dict(registered_cli=cli,stage={k:m["STAGES"][k] for k in groups},panel=m["PANEL"],
        runner=m["RUNNER"],helper=m["HELPER"],schema=1,phase="diagnostic",qualification=bind,
        objects=["a"*64],profile_inputs={"g64":{"config":"c"*64}},jobs=jobs)
    if change=="confirmation":
        plan["phase"]="confirmation"
    if change=="index":
        jobs[0]["panel_index"]=16
    if change=="prompt":
        jobs[1]["prompt_file_sha256"]=digest(b"other")
    if change=="checkpoint":
        jobs[1]["checkpoint"]="c"*64
    pin = prev = save(folder/"plan.json",plan)
    files,rows,streams = {"plan.json":pin},[],{}
    total = len(jobs) if count is None else count
    for idx,j in enumerate(jobs[:total]):
        i,key = j["panel_index"],j["group"]
        code = m["ORDER"][i%16]
        label = "Ash" if code[0]=="A" else "Elm"
        target = str(123456+i//4)
        answer = target if code in ("A0","E1") else "654321"
        if i==4:
            answer = target+"2"
        if i==5:
            answer = target[:3]+" "+target[3:]
        if key=="k32":
            answer = target if code in ("E0","A1") else "654321"
        prefix = [15+int(c) if c.isdigit() else 220 for c in answer]
        ids = prefix+[151645]*(64-len(prefix))
        if change=="late" and idx==0:
            ids[-1]=198
        streams[i,key]=ids
        attempt = dict(index=idx,plan=pin,previous=prev)
        result = dict(prompt_ids=None,text=None,token_ids=ids,reused_tokens=0,kv_bits=4,
                      kv_allocated_bytes=j["allocated"],kv_group_size=m["WIDTHS"].get(key,64))
        trace = dict(index=idx,previous_sha256=prev,command=j["command"],binary_sha256=cli[key],
                     checkpoint_sha256=j["checkpoint"])
        for tag,obj in (("attempt",attempt),("result",result),("trace",trace)):
            filename=f"{idx:02}.{tag}.json"
            files[filename]=save(folder/filename,obj)
        prev = files[filename]
        correct = answer==target
        rows.append(dict(name=j["name"],group=key,document=i//4,kind="single",
            position=(14050,18138)[int(code[1])],foreign_markers=False,sampled_peak_gib=11,
            expected={label:target},raw_runs=re.findall(r"\d+",answer),details={"other_station":None},
            fields={label:correct},raw_slot_correct={label:correct},exact=correct,visible=True,
            visible_text=answer,visible_ids=len(prefix),stopped=True,stop_id=151645,
            format_ok=bool(re.fullmatch("[0-9]{6}",answer)),predictions_sha256=digest(compact(ids))))
    if change=="grade":
        rows[0]["exact"]=not rows[0]["exact"]
    evidence = digest(compact(files)+b"\n")
    pairs = []
    if control:
        for i in range(total//2):
            diff=[k for k in range(64) if streams[i,"g64"][k]!=streams[i,"k32"][k]]
            pairs.append(dict(name=jobs[i*2]["name"],first_changed_index=diff[0] if diff else None,
                              different_ids=len(diff)))
    if change=="first":
        pairs[0]["first_changed_index"]=32
    report = dict(plan_sha256=pin,evidence_sha256=evidence,qualification=bind,
                  rows=rows,phase="diagnostic",processes=total,complete=total==len(jobs),
                  pending_indices=list(range(total,len(jobs))),failures=[],pairs=pairs)
    if change=="loss":
        report["failures"]=[dict(name=jobs[0]["name"],quality_loss=True)]
    path=folder.with_suffix(".summary")
    return folder,pin,evidence,path,save(path,report)


class Review(unittest.TestCase):
    def test_reversals(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=fake(root/"old")
            tests=m["analyze"](c,fake(root/"paired",c))
            first,second=tests["documents"][:2]
            self.assertTrue(first["g64"]["name_reversal"])
            self.assertTrue(first["g64"]["position_reversal"])
            self.assertEqual(set(first["direction_flips"]),set(m["EDGES"]))
            self.assertEqual(first["g64"]["correct"],2)
            self.assertEqual(first["matched"]["E0"]["first_difference"],0)
            self.assertEqual(second["g64"]["cells"]["A0"]["kind"],"trailing_digits")
            self.assertEqual(second["g64"]["cells"]["A0"]["first_digit_error"],6)
            self.assertEqual(second["g64"]["cells"]["E1"]["kind"],"right_digits_wrong_format")
            self.assertIsNone(second["g64"]["cells"]["E1"]["first_digit_error"])
            self.assertNotIn("123456",json.dumps(tests))

    def test_partial(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=fake(root/"old")
            p=fake(root/"paired",c,count=3)
            with self.assertRaises(ValueError):
                m["analyze"](c,p)
            doc=m["analyze"](c,p,partial=True)["documents"][0]
            self.assertEqual(doc["k32"]["scored"],1)
            self.assertIsNone(doc["k32"]["position_reversal"])
            self.assertEqual(len(doc["matched"]),1)
            with self.assertRaises(ValueError):
                m["analyze"](fake(root/"incomplete",count=2),p,partial=True)

    def test_loss_closes_the_paired_diagnostic(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=fake(root/"old")
            p=fake(root/"at_loss",c,count=2,change="loss")
            doc=m["analyze"](c,p,partial=True)["documents"][0]
            self.assertEqual(len(doc["matched"]),1)
            for count in (1,3,4):
                p=fake(root/str(count),c,count=count,change="loss")
                with self.assertRaisesRegex(ValueError,"must end"):
                    m["analyze"](c,p,partial=True)

    def test_pins_and_confirmation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=fake(root/"old")
            for idx in (1,2,4):
                altered=list(c)
                altered[idx]="f"*64
                with self.assertRaises(ValueError):
                    m["analyze"](altered)
            for kind in ("confirmation","index","grade"):
                bad=fake(root/kind,change=kind)
                if kind=="confirmation":
                    bad[3].unlink()  # phase rejection must precede even the report read
                with self.assertRaisesRegex(ValueError,"diagnostic" if kind=="confirmation" else "."):
                    m["analyze"](bad)
            for kind in ("identity","late","prompt","first","checkpoint"):
                with self.subTest(kind=kind),self.assertRaises(ValueError):
                    m["analyze"](c,fake(root/kind,c,change=kind))
            (c[0]/"00.trace.json").write_bytes(b"{}\n")
            with self.assertRaises((ValueError,KeyError)):
                m["analyze"](c)

    def test_stop_phases(self):
        for index,phase in ((0,"first_id"),(4,"before_stop"),(6,"at_stop"),(61,"after_stop")):
            row=dict(ids=[16]*6+[151645]*58,score=dict(exact=True,visible_ids=6))
            ids=row["ids"].copy()
            ids[index]=17
            self.assertEqual(m["difference"](row,dict(row,ids=ids))["phase"],phase)


if __name__=="__main__":
    unittest.main()
