"""Synthetic envelopes carrying public v9 values. No process or checkpoint I/O."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


C = runpy.run_path(str(Path(__file__).with_name("check.py")))
encode, digest, review = (C[k] for k in ("encode","digest","review"))


def fixture():
    """Public IDs and hashes only. All build and process metadata is fictional."""
    registration = C["R"]["registration"]("f"*64)
    spec = C["plan"](registration, "d"*64, "e"*64)
    pin = digest(encode(spec))
    rows = []
    for i,cmd in enumerate(spec["commands"]):
        start = (1+30*i)*10**9
        raw = dict(run=cmd[2]+"-0", sequence=0, audit=True, case="baseline",
                   size=8192, length=8192, prompt_sha256=spec["prompt_sha256"],
                   entry_ns=start+10**7, clock_ns=start+510_000_000, initialize_s=.4, prepare_s=.01,
                   wall_s=14.0, since_entry_s=14.501, ttft_s=11., total_s=13.8, visible_s=11.001,
                   peak_mlx_bytes=10 << 30, ids=C["anchor"]()[1]["ids"], cancelled=False,
                   route="fresh", reason="", processed=8192, reused=0, allocated_bytes=448266240,
                   cache_bytes=380390400, cache_sha256=spec["active_sha256"])
        if i:
            raw.update(fingerprint_s=2.5, restore_s=.00015, route="fallback",
                       reason="archive unavailable or rejected", restored_tokens=0,
                       shared_tokens=6144, prefix_used=6144, current_private_bytes=97274880,
                       private_bytes=97274880, shared_bytes=283115520, allocated_bytes=401080320)
        rows.append(dict(index=i,pin=pin,command=list(cmd),approved=True,launched=True,exit_code=0,
                         status="ok",stderr_empty=True,before=spec["registration_sha256"],
                         after=spec["registration_sha256"],start_ns=start,end_ns=start+15*10**9,
                         stdin_bytes=32*i,archive=dict(C["EMPTY"]) if i else None,event=raw))
    return spec, rows, pin


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec,cls.rows,cls.pin=fixture()

    def run_rows(self,rows):
        return review(self.spec,rows,self.pin)

    def bad(self,rows,index=1,reason=None):
        result=self.run_rows(rows)
        self.assertIs(result["passed"],False)
        self.assertIsNone(result["next_index"])
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["first_failure"]["index"],index)
        if reason:
            self.assertEqual(result["first_failure"]["reason"],reason)
        self.assertFalse(result["release_qualified"] or result["latency_claim"])
        return result

    def test_reconstruction(self):
        self.assertEqual(C["sources"]()["source_sha256"],self.spec["source_sha256"])
        self.assertEqual(self.spec["active_rows"],8255)
        self.assertEqual(self.spec["active_sha256"],
                         "e938a029bcac7bae2f9808e5c586fbab5468f00e8993485c6f5bffa1e0e2f2ab")
        self.assertEqual(C["stops"](self.rows[0]["event"]["ids"]),[(28,151645),(30,151643)])
        result=self.run_rows(self.rows)
        self.assertEqual(result["status"],"verified")
        for flag in ("passed","empty_archive_fallback","active_parity","full_prediction_parity"):
            self.assertTrue(result[flag])
        for key in ("verified","full_id_matches","active_matches","zero_reuse","strict_stops","correct_answers"):
            self.assertEqual(result["coverage"][key],2)
        self.assertNotIn(b'"ids"',encode(result))
        self.assertNotIn(self.spec["active_sha256"].encode(),encode(result))
        self.assertFalse(result["latency_claim"] or result["release_qualified"])

    def test_coverage_and_attempt_order(self):
        for i in (0,1):
            result=self.run_rows(self.rows[:i])
            self.assertEqual(result["status"],"incomplete")
            self.assertFalse(result["passed"])
            self.assertEqual(result["next_index"],i)
        self.bad(self.rows[::-1],0,"attempt_identity")
        self.bad([self.rows[0]]*2,1,"attempt_identity")
        self.bad(self.rows+[self.rows[1]],2,"extra_attempt")
        rows=deepcopy(self.rows)
        rows[1]["start_ns"]=rows[0]["end_ns"]-1
        self.bad(rows,1,"process_clocks")

    def test_disallowed_and_stopped(self):
        for status in sorted(C["FAILURES"]):
            rows=deepcopy(self.rows)
            started=status not in {"denied","preflight","launch"}
            rows[0].update(approved=status!="denied",status=status,launched=started,exit_code=None,
                           stderr_empty=None,event=None,start_ns=None,end_ns=None,before=None,after=None)
            out=self.bad(rows[:1],0,status)
            self.assertEqual(out["coverage"]["launched"],int(started))
            self.assertEqual(out["coverage"]["verified"],0)
            out=self.bad(rows+self.rows,0,status)
            self.assertEqual(out["coverage"]["after_stop"],3)
            self.assertEqual(out["coverage"]["verified"],0)
        rows=deepcopy(self.rows)
        rows[0]["event"]["cancelled"]=True
        self.assertEqual(self.bad(rows,0,"cancelled")["coverage"]["cancelled"],1)

    def test_repinning_a_wrong_plan(self):
        for k in ("source_sha256","kernel_sha256","scorer_sha256","manifest_sha256","ids_sha256",
                  "active_sha256","registration_sha256","binary_sha256","checkpoint_sha256",
                  "collector_sha256","build_sha256","execution","checker_sha256","control_sha256"):
            bad=dict(self.spec,**{k:"0"*64})
            with self.assertRaises(ValueError):
                review(bad,self.rows,digest(encode(bad)))
        for pin in ("",self.pin.upper(),"g"*64,None):
            with self.assertRaises(ValueError):
                review(self.spec,self.rows,pin)
        reg=deepcopy(C["R"]["registration"]("a"*64))
        reg["inputs_sha256"]["tokenizer.json"]="3"*64
        with self.assertRaises(ValueError):
            C["plan"](reg,"b"*64,"c"*64)

    def test_wrapper_and_approval(self):
        for key,value in (("approved",1),("approved",False),("launched",False),("status","passed"),
                          ("exit_code",False),("exit_code",-1),("stderr_empty",False),("before","f"*64),
                          ("after",None),("archive",None),("stdin_bytes",0),("event",None),("pin","f"*64),
                          ("command",self.spec["commands"][0]),("end_ns",self.rows[1]["start_ns"]+1)):
            rows=deepcopy(self.rows)
            rows[1][key]=value
            self.bad(rows)
        for k in C["EMPTY"]:
            rows=deepcopy(self.rows)
            rows[1]["archive"][k]=False
            self.bad(rows,1,"empty_directory")
        rows=deepcopy(self.rows)
        rows[0]["archive"]=dict(C["EMPTY"])
        self.bad(rows,0,"empty_directory")

    def test_archive_and_route(self):
        for k,value in (("archive_read_bytes",0),("archive_write_bytes",1),("write_s",.1),
                        ("reason","no compatible prefix"),("route","restored"),("reused",6144),
                        ("restored_tokens",False),("restored_tokens",6144),("prefix_used",0),
                        ("shared_tokens",0),("current_private_bytes",0),("private_bytes",0),
                        ("shared_bytes",0),("allocated_bytes",448266240),("processed",2048)):
            rows=deepcopy(self.rows)
            rows[1]["event"][k]=value
            self.bad(rows)
        rows=deepcopy(self.rows)
        del rows[1]["event"]["restore_s"]
        self.bad(rows,1,"event_schema")

    def test_scores_post_stop_and_active_state(self):
        for n,new,reason in ((0,23,"visible_answer"),(27,151643,"stop_positions"),
                            (29,1,"stop_positions"),(63,1,"forced_suffix"),
                            (44,True,"prediction_inventory")):
            rows=deepcopy(self.rows)
            rows[1]["event"]["ids"][n]=new
            self.bad(rows,1,reason)
        for key,value in (("cache_sha256","f"*64),("cache_bytes",380390401),
                          ("ids",self.rows[0]["event"]["ids"][:28]),("audit",False),
                          ("case","agent_a"),("sequence",False),("prompt_sha256","c"*64),
                          ("total_s",.01),("visible_s",None),("prepare_s",True),("entry_ns",0),
                          ("peak_mlx_bytes",0),("restore_s",12),("since_entry_s",14.1)):
            rows=deepcopy(self.rows)
            rows[1]["event"][key]=value
            self.bad(rows)
        # A coincident wrong answer or stale digest on both arms cannot pass.
        for key,value in (("cache_sha256","e"*64),("ids",[1]*64)):
            rows=deepcopy(self.rows)
            for row in rows:
                row["event"][key]=value
            self.bad(rows,0)

    def test_redaction_and_parser(self):
        for bad in (b'{"a":3,"a":4}',b'{"clock":NaN}',b'{"total_s":1e999}'):
            with self.assertRaises(ValueError):
                C["parse"](bad)
        for field in ("status","reason","unplanned"):
            rows=deepcopy(self.rows)
            target=rows[1] if field=="status" else rows[1]["event"]
            target[field]="/private/synthetic/detail"
            self.assertNotIn(b"synthetic/detail",encode(self.bad(rows)))


if __name__=="__main__":
    unittest.main()
