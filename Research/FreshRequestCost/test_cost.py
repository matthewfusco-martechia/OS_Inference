"""Public receipt checks and synthetic clocks. No process is started by these tests."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

C=runpy.run_path(str(Path(__file__).with_name("cost.py")))
H=C["sha"]
PAIR=C["paired"]


def fixture(stop=16):
    """Verified-row interface only. Fake times and anchors cannot be archived as evidence."""
    pin="b"*64
    meta=dict(pin=pin,evidence="e"*64,stopped=stop<16)
    parent=dict(fast="f"*64,evidence="5c61ea22c699bd512864cc1eb6cefb036294e05fe4b22f205fe4b9a249bc0cad")
    plan=dict(study="fast-k32-natural-v1",sources=dict(study=
        "efaab5d2b84e4480ff297b696632085bbfcaabfae810443ca17c38d2bdebd164"),
        build=dict(binary="d"*64,stage="115813e4eefd4829a073c30db34febe17c40433e6b9897d27188c29d5ff04f7e"),
        parent=parent,host=C["HOST"],checkpoint=C["CHECKPOINT"],peak_exclusive=C["LIMIT"],
        power="AC Power",reuse=0,swapouts=0,limit=64,row_bytes=48640,jobs=[])
    doc=dict(meta,fast_pin=parent["fast"],fast_evidence=parent["evidence"],verified=stop,
        complete=stop==16,failure={"index":stop} if stop<16 else None,
        release=False,adaptive_authority=False,timing_eligible=False,ranking_eligible=False,rows=[])
    rows,rec,files,previous=[],{"plan.json":plan},{},pin
    for i in range(16):
        q=i//2%4
        name=f"toy-{q}"
        ok=q!=2
        arm=("reference","native")[(i+i//8)%2]
        prefix=H(name.encode())
        ids=[12+q,151645]
        stream=H(C["enc"](ids))
        fields={"answer":ok}
        rows.append(dict(mode=arm,document=name,prompt=name,session=parent["fast"],stop_ordinal=2,
                         prefix=stream,prefill=prefix,exact=ok,fields=fields))
        j=dict(index=i,n=32704,document=name,archive=f"case{i}",repeat=1+i//8,arm=arm,route=arm,
               prompt_sha256=name,tokens_sha256=stream,prefix_anchor=prefix,binary="d"*64)
        plan["jobs"].append(j)
        stored=dict(j,status="deferred",verified=False,credited=False,issues=[])
        doc["rows"].append(stored)
        if i>=stop:
            if i==stop:
                stored.update(status="interrupted",issues=["missing_outer"],elapsed_ns=430,
                              peak_bytes=12<<30)
            continue
        final=H(("active "+name).encode())
        t=600 if arm=="native" else 700
        kv=dict(prompt_after={"sha256":prefix},final={"sha256":final})
        proof=dict(arm=arm,reused=0,prompt_sha256=name,active_kv=kv)
        a=dict(proof=proof,count=2,tokens_sha256=stream,first_ns=400,last_ns=t-110,drained_ns=750,
               returned_ns=760,audit_start_ns=780,audit_end_ns=820,setup_ns=10,ready_ns=40,turn_ns=80)
        clock=dict(index=i,arm=arm,prompt_sha256=name,binary=j["binary"],policy="natural",
            n=32704,tokens_sha256=stream,engine_drain_ns=760,
            status="ok",returncode=0,events=[[ids[0],400,510,550],[151645,t-110,t,None]],
            ready_ns=50,go_ns=80,visible_ns=550,host_drain_ns=880,elapsed_ns=1000,cache_rows=32705)
        m=dict(reaped=True,fault=None,post="ok")
        mark=dict(pin=pin,previous=previous,index=i,archive=j["archive"])
        key=f"{i:02}"
        rec[key+".started"]=mark
        rec[key+".json"]=dict(marker=mark,event=dict(ticket=mark,state=a,clock=clock,
                                                     monitor=m,failure=None))
        files[key+".started"]=H(b"marker")
        files[key+".json"]=H(b"receipt")
        rec[key+".outer"]=dict(marker=mark,started=files[key+".started"],
                              receipt=files[key+".json"],returncode=0)
        previous=files[key+".outer"]=H(key.encode())
        stored.update(verified=True,credited=ok,status="ok",execution_ok=True,reaped=True,
            guard=None,outer_returncode=0,returncode=0,received=2,matched_ids=2,stop_id=151645,
            fields=fields,exact=ok,outcome="correct_stop" if ok else "wrong_stop",prompt_after_sha256=prefix,
            active_rows=32705,active_bytes=32705*48640,allocated_bytes=33792*48640,active_sha256=final,
            resident=2000,footprint=2000,peak_rss=2000,peak_bytes=2000,samples=2,max_gap_ns=10,missed=0,
            launch_to_ready_ns=50,go_ns=80,launch_to_id_ns=510,launch_to_visible_ns=550,
            launch_to_stop_ns=t,launch_to_wire_drain_ns=880,elapsed_ns=1000,
            launch_to_credited_stop_ns=t if ok else None,prepared_to_credited_stop_ns=t-80 if ok else None,
            prepared_to_stop_ns=t-80,engine_ttft_ns=400,engine_stop_ns=t-110,
            engine_drained_ns=750,engine_return_ns=760,audit_ns=40,launch_to_exit_seen_ns=960,
            supervision_ns=1060,collect_ns=1020,before_ns=20,after_ns=20)
    doc["correct_stops"]=sum(r["credited"] for r in doc["rows"])
    return (meta,files,rec,doc),rows


class Cost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=C["public"]()

    def test_archive(self):
        p=self.report["panels"]
        self.assertEqual(sum(map(len,self.report["records"].values())),54)
        self.assertFalse(self.report["claim"] or any(x["ranking_eligible"] for x in p.values()))
        self.assertEqual(len(p),7)
        v=p["width_32704"]
        self.assertEqual(v["control_cost"]["outcomes"],dict(correct_stop=4,wrong_stop=3,cap=1))
        self.assertEqual(v["alternative_cost"]["correct_stops"],7)
        self.assertIsNone(v["alternative_cost"]["coverage_windows_ns"][-1])
        self.assertFalse(v["reversed_per_doc"])
        self.assertEqual(sum(t["requests"] for t in self.report["audits"].values()),12)
        self.assertTrue(all(t["scored"]==0 for t in self.report["audits"].values()))
        self.assertTrue(all(p["short_"+k]["reversed_per_doc"] for k in ("AB","CD","AC","BD")))
        with self.assertRaisesRegex(ValueError,"digest"):
            C["publication"](C["BANK"]/"k32-02","d"*64)

    def test_separation(self):
        native=self.report["panels"]["native_32704"]
        self.assertEqual([x["strict_status"] for x in native["pairs"]],["both","both","neither","both"])
        margins=[p["exit_before_other_first_id_ns"] for p in native["pairs"]]
        self.assertEqual([round(t/1e6,2) if t else None for t in margins],[1949.11,2836.8,None,1443.99])
        self.assertIsNone(native["pairs"][2]["correct_difference_ns"])
        for key in ("short_AC","short_BD","short_AB","short_CD"):
            for pair in self.report["panels"][key]["pairs"]:
                lo,hi=pair["correct_difference_ns"]
                self.assertLess(lo,0)
                self.assertGreater(hi,0)

    def test_coverage_and_concentration(self):
        panels=C["compact"](self.report)["panels"]
        r=panels["native_32704"]
        self.assertLess(r["K32/native"]["half_covered_ns"][1],r["K32/reference"]["half_covered_ns"][0])
        self.assertIsNone(r["K32/native"]["full_covered_ns"])
        v=self.report["panels"]["width_32704"]["pairs"]
        self.assertEqual(v[-1]["strict_status"],"alternative_only")
        share=v[-1]["first_id_difference_ns"]/sum(p["first_id_difference_ns"] for p in v)
        self.assertAlmostEqual(share,.85769957)
        self.assertEqual(sum(p["correct_difference_ns"] is not None for p in v),4)

    def test_row_charge(self):
        for rows in self.report["records"].values():
            for r in rows:
                c=r["clocks_ns"]
                self.assertEqual(c["engine_first_id"]+c["generation_2_64"]+c["outside_forced"],c["process"])
                if "session_init" in c:
                    self.assertEqual(c["outside_forced"],c["entry_to_turn"]+c["id64_to_return"]+
                                     c["outside_entry_return"])

    def test_mismatches(self):
        for mutate in (lambda x:x.update(power="Battery"),lambda x:x.update(prompt="other"),
                       lambda x:x.update(block=19),lambda x:x.update(session="f"*64),
                       lambda x:x.update(policy="natural"),lambda x:x.update(audit="detached"),
                       lambda x:x["memory"].update(sampled_peak=C["LIMIT"]),
                       lambda x:x["clocks_ns"].pop("engine_first_id")):
            a,b=deepcopy(self.report["records"]["k32-02"][:2])
            mutate(b)
            with self.assertRaises(ValueError):
                PAIR([a,b],[(0,1)])
        with self.assertRaises(ValueError):
            PAIR([a],[(0,1)])

    def test_cap_and_abort(self):
        a,b=deepcopy(self.report["records"]["k32-02"][:2])
        b["stop_ordinal"]=None
        self.assertIsNone(PAIR([a,b],[(0,1)])["pairs"][0]["correct_difference_ns"])
        result=C["completion"](*fixture(3))
        self.assertFalse(result["complete"])
        side=result["panel"]["alternative_cost"]
        self.assertEqual(side["outcomes"],dict(correct_stop=1,failed=1,deferred=6))
        self.assertEqual(side["clocks"]["process"],dict(known=2,observed_ns=1430,total_ns=None))
        self.assertEqual(side["peak_sampled_bytes"],C["LIMIT"])
        self.assertIsNone(result["panel"]["pairs"][1]["first_id_difference_ns"])

    def test_natural(self):
        result=C["completion"](*fixture())
        p=result["panel"]
        self.assertTrue(result["complete"] and p["reversed_per_doc"])
        self.assertFalse(p["strict_all"] or p["ranking_eligible"])
        self.assertEqual(p["alternative_cost"]["coverage_windows_ns"],[[600,600]]*6+[None,None])
        self.assertEqual(p["pairs"][0]["correct_difference_ns"],[100,100])
        self.assertEqual(p["control_cost"]["clocks"]["process"]["total_ns"],8000)

    def test_natural_tampering(self):
        for mutate in (lambda x:x[3]["rows"][0].update(credited=False),
                       lambda x:x[3]["rows"][0].update(active_sha256="a"*64),
                       lambda x:x[3]["rows"][0].update(launch_to_stop_ns=10),
                       lambda x:x[2]["plan.json"].update(power="Battery"),
                       lambda x:x[2]["00.outer"].update(returncode=1),
                       lambda x:x[3]["rows"][1].update(samples=0),
                       lambda x:x[2]["01.json"]["event"]["clock"].update(returncode=1)):
            data,anchors=fixture()
            mutate(data)
            with self.assertRaises(ValueError):
                C["completion"](data,anchors)


if __name__=="__main__":
    unittest.main()
