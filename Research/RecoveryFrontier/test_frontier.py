"""Offline regressions. All proposed records and changes exist only in memory."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import runpy
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
with patch("subprocess.Popen",side_effect=AssertionError("offline only")):
    F=runpy.run_path(str(HERE/"frontier.py"))
    R=runpy.run_path(str(HERE/"repair.py"))
V=F["V"]


def digest(word):
    return sha256(str(word).encode()).hexdigest()


def fake_state(prompt):
    def one(n):
        planes=[digest((n,prompt,i)) for i in range(240)]
        return V["mark"]("k32",prompt,32704,n,planes)
    before=one(32704)
    return dict(schema=1,profile="k32",key=32,value=64,checkpoint=V["CHECKPOINT"],
                prompt_sha256=prompt,pitch=33792,prefill=before,prefix_after_decode=before["sha256"],
                final=one(32767))


def physical_change(row,phase,i):
    s=row["kv"]
    p=s[phase]
    data=p["planes"][:]
    data[i]=digest("other"+data[i])
    s[phase]=V["mark"]("k32",row["prompt"],32704,p["active_tokens"],data)
    s["prefix_after_decode"]=s["prefill"]["sha256"]


def attach_grade(row,ref):
    g=F["grade"](row["ids"],ref["target"])
    row["primary"]=dict(exact=g["exact"],positions=sum(g["position"]),visible=g["visible"],stop=g["stop"],
                        assisted=False,foreign=False)


def records(bank):
    """Fabricated commissioning sequence. The symbols never enter a model."""
    rows=[]
    for name in F["ALL"]:
        ref=bank[name]
        prompt=ref["prompt"]
        borrowed=ref["kv"] or fake_state(prompt)
        for role in F["ROLES"]:
            trial=role in ("change","observed")
            ids=ref["ids"][:]
            if trial:
                ans=F["canonical"](ref["target"])
                ids[:len(ans)]=ans
            side=dict(sha256=digest(name),after=digest(name),groups=32704*40*8*2,changed=20,
                      applied=20*63 if trial else 0)
            row=dict(index=len(rows),name=name,role=role,ids=ids,kv=deepcopy(borrowed),
                     prompt=prompt,profile=F["PROFILE"],side=None if role=="reference" else side)
            if trial:
                physical_change(row,"final",8)
                if ids[:-1]!=ref["ids"][:-1]:
                    physical_change(row,"final",0)
            attach_grade(row,ref)
            rows.append(row)
    return rows


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("subprocess.Popen",side_effect=AssertionError("offline only")):
            cls.bank=F["controls"]()
        cls.full=records(cls.bank)

    def assess(self,rows):
        with patch.dict(F["assess"].__globals__,controls=lambda:self.bank):
            return F["assess"](rows)

    def test_sealed_denominators_and_active_overlap(self):
        r=F["summary"](self.bank)
        self.assertEqual(r["observed"],dict(questions=10,fields=64,positions=61,raw=61,strict_stopped=8,stopped=10))
        self.assertEqual(r["g64"],dict(questions=10,fields=64,positions=36,raw=45,strict_stopped=4,stopped=7))
        self.assertEqual(r["orders"],dict(questions=3,fields=24,positions=21,raw=21,strict_stopped=1,stopped=3))
        self.assertEqual({k:v["first_error"] for k,v in r["stock_k32"].items() if not v["strict"]},
                         {"original":48,"sham":42})
        self.assertEqual(len(r["active_pairs"]),8)
        self.assertEqual((r["first_stage"]["positions"],r["other_five"]["positions"]),(33,28))
        self.assertEqual(r["missing_historical_active"],["held_out_logbook","chat"])
        self.assertEqual(len({a["prompt"] for a in self.bank.values()}),10)
        self.assertNotIn("token",json.dumps(r))

    def test_locked_prefix(self):
        for n in range(65):
            expected=([[64,64,10]] if n<=42 else [[63,63,9],[64,62,9]] if n<=48 else [[61,61,8]])
            self.assertEqual(F["frontier"](self.bank,n),expected)
        for n in (-1,65,True,0.):
            with self.assertRaises(ValueError):
                F["frontier"](self.bank,n)

    def test_synthetic_extractor_hole_at_last_opportunity(self):
        # A deliberately invalid slot, never an intervention in an answer.
        target=[str(i)*6 for i in range(1,9)]
        truth=F["canonical"](target)
        for k in range(43,49):
            frozen=truth[:42]+[23]*(k-42)
            bad_width=frozen+[23]*(k==48)+[220]+truth[42:]
            legal=frozen+[23]*(48-k)+truth[48:]
            if k==48:
                self.assertEqual(len(bad_width),64)
            for stream,point in ((bad_width,(8,6,0)),(legal,(7,7,0))):
                answer=stream+[220]*(64-len(stream))
                g=F["grade"](answer,target)
                self.assertEqual(F["projected"](g),point)
                self.assertEqual(g["format_ok"],point==(7,7,0))

    def test_two_separate_failures_and_early_stop(self):
        for name,idx in (("original",48),("sham",42)):
            rows=deepcopy(self.full[:F["ALL"].index(name)*4+3])
            ref=self.bank[name]
            r=rows[-1]
            r["ids"]=ref["ids"][:]
            r["ids"][49:]=[220]*15
            attach_grade(r,ref)
            result=self.assess(rows)
            self.assertEqual(result["first_hold"]["kind"],"quality")
            g=result["rows"][-1]["grade"]
            self.assertEqual(g["positions"],7 if idx==48 else 6)
            self.assertTrue(g["stopped"])
            self.assertTrue(g["post_stop_only"] or r["ids"]==ref["ids"])

    def test_no_stop_with_full_credit_on_extracted_fields(self):
        for extra,exact in (([],True),([220]+[15]*7,False)):
            rows=deepcopy(self.full[:3])
            r=rows[-1]
            head=r["ids"][:27]+extra
            r["ids"]=head+[220]*(64-len(head))
            physical_change(r,"final",0)
            attach_grade(r,self.bank["baseline"])
            a=self.assess(rows)
            g=a["rows"][-1]["grade"]
            self.assertEqual((g["positions"],g["strict"],g["exact"],g["stopped"]),(4,False,exact,False))
            self.assertEqual(g["malformed_runs"],int(not exact))
            self.assertEqual(a["first_hold"]["kind"],"quality")
            self.assertEqual(a["witnessed_pairs"],0)
            self.assertEqual(a["unattempted_cases"],list(F["ALL"][1:]))
            with self.assertRaisesRegex(ValueError,"continued"):
                self.assess(rows+self.full[3:4])

    def test_first_hold_vs_unattempted(self):
        rows=deepcopy(self.full[:7])
        end=rows[-1]
        for field in ("ids","kv","primary","side"):
            del end[field]
        end["failure"]="orphan"
        r=self.assess(rows)
        self.assertEqual(r["first_hold"],dict(index=6,kind="technical",reason="orphan"))
        self.assertEqual((r["spent"],r["witnessed_pairs"],r["checked_candidate_answers"]),(7,1,1))
        self.assertEqual(r["untested_indices"],list(range(7,40)))
        self.assertEqual(r["unattempted_cases"],list(F["ALL"][2:]))
        self.assertEqual(r["unattempted_candidate_cases"],list(F["ALL"][2:]))
        self.assertEqual(self.assess(rows[:-1])["unattempted_candidate_cases"],list(F["ALL"][1:]))
        self.assertEqual(self.assess(rows[:-1])["status"],"pending")

    def test_late_ids_allowed_only_between_different_policies(self):
        rows=deepcopy(self.full[:4])
        for a in rows[2:]:
            a["ids"][-1]=(a["ids"][-1]+1)%151936
        r=self.assess(rows)
        self.assertEqual(r["witnessed_pairs"],1)
        self.assertTrue(r["rows"][-1]["grade"]["post_stop_only"])
        for i in (0,1,3):
            x=deepcopy(rows)
            x[i]["ids"][-1]=(x[i]["ids"][-1]+1)%151936
            self.assertEqual(self.assess(x[:i+1])["first_hold"]["kind"],"technical")

    def test_semantic_pass_does_not_override_exact_stop(self):
        rows=deepcopy(self.full[:3])
        r=rows[-1]
        r["ids"][27]=151643
        physical_change(r,"final",0)
        attach_grade(r,self.bank["baseline"])
        got=self.assess(rows)
        self.assertTrue(got["rows"][-1]["grade"]["strict"])
        self.assertEqual(got["first_hold"]["kind"],"quality")

    def test_unverified_new_history(self):
        rows=deepcopy(self.full[:11])
        rows[-1]["kv"]=deepcopy(rows[-2]["kv"])
        self.assertEqual(self.assess(rows)["first_hold"]["kind"],"technical")

    def test_applied_coverage_and_frozen_identity(self):
        for arm,mutation in ((1,dict(applied=1)),(2,dict(applied=0)),(3,dict(changed=21,applied=21*63)),
                             (3,dict(after=digest("switch"))),(2,dict(groups=20)),
                             (2,dict(sha256=digest("foreign"),after=digest("foreign")))):
            rows=deepcopy(self.full[:arm+1])
            rows[-1]["side"].update(mutation)
            self.assertEqual(self.assess(rows)["first_hold"]["kind"],"technical")

    def test_unassisted_only_and_privacy(self):
        for key in ("assisted","foreign"):
            rows=deepcopy(self.full[:3])
            rows[-1]["primary"][key]=True
            self.assertEqual(self.assess(rows)["first_hold"]["kind"],"technical")

    def test_first_post_stop_change_at_32_is_still_consumed(self):
        rows=deepcopy(self.full[:4])
        for row in rows[2:]:
            row["ids"][32]=(row["ids"][32]+1)%151936
            physical_change(row,"final",0)
        got=self.assess(rows)["rows"][-1]["grade"]
        self.assertTrue(got["post_stop_only"] and got["strict"])
        self.assertEqual(got["first_difference"],32)

    def test_rederived_wrong_roots(self):
        for i,stage,slot in [(0,"final",1),(1,"final",7),(2,"prefill",50),(2,"final",2),
                             (3,"final",55),(33,"final",5)]:
            with self.subTest(i=i,stage=stage):
                x=deepcopy(self.full[:i+1])
                physical_change(x[-1],stage,slot)
                self.assertEqual(self.assess(x)["first_hold"]["kind"],"technical")

    def test_cannot_exchange_or_drop_jobs(self):
        for field,value in (("profile","unregistered"),("name","sham"),("index",False),("role","change"),
                            ("prompt",digest("not this request"))):
            with self.assertRaisesRegex(ValueError,"identity"):
                self.assess([dict(self.full[0],**{field:value})])
        with self.assertRaisesRegex(ValueError,"identity"):
            self.assess(self.full[:1]+self.full[2:3])

    def test_foreign_primary_or_side_record(self):
        for i,key,value in [(1,"side",None),(2,"side",digest("wrong")),(3,"primary",{}),(0,"ids",[0]*63)]:
            x=deepcopy(self.full[:i+1])
            x[-1][key]=value
            self.assertEqual(self.assess(x)["first_hold"]["kind"],"technical")

    def test_single_policy_only(self):
        r=self.assess(self.full)
        self.assertEqual((r["witnessed_pairs"],r["observed_positions"],r["observed_strict"]),(10,64,10))
        self.assertFalse(r["dispatch_allowed"] or r["eligible_for_release"])
        self.assertEqual(self.assess(self.full[:20])["missing_candidate_answers"],5)
        self.assertEqual(self.assess(self.full[:20])["status"],"pending")


class Arithmetic(unittest.TestCase):
    def test_addressing(self):
        self.assertEqual(R["offset"](0,0,0,0),0)
        self.assertEqual(R["offset"](0,0,0,15),0)
        self.assertEqual(R["offset"](0,0,0,16),4)
        self.assertEqual(R["offset"](0,1,0,0),8*33792)
        self.assertEqual(R["offset"](39,7,32703,31)+4,33792*2560-8*(33792-32704))
        for x in ((0,0,32704,0),(0,0,32766,0),(-1,7,0,0),(39,8,1,5),(2,0,1,32)):
            with self.assertRaises(ValueError):
                R["offset"](*x)

    def test_counterexample(self):
        x=R["falsify"]()
        self.assertEqual(x["changed_groups"],80)
        self.assertGreater(x["relative_squared_error_reduction"],0)
        self.assertEqual(x["equal_weight_output"],dict(target=.5,stock=.5,change=.625))

    def test_zero_and_tie(self):
        b=R["bf"]
        z=[b(0.)]*64
        f=R["pack64"](z)
        self.assertEqual(R["select"](z,f),0)
        x=[b(.25),b(-.25),b(15.)]+z[3:]
        f=([0]*8,b(1.),b(0.))
        self.assertEqual(R["select"](x,f),0x80020000|b(15.))
        x[2]=b(0.)
        word=R["select"](x,f)
        self.assertEqual(word,0x80000000|b(.25))
        with self.assertRaisesRegex(ValueError,"adaptive write"):
            R["verify"](x,f,0x80010000|b(-.25))
        for w in (1,2**32,-1,True,0x80400000,0x80007f80,0x80000001):
            with self.assertRaises(ValueError):
                R["apply"](f,w,"change")

    def test_cap_boundary(self):
        x=R["charge"](2)
        self.assertEqual(x["headroom"],23756800)
        self.assertTrue(R["charge"](2,x["headroom"])["fits"])
        self.assertFalse(R["charge"](2,x["headroom"]+1)["fits"])
        self.assertFalse(R["charge"](3)["fits"] or x["transient_proven"])


if __name__=="__main__":
    unittest.main()
