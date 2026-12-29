"""Dry source checks and synthetic accounting attacks. No native execution."""
from pathlib import Path
import runpy
import unittest

e=runpy.run_path(str(Path(__file__).resolve().with_name("examples.py")))
stage=e["stage"]
sample=e["example"]
exercise=e["exercise"]
charge=e["charge"]
CROSS=e["CROSS"]


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent=stage["render"]()
        cls.new=stage["render"](observe=True)
        cls.swift=cls.new[stage["READER"]]
        cls.old=cls.parent[stage["READER"]]

    def ordered(self,text,*parts):
        start=0
        for p in parts:
            start=text.index(p,start)+len(p)

    def test_disabled_and_pinned(self):
        self.assertEqual(stage["inventory"](self.parent),stage["ORIGINAL"])
        self.assertEqual(stage["inventory"](self.new),"cac5c42de7041a82138a69c8513338eb87eb26194abaec10cdd65d630abd59b4")
        self.assertEqual({k for k in self.new if self.new[k]!=self.parent[k]},
                         {stage["READER"],stage["HEADER"]})
        self.assertNotIn("ResumeSource",self.old)
        self.assertIn("if case ProjectAccessError.deferForMemory = error { return }",self.old)
        altered=dict(self.parent)
        altered[stage["READER"]]=self.old.replace("owner.utf8","owner.changed")
        with self.assertRaises(ValueError): stage["overlay"](altered)
        with self.assertRaises(ValueError): stage["render"](observe=1)
        self.assertIn("guard let source = trusted as? any ResumeSource",self.swift)
        self.assertIn("guard !journal.claimed",self.swift)
        self.assertNotIn("ProcessInfo.processInfo",self.swift)

    def test_actual_borrow_and_handoff(self):
        s=self.swift[self.swift.index("        func boundary(_ completed:"):]
        s=s[:s.index("        func layerBoundary")]
        self.ordered(s,"guard let chat","owner.utf8.elementsEqual","completed == 18396",
                     "osc_project_admit_chat","MLX.Stream.gpu.synchronize()","borrower.evaluated",
                     "let root = try ChatOwners","let loan = PausedA","try autoreleasepool",
                     "try generateLocked(chat.prompt","reuse: false","paused: reserved",
                     "pausedA: loan","reply(.success","catch is CancellationError","reply(.failure",
                     "try checkpoint()","ledger === project","try root.verify(current, paused: true)",
                     "admit(OSC_KV_RUN","shared: matched","candidate: 0, paused: 0, pitch: pitch",
                     "point: .resume, loan: loan","try checkpoint()","throw ProbeStop.quoted",
                     "if probe.delivered == 0","throw error")
        self.assertEqual(s.count("chat.completion("),1)
        for x in ("requireTurn(","reset(","clearCache(","branches.removeAll","deferForMemory = error"):
            self.assertNotIn(x,s)
        for x in ("osc_generate_project(","gpu.synchronize()","Memory.clearCache()","requireTurn("):
            self.assertEqual(self.swift.count(x),self.old.count(x))

    def test_never_reaches_a_publication(self):
        self.ordered(self.swift,"guard probe.terminal == nil, probe.restored",
                     "guard agent == 0, serviceChat != nil","try generateLocked(prompt",
                     "probe.stop(error)","try boundary(range.upperBound, tail)",
                     "guard agent == 2 else { throw ProbeStop.unexpected }","model.nextTokenLogits",
                     "self.probe.callbackCount += 1","osc_generate_project","if let stopped",
                     "guard agent == 2, generated.count == 256","try branch.digest",
                     "try checkpoint()","branches[agent] = branch")
        self.assertIn("guard terminal == nil else { return }",self.swift)

    def test_comparison_and_failure_journal(self):
        self.ordered(self.swift,"probe.observed.append(actual)","pa.roots.verify","ticket.roots.verify",
                     "source.newTerms","source.recheck","edited.otherOutstandingKV() == q.other_kv",
                     "task_info(","live.observed = actual","withUnsafeBufferPointer",
                     "return osc_compare_edited_shadow","try probe.compare","source.recheck",
                     "uptimeNanoseconds < terms.expires")
        self.ordered(self.swift,"let admitted = osc_project_budget","try observe(point","guard admitted")
        self.ordered(self.swift,"samples.append(row)","key.ledger >","row.result.run == 0",
                     "terms.scratchFloor > 0","q.chat_reserve_bytes == editedBank(2560)",
                     "case fixed, other, outstanding","try carry(one(a,incoming), as: incoming)",
                     "ticketCommitted ? held : outstanding","c.kind == paused || c.kind == route",
                     "row.footprint <= available","ProbeStop.deficitKV","ProbeStop.deficitTotal")


class Replay(unittest.TestCase):
    def bad(self,mutate,case="retained"):
        spec,rows,journal=sample(case)
        mutate(rows,journal)
        with self.assertRaises(ValueError):
            exercise(spec,rows,journal)

    def test_retained_and_no_credit_for_unpublished(self):
        one=exercise(*sample())
        other=exercise(*sample("child-cancel"))
        self.assertEqual(one["total_bytes"],other["total_bytes"])
        self.assertEqual(one["total_bytes"],[11093409792,11933057024,12128616448,12162170880])
        self.assertEqual((one["ticket_committed"],other["ticket_committed"]),(True,False))
        self.assertEqual((one["callbacks"],other["callbacks"]),(256,4))
        self.assertEqual(one["release_credit"],0)
        self.assertFalse(one["resumed"] or other["run"])

    def test_preclaim_and_postcommit_stops(self):
        denied=exercise(*sample("denied"))
        self.assertEqual((denied["terminal"],denied["callbacks"]),("denied",0))
        for case in ("a-cancel","stale"):
            row=exercise(*sample(case))
            self.assertTrue(row["ticket_committed"])
            self.assertEqual(len(row["total_bytes"]),3)
            self.assertFalse(row["run"])

    def test_one_byte_deficit_after_both_earlier_checks(self):
        for case in ("retained","child-cancel"):
            low=exercise(*sample(case,CROSS-1))
            high=exercise(*sample(case,CROSS))
            self.assertEqual((low["terminal"],high["terminal"]),("quoted","deficitTotal"))
            self.assertEqual(low["total_bytes"][-1],(12<<30)-1)
            self.assertEqual(high["total_bytes"][-1],12<<30)
            self.assertEqual(low["total_bytes"][:-1],high["total_bytes"][:-1])
            self.assertFalse(low["run"] or high["run"])

    def test_ledger_and_timing(self):
        self.bad(lambda r,j:r[3]["live"]["key"].update(request=9))
        self.bad(lambda r,j:r[3]["bounds"]["key"].update(lease=9))
        self.bad(lambda r,j:r[3]["bounds"].update(issuedNs=j["completion"]))
        self.bad(lambda r,j:r[3]["bounds"].update(expiresNs=r[3]["live"]["nowNs"]))
        self.bad(lambda r,j:r[3]["live"]["key"].update(ledger=503))
        self.bad(lambda r,j:r[3].update(highWaterBytes=12<<30))
        self.bad(lambda r,j:r[3].update(footprintBytes=r[3]["highWaterBytes"]+1))
        self.bad(lambda r,j:j.update(ended=1299))
        self.bad(lambda r,j:r.pop(2))

    def test_no_double_charge_or_release(self):
        self.bad(lambda r,j:r[3]["live"]["input"].update(in_flight_bytes=806092800))
        self.bad(lambda r,j:r[3]["bounds"]["input"].update(other_kv=0))
        self.bad(lambda r,j:charge(r[3],"incoming").update(id=99))
        self.bad(lambda r,j:charge(r[2],"flight").update(id=98))
        self.bad(lambda r,j:charge(r[3],"future_kv").update(id=23))
        self.bad(lambda r,j:charge(r[3],"foreground").update(bytes=1))
        self.bad(lambda r,j:charge(r[3],"private").update(bytes=1))
        self.bad(lambda r,j:charge(r[3],"other_kv").update(bytes=0),"child-cancel")
        self.bad(lambda r,j:r[3]["bounds"]["charges"].pop(),"child-cancel")
        self.bad(lambda r,j:r[3]["bounds"]["charges"].pop(-2))
        self.bad(lambda r,j:r[3]["owners"]["a"]["planes"][0].__setitem__(0,9999))
        self.bad(lambda r,j:r[3]["owners"]["chat"].update(active=2304))
        self.bad(lambda r,j:r[3]["owners"].pop("chat"))

    def test_no_implicit_completion(self):
        self.bad(lambda r,j:j.update(ticketCommitted=True),"child-cancel")
        self.bad(lambda r,j:j.update(callbackCount=4))
        self.bad(lambda r,j:j.update(childCancelled=False),"child-cancel")
        self.bad(lambda r,j:j.update(delivered=2))
        self.bad(lambda r,j:j.update(aCommitted=True))
        self.bad(lambda r,j:j.update(terminal="quoted"),"a-cancel")
        self.bad(lambda r,j:r.append(r[-1]))


if __name__=="__main__":
    unittest.main()
