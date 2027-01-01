"""Static linkage and deterministic interleavings only. No Swift, C or interpreter startup."""
import re
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


class Schedule:
    """Single operation trace. Cancellation is placed between explicit source boundaries."""
    def __init__(self,c):
        self.edges=set(re.findall(r"move269\(([A-Z_]+),([A-Z_]+)\)",c))
        self.phase="READY"
        self.inflight=False
        self.clears=0
        self.calls=0
        self.accepted=False

    def move(self,old,new):
        if (old,new) not in self.edges: raise ValueError('missing transition')
        if self.phase!=old:return False
        self.phase=new
        return True

    def revoke(self):
        if self.phase in ("COMMITTED","DRAINED_DENIED","DRAINED_FIXTURE","RETIRE_FAILED"):return False
        self.phase="DRAINED_DENIED" if self.phase=="DRAINED_SCORE" else "HELD"
        return True

    def enter(self):
        if self.inflight:
            self.revoke()
            return False
        self.inflight=True
        return True

    def begin(self):
        if not self.enter() or not self.move("READY","SCORING"): raise ValueError("start")

    def returned(self,ok=True,fixture=False):
        if not self.inflight: raise ValueError("not in flight")
        if ok and self.phase=="SCORING":
            self.phase="FIXTURE_DONE" if fixture else "SCORED"
        else:self.revoke()
        self.inflight=False

    def retire(self,cancel_during=False,error=False):
        if not self.enter():return -1
        prior=self.phase
        try:
            if prior in ("COMMITTED","DRAINED_FIXTURE","DRAINED_DENIED"):return 0
            if prior=="DRAINED_SCORE":
                self.revoke()
                return 0
            if prior not in ("HELD","READY","SCORED","FIXTURE_DONE"):return -1
            self.clears+=1
            if cancel_during:self.revoke()
            if error:
                self.phase="RETIRE_FAILED"
                return -1
            if self.move("SCORED","DRAINED_SCORE"):return 1
            if self.move("FIXTURE_DONE","DRAINED_FIXTURE"):return 2
            self.phase="DRAINED_DENIED"
            return 0
        finally:self.inflight=False

    def close(self,epoch=True,invoke=1,throws=False,late_cancel=False):
        if not epoch:
            self.revoke()
            return False
        won=False
        for _ in range(invoke):
            self.calls+=1
            won=self.calls==1 and self.move("DRAINED_SCORE","COMMITTED")
        if late_cancel:self.revoke()
        self.accepted=won and self.calls==1 and not throws and not late_cancel
        if not self.accepted:self.revoke()  # immediate close failure defer
        return self.accepted


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=(HERE/"Bridge.c").read_text()
        cls.swift="\n".join((HERE/n).read_text() for n in ("Bridge.swift.in","close.swift.in","cancel.swift.in"))

    def test_refuse_unscored_commit(self):
        m=Schedule(self.c)
        self.assertFalse(m.close())
        self.assertFalse(m.close())
        m=Schedule(self.c)
        m.begin()
        m.returned(ok=False)
        self.assertEqual(m.retire(),0)
        self.assertFalse(m.close())

    def test_source_gate(self):
        rev=self.c.split("int32_t orchard269_revoke(void) {")[1].split("static int32_t refused")[0]
        self.assertNotIn("Py",rev)
        self.assertNotIn("enter280",rev)
        self.assertIn("s == DRAINED_SCORE ? DRAINED_DENIED : HELD",rev)
        self.assertNotIn("s != SCORED",rev)
        for k in ("orchard269_start","run280","orchard280_retire","orchard280_commit"):
            body=self.c.split("int32_t "+k+"(")[1].split("\n}")[0]
            self.assertIn("!enter280()",body)
            self.assertIn("leave280()",body)
        retire=self.c.split("int32_t orchard280_retire(void) {")[1].split("\n}")[0]
        indices=[retire.index(t) for t in ("enter280()","PyGILState_Ensure()","Py_CLEAR(scorer)",
            "Py_CLEAR(record)","Py_CLEAR(candidate_type)","PyGILState_Release(gil)",
            "move269(SCORED,DRAINED_SCORE)","leave280()")]
        self.assertEqual(indices,sorted(indices))
        self.assertIn("guard drained == 0",self.swift)
        self.assertIn("defer { if !returned { _ = orchard269_revoke() } }",self.swift)
        self.assertIn("orchard280_retire() == 2",self.swift)
        self.assertIn("withTaskCancellationHandler",self.swift)
        self.assertIn("onCancel: {\n        _ = orchard269_revoke()",self.swift)
        seq=[self.swift.index(t) for t in ("try require(orchard280_retire() == 1)",
             "try host.closeOnce(grant, metrics) {","calls == 1 && orchard280_commit() == 1",
             "try require(calls == 1 && committed)")]
        self.assertEqual(seq,sorted(seq))

    def test_precommit_cancellation(self):
        for point in ("inflight","returned","cleanup","pending"):
            m=Schedule(self.c)
            m.begin()
            if point=="inflight":m.revoke()
            m.returned()
            if point=="returned":m.revoke()
            self.assertEqual(m.retire(cancel_during=point=="cleanup"),int(point=="pending"))
            if point=="pending":m.revoke()
            self.assertFalse(m.close())
            self.assertEqual(m.clears,1)

    def test_busy_retirement(self):
        m=Schedule(self.c)
        m.begin()
        self.assertEqual((m.retire(),m.clears),(-1,0))
        m.returned()
        self.assertEqual((m.retire(),m.retire(),m.clears),(0,0,1))
        self.assertFalse(m.close())

    def test_cleanup_failure(self):
        m=Schedule(self.c)
        m.begin()
        m.returned()
        self.assertEqual((m.retire(error=True),m.retire(),m.clears),(-1,-1,1))
        self.assertFalse(m.close())

    def test_authority_and_failure(self):
        for kw in (dict(epoch=False),dict(invoke=0),dict(invoke=2),dict(throws=True),dict(late_cancel=True)):
            m=Schedule(self.c)
            m.begin()
            m.returned()
            self.assertEqual(m.retire(),1)
            self.assertFalse(m.close(**kw))
            self.assertFalse(m.close())

    def test_fixture(self):
        for cancel in (False,True):
            m=Schedule(self.c)
            m.begin()
            m.returned(fixture=True)
            self.assertEqual(m.retire(cancel_during=cancel),0 if cancel else 2)
            self.assertFalse(m.close())

    def test_only_one_commit(self):
        m=Schedule(self.c)
        m.begin()
        m.returned()
        self.assertEqual(m.retire(),1)
        self.assertTrue(m.close())
        self.assertFalse(m.revoke())
        self.assertFalse(m.close())
        self.assertEqual((m.retire(),m.clears),(0,1))


if __name__=="__main__":unittest.main()
