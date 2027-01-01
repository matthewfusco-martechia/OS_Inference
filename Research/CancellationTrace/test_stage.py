from pathlib import Path
import re
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage as s


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=s.materials()
        cls.c=cls.files["Bridge.c"].decode()
        cls.swift=cls.files["Probe.swift"].decode()

    def test_seal(self):
        self.assertEqual(s.verify(self.files),dict(sha256="ea6a7797978e12a9177d77a13d1512af57a7c95dd9ac1297bf8e9c19bc104db0",
                         launch=False,authority=False,runtime_verified=False))
        for k in self.files:
            self.assertRaises(ValueError,s.verify,dict(self.files,**{k:self.files[k]+b" "}))
        self.assertRaises(ValueError,s.verify,dict(self.files,extra=b""))
        self.assertIn("(void)seal; return 0;",self.c)
        self.assertIn("#error",self.swift)

    def test_reversal(self):
        body=self.files["Bridge.c"]
        tail=s.read("Probe.c.in")
        self.assertTrue(body.startswith(s.GUARD) and body.endswith(tail))
        old=body[len(s.GUARD):-len(tail)].replace(s.AFTER,s.BEFORE)
        self.assertEqual(s.hashes({"Bridge.c":old,"Bridge.h":self.files["Bridge.h"]}),s.PAIR)

    def test_fixed_transport(self):
        self.assertEqual(self.swift.count("orchard284_trace()"),1)
        self.assertIn("withUnsafeCurrentTask",self.swift)
        self.assertIn("trace == 284 && Task.isCancelled",self.swift)
        self.assertIn("onCancel: {\n            orchard284_cancel()",self.swift)
        for text in ("PyRun","PyImport","Py_Compile","PyEval_Eval","tokenizers","OrchardHost",
                     "ProjectReader","CommandLine","stdin","Py_Finalize","dlopen","pthread_create"):
            self.assertNotIn(text,self.swift+self.c)
        api=self.files["Probe.h"].decode()
        self.assertEqual(len(re.findall(r'\(void\);',api)),5)
        self.assertNotIn("orchard269_score",api)
        self.assertNotIn("orchard280_commit",api)
        def values(key):
            body=self.c.split("uint64_t "+key+"[]={",1)[1].split("}",1)[0]
            return body.replace("ULL","").replace(" ","").replace("\n","").split(",")
        self.assertEqual(values("expected"),values("values"))
        self.assertEqual(len(values("values")),16)

    def test_denial_order(self):
        callback=self.c.split("static PyObject *dummy284",1)[1].split("static PyMethodDef",1)[0]
        steps=["fixture_only(","atomic_store(&in_method,1)","orchard284_cancel_here();",
               "atomic_store(&in_method,0)","Py_RETURN_TRUE"]
        order=[callback.index(k) for k in steps]
        self.assertEqual(order,sorted(order))
        self.assertIn("refused_drain==-1",self.c)
        self.assertIn("atomic_load(&late_attempts)==1",self.c)
        self.assertIn("drain==0 && repeat==0 && commit==0",self.c)
        self.assertIn("atomic_load(&freed_module)==1 && atomic_load(&freed_record)==1",self.c)
        self.assertIn("!scorer && !record && !candidate_type ? 284 : 0",self.c)

    def test_untrusted_exit_shape(self):
        row=dict(attempts=1,worker_exit=0,outer_exit=0,reaped=True,contained=True,
                 stdout=b"",stderr=b"",elapsed_ns=1)
        self.assertFalse(s.outcome(**row)["qualification"])
        for k,v in dict(attempts=2,worker_exit=2,outer_exit=False,reaped=1,contained=False,
                        stdout=b"1",stderr=b"error",elapsed_ns=5000000001).items():
            self.assertRaises(ValueError,s.outcome,**dict(row,**{k:v}))
        self.assertRaises(ValueError,s.outcome,**dict(row,worker_exit=3))


if __name__=="__main__":unittest.main()
