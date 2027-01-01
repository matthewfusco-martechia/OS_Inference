"""Only inspect synthetic source projections."""
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name("adapter.py")))
paths = ("/synthetic"+m["APP"],"/synthetic"+m["SEAL"])
old = m["pinned"]("startup293",m["PIN"])
original = old["materials"](*(p.replace("/lab301/","/lab295/") for p in paths))
rebased = {k:v.replace(b"/lab295/",b"/lab301/") for k,v in original.items()}
files = m["materials"](*paths)
c = files["Bridge.c"].decode()


class Static(unittest.TestCase):
    def test_inverse(self):
        self.assertEqual(m["transform"](files,True),rebased)
        self.assertEqual(m["transform"](rebased),files)
        self.assertEqual(files["Bridge.h"],original["Bridge.h"])
        self.assertEqual(m["verify"](files,*paths)["sha256"],
                         "67f5857c1346c63eb93dbb4ee897da9a2512ab561da66aa721d8d78d20fdc46e")

    def test_scope(self):
        a,b = paths
        for x,y,e in ((a,b,("LANG=C",)),(a,b,[]),(a,b+"x",()),(a+"x",b,()),
                      (a.replace("301","295"),b.replace("301","295"),()),(a,"/other"+b,())):
            with self.assertRaises(ValueError):
                m["materials"](x,y,e)
        for key in files:
            with self.assertRaises(ValueError):
                m["verify"]({**files,key:files[key]+b" "},*paths)
        for key,old_text,new in m["edits"]():
            with self.assertRaises(ValueError):
                m["transform"]({**files,key:files[key].replace(new.encode(),b"")},True)

    def test_presence_and_entry(self):
        hook = m["HOOK"]
        self.assertEqual(hook.count("env[0]"),1)
        self.assertEqual(hook.count("_NSGetEnviron()"),1)
        for s in ("getenv(", "strlen(", "printf(", "setenv(", "env[1]", "env[0][", "while (", "for ("):
            self.assertNotIn(s,hook)
        self.assertIn("return !atomic_load(&first293) && empty299(217);",hook)
        self.assertIn("static const char *const env287[]={NULL};",c)
        self.assertIn("OK293(atomic_load(&phase299),!env[i])",c)
        self.assertIn(b"static func main() async {\n        guard orchard299_swift_entry() == 1, orchard269_start() == 1 else",files["Probe.swift"])
        self.assertEqual(files["Probe.swift"].split(b"else {")[1],original["Probe.swift"].split(b"else {")[1])

    def test_order_and_cleanup(self):
        pos = c.index("static int32_t start_locked280")
        for step in ("!trusted_seal(&product)", "!isolated()", "!sealed287(&product)",
                     "empty299(220)", "Py_PreInitialize(&pre)", "empty299(221)",
                     "PyConfig_InitIsolatedConfig", "if (!empty299(222)) goto fail;",
                     "CHECK269(214,Py_InitializeFromConfig(&c));", "int post299=empty299(223);",
                     "PyConfig_Clear(&c);", "interpreter_ready=1", "runtime(product.path)",
                     "PyErr_Clear()", "PyEval_SaveThread()", "atomic_store(&phase299,224);",
                     "!post299 || !ok || !sealed287(&product)", "move269(STARTING,READY)",
                     "atomic_store(&phase299,24);", "return 1;", "fail:", "PyConfig_Clear(&c);"):
            pos=c.index(step,pos)+len(step)
        marker=b"static const char *const numbers"
        self.assertEqual(files["Bridge.c"].split(marker)[1],original["Bridge.c"].split(marker)[1])

    def test_codes(self):
        codes=m["statuses"]()
        self.assertEqual({n:v for n,v in codes.items() if n<=214},old["statuses"]())
        self.assertEqual(set(codes)-set(old["statuses"]()),set(range(215,225)))
        self.assertIn("n>=4 && n<=224 ? n : 2",c)
        self.assertIn("atomic_compare_exchange_strong(&first293,&empty,n)",c)

if __name__=="__main__":
    unittest.main()
