import json
import runpy
import re
import unittest
from pathlib import Path

m = runpy.run_path(str(Path(__file__).with_name("classify.py")))
app = "/test two"+m["SUFFIX"]
seal = "/test two/lab295/trial/anchor/approved"
base = m["upstream"](app,seal,())
files = m["materials"](app,seal)
body = files["Bridge.c"].decode()
codes = m["statuses"]()


class Static(unittest.TestCase):
    def test_independent_inverse(self):
        # Strip the wrappers mechanically without using the generator's edit records.
        text=body.replace(m["HOOK"],"")
        pattern=re.compile(r"(?:BAD|OK)293\(")
        while True:
            w=pattern.search(text)
            if not w:
                break
            depth=1
            sep=None
            for j in range(w.end(),len(text)):
                ch=text[j]
                if ch=="(": depth+=1
                elif ch==")": depth-=1
                elif ch=="," and depth==1:
                    self.assertIsNone(sep)
                    sep=j
                if not depth: break
            self.assertEqual(depth,0)
            expr=text[sep+1:j]
            self.assertIsNone(pattern.search(expr))
            text=text[:w.start()]+expr+text[j+1:]
        text=text.replace("int fd,const char *name,int delta","int fd,const char *name")
        text=text.replace("only287(parent,name,expected ? 40 : 0)","only287(parent,name)")
        text=re.sub(r'((?:SET|CHECK)269\()(?:n|2[01]\d),',r'\1',text)
        self.assertEqual(text.encode(),base["Bridge.c"])
        self.assertEqual(files["Bridge.h"],base["Bridge.h"])
        self.assertEqual(files["Probe.h"].replace(b"int32_t orchard293_reason(void);\n",b""),base["Probe.h"])
        self.assertEqual(files["Probe.swift"].replace(b"exit(orchard293_reason())",b"exit(2)"),base["Probe.swift"])

    def test_denial(self):
        self.assertTrue(body.endswith(base["Bridge.c"].decode().split("/* Static synthetic bindings.")[1]))
        self.assertIn("atomic_compare_exchange_strong(&first293,&empty,n)",body)
        self.assertIn(b"exit(valid ? 0 : 3)",files["Probe.swift"])
        self.assertEqual(body.count("orchard293_reason(void)"),2)
        self.assertIn("static const char *const env287[]={NULL};",body)
        self.assertNotIn("printf(",body)

    def test_map(self):
        selectors=set(map(int,re.findall(r'(?:BAD293|OK293|CHECK269|SET269)\((\d+)',body)))
        for lo,hi,delta in ((25,58,40),(130,153,24)):
            self.assertTrue(set(range(lo,hi+1))<=selectors)
            selectors.update(range(lo+delta,hi+delta+1))
        for lo,size in ((106,4),(192,5),(197,5)):
            self.assertIn(str(lo)+"+(int)i",body)
            selectors.update(range(lo,lo+size))
        self.assertEqual(selectors|{0,2,3},set(codes))
        self.assertEqual(len(codes),204)
        self.assertEqual(Path(__file__).with_name("statuses.json").read_text(),json.dumps(codes,indent=2)+"\n")
        for n,label in ((24,"nonempty environment"),(39,"program directory mode"),
                        (85,"seal file mode"),(141,"framework initial identity"),
                        (148,"framework final descriptor identity"),(176,"app digest"),
                        (201,"wrong no_user_site"),(214,"configure initialize")):
            self.assertEqual(codes[n],label)
        self.assertEqual(len(set(codes.values())),len(codes))

    def test_restrictions(self):
        for a,b,e in ((app,seal,("PATH=/bin",)),(app,seal,[]),(app,seal+"2",()),
                      (app.replace("295","290"),seal.replace("295","290"),()),(app+"x",seal,())):
            with self.assertRaises(ValueError):
                m["materials"](a,b,e)
        for k in files:
            with self.assertRaises(ValueError):
                m["verify"]({**files,k:files[k]+b" "},app,seal)
        self.assertFalse(m["verify"](files,app,seal)["launch"])

if __name__=="__main__":
    unittest.main()
