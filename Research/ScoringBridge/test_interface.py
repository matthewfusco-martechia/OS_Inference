"""Only static source/fixture checks. No compiler, interpreter framework or model."""
from hashlib import sha256
from pathlib import Path
import re
import unittest

HERE=Path(__file__).resolve().parent
C,H,S=( (HERE/name).read_text() for name in ("Bridge.c","Bridge.h","Bridge.swift.in") )


def pinned(path,pin):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("source")
    return raw


def layout(c,s):
    names=[]
    for k in ("numbers","digests"):
        raw=c.split("const "+k+"[",1)[1].split("};",1)[0]
        names+=re.findall(r'"(\w+)"',raw)
    actual=[]
    for k in ("integers","pins"):
        raw=s.split("let "+k+" = [",1)[1].split("]",1)[0]
        actual+=re.findall(r"x\.(\w+)",raw)
    if actual!=names or len(names)!=20 or len(set(names))!=20:
        raise ValueError("ABI order")
    return names+["ids","session","role","project"]


class Static(unittest.TestCase):
    def test_pinned_layout(self):
        rendered=pinned(HERE/"Interface.swift.in","0c8965d87f164623a4f82114e2cf1c8f7e0c1be67e1464bc9907c83db50b5629")
        for name,pin in {"Bridge.h":"5488c95f696e19e8cb398c89b73ee33c9e2ff5d5b80d56af0869a2bd74444ba5","Bridge.c":"99f3284212ed4e1bf1014c87685dce33a049be6539865070386a142689dfca06","Bridge.swift.in":"f070d554767ccd5524cd64a6caeb7b1f6a2f8c12df7584e7a5dfe13b5d44ed38","cancel.swift.in":"ca7dddff1f8bc15050122c0626e2daf595dad36dad5a2755745209675944d83f","close.swift.in":"a53054727aedd6888a9f3dc8932a1482f07f98733bc6ef52eef812f460f812a2"}.items():
            pinned(HERE/name,pin)
        decl=rendered.decode().split("private struct OrchardBScoreInput {")[1].split("}")[0]
        names=[v.strip() for line in re.findall(r"let (.*?):",decl) for v in line.split(",")]
        swift=re.findall(r"(\w+): ",S.split("let dummy = OrchardBScoreInput(")[1].split("try call(dummy")[0])
        self.assertEqual(names,[k for k in swift if k not in ("repeating","count")])
        self.assertCountEqual(names,layout(C,S))
        self.assertEqual(len(names),24)
        self.assertRaises(ValueError,layout,C,S.replace("x.reused, x.prefixUsed","x.prefixUsed, x.reused"))

    def test_identity(self):
        root=re.search(r'#define SDK269 "(.*?)"',C)[1]
        pin=re.search(r'#define FRAME_SHA "(.*?)"',C)[1]
        self.assertEqual(root,"/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework/Versions/3.9")
        self.assertEqual(pin,"caae3ded5fe6331598285f1b3a32922d12db9004a72b59bfaacd6087ff01457d")
        self.assertEqual(len(pin),64)
        for k in ("_dyld_get_image_header(0)","_NSGetExecutablePath","dladdr","O_NOFOLLOW",
                  "c.module_search_paths_set=1","SET269(executable,product.path)","!pthread_main_np()",
                  "PyConfig_InitIsolatedConfig","PyPreConfig_InitIsolatedConfig","!trusted_seal(&product)"):
            self.assertIn(k,C)
        self.assertIn("(void)seal; return 0;",C)
        self.assertNotIn("python3.9/bin",C)
        self.assertNotIn("bin/python3.9",C)

    def test_lifetime(self):
        for word in ("PyRun","PyImport_","Py_Finalize","PyErr_Print","PyErr_Display",
                     "PyEval_Eval","Py_CompileString","dlopen(","getenv(","dlsym("):
            self.assertNotIn(word,C)
        self.assertEqual(C.count("PyGILState_Ensure()"),2)
        self.assertEqual(C.count("PyGILState_Release(gil)"),2)
        held=C.split("PyGILState_Ensure();")[1].split("PyGILState_Release(gil)")[0]
        self.assertNotIn("return",held)
        self.assertIn("PyErr_Clear()",held)
        self.assertIn("PyEval_SaveThread()",C)
        self.assertIn("!move269(SCORING,fixture ? FIXTURE_DONE : SCORED)",C)
        self.assertIn("!candidate_type || !scorer || !record",C)
        self.assertIn("answer==Py_True",C)
        self.assertNotIn("PyObject",H)
        self.assertEqual(H.count("LOCAL269 int32_t"),6)
        self.assertNotIn("await ",S)
        self.assertNotIn("@main",S)

    def test_fixture(self):
        expected=[1,1,6144,6144,2048,28,8219,8219*46080,8219,2048,
                  6144,6144*46080,2075,2075*46080,2075*46080,8704*46080]
        raw=C.split("const uint64_t expected[]={")[1].split("};")[0].replace("ULL","")
        def value(x):
            a,_,b=x.strip().partition("*")
            return int(a)*int(b or "1")
        self.assertEqual([value(k) for k in raw.split(",")],expected)
        self.assertEqual(expected[15]+2560*46080,519045120)
        self.assertIn("nv!=16 || nd!=256 || count!=28",C)
        self.assertIn("fixture ? 2 : 1",C)
        self.assertIn("status == (fixture ? 2 : 1)",S)
        self.assertIn("let bytes = pins.flatMap",S)
        self.assertIn("x.ids.count == 28",S)
        self.assertIn("count: 27) + [151645]",S)


if __name__=="__main__":unittest.main()
