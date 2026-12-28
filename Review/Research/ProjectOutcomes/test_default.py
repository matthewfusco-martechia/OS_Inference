"""Check guard parsing and the minimum Swift equivalences, independent of a checkout."""
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).resolve().with_name("default_route.py")))
N = D["normalize"]


class Default(unittest.TestCase):
    def test_nested(self):
        raw = b"""line
#if OS_PROJECT_COMBINED
test
#if OS_PROJECT_LIVE
test live
#else
test ordinary combined
#endif
#else
default
#endif
end
"""
        self.assertEqual(N("x",raw),("line\ndefault\nend\n",[]))

    def test_disabled_warm(self):
        raw = b"#ifndef OS_PROJECT_WARM\nordinary\n#else\nwarm\n#endif\n"
        self.assertEqual(N("x",raw)[0],"ordinary\n")
        self.assertEqual(N("x",b"#ifdef OS_PROJECT_DYNAMIC\n"+raw+b"#endif\n")[0],"")
        self.assertEqual(N("x",b"#ifdef OS_PROJECT_WARM\nother\n#else\n"+raw+b"#endif\n")[0],"ordinary\n")
        for bad in (raw+b"OS_PROJECT_WARM",raw.replace(b"warm",b"#else"),b"#ifdef OS_PROJECT_WARM\n#if NEW\n"):
            with self.assertRaises(ValueError):
                N("x",bad)

    def test_disabled_service(self):
        raw = b"#if OS_PROJECT_SERVICE\neval(together)\n#else\neval(first)\neval(cache)\n#endif\n"
        self.assertEqual(N("x",raw)[0],"eval(first)\neval(cache)\n")
        self.assertEqual(N("x",b"#if OS_PROJECT_WARM\n"+raw+b"#endif\n")[0],"")
        for bad in (raw+b"OS_PROJECT_SERVICE",raw.replace(b"together",b"together)\n#if OS_UNKNOWN\n(")):
            with self.assertRaises(ValueError):
                N("x",bad)

    def test_veto_guard(self):
        header = (b"#pragma once\n\n#ifdef OS_PROJECT_VETO\n"
                  b"#if !defined(OS_PROJECT_WARM) || !defined(OS_PROJECT_DYNAMIC)\n"
                  b"#error OS_PROJECT_VETO requires the private warmed dynamic decoder\n#endif\n"
                  b"class Guard {};\n#endif\n")
        name=D["VETO_HEADER"]
        self.assertEqual(N(name,header)[0],"#pragma once\n")
        for bad in (header.replace(b"#ifdef",b"#ifndef"),header.replace(b"#error",b"#include"),
                    header.replace(b"OS_PROJECT_DYNAMIC",b"OTHER"),header+b"OS_PROJECT_VETO\n"):
            with self.assertRaises(ValueError):
                N(name,bad)
        self.assertNotEqual(N(name,header+b"f();\n")[0],"#pragma once\n")

    def test_reject(self):
        for raw in (b"#if OS_PROJECT_COMBINED\n",b"#if OS_PROJECT_COMBINED\n#else\n#else\n#endif\n",
                    b"#if OS_PROJECT_LIVE && OTHER\n#endif\n",
                    b"#if OS_PROJECT_COMBINED\n#if OTHER\n#endif\n#endif\n",b"OS_PROJECT_LIVE",
                    b"#if OS_PROJECT_COMBINED\n#elif NOTLIVE\n#endif\n"):
            with self.assertRaises(ValueError):
                N("x",raw)

    def test_equivalent_bindings(self):
        before = b"""serviceChat: ((Int) -> ProjectChat?)?, paused: UInt64 = 0,
UInt32(tail.capacity), first, UInt32(limit),
        guard osc_project_budget(&input, &budget) else {
"""
        after = b"""private typealias ProjectService = (Int) -> ProjectChat?
serviceChat: ProjectService?, paused: UInt64 = 0,
        let nativeLimit = limit
UInt32(tail.capacity), first, UInt32(nativeLimit),
        let accepted = osc_project_budget(&input, &budget)
        guard accepted else {
"""
        r = D["READER"]
        self.assertEqual(N(r,before)[0],N(r,after)[0])
        self.assertEqual(len(N(r,after)[1]),5)
        with self.assertRaises(ValueError):
            N(r,after.replace(b"= limit",b"= 64"))
        self.assertNotEqual(N(r,before)[0],N(r,after.replace(b"guard accepted",b"guard !accepted"))[0])
        self.assertNotEqual(N("x",before)[0],N("x",after)[0])

    def test_visibility(self):
        self.assertNotEqual(N("x",b"a()\n"),N("x",b"a()\nb()\n"))
        self.assertNotEqual(N("x",b"a()\n"),N("x",b" a()\n"))
        self.assertEqual(N("x",b"a()\n"),N("x",b"\na()\n\n"))


if __name__=="__main__":
    unittest.main()
