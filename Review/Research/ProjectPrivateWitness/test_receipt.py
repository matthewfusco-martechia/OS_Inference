"""Portable synthetic wire tests. Only receipt.py and stdlib are used."""
from copy import deepcopy
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

W=SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("receipt.py"))))
H={
    "g64":("bab911a783862dac3f679f489621621af6f1f9d891aa933ba00ba353f3d59464",
           "6e6f33914fd746150b772f5d6abffc5057d003553aeb770d1f454253d71d5926"),
    "k32":("f2675689960ca880f58d900987f5326900132511242227fb5b3a70ea9552a759",
           "54ac4b8ec1e227523536c6be1825ae2907bb2332acc3be210a41504bf203a244"),
}


def fixture(key):
    layout,order,mode=key
    original,changed=H[layout]
    first=order=="mlx_first"
    bad=mode=="mutate"
    unit=46080 if layout=="g64" else 48640
    public=30720*unit
    charged=public+2560*unit
    attached=512*unit
    original_bytes=166*unit
    before=charged+attached+(32768+2560)*unit
    after=before-public
    def data(label,h):
        return f"audit {label} {original_bytes} {h} {h}"
    observe=f"bridge 3 {charged} 0 {2560*unit} {before} 1 {attached}"
    take=f"bridge 4 {charged} {public} {2560*unit} {after} 0 {attached}"
    held=f"bridge 4 {charged} 0 {2560*unit} {after} 0 {attached}"
    lines=[f"alias 240 {30660*unit} {public}",f"publish 2 160 7 166 512 {attached}",
           data("committed",original),"abort 600 2044 30660 30720","cancel 1 2 0 1 0 1",
           data("cancelled",original),"record 1 0 240 0 240 0 0 0 0",observe,"stale 1"]
    if first:
        lines+=["record 1 1 0 240 240 0 0 0 0",observe,f"blit 240 {public}"]
    else:
        lines+=[f"blit 240 {public}","record 1 0 240 0 0 240 0 0 0",observe]
    lines+=["record 3 1 0 240 0 240 1 1 0",observe,take,"duplicate 1",
            "record 4 1 0 240 0 240 1 1 1",held,data("before_ack",changed if bad else original)]
    if bad:
        lines+=[f"veto 1 0 {charged+attached}","private 0 0 5","private 0 239 5","private 0 240 5",
                "private 239 240 5","private 240 240 5","private 240 240 5",
                f"terminal 240 240 240 1 {charged+attached} 0"]
    else:
        lines+=["bridge 1 0 0 0 0 0 0",data("settled",original),f"detach 2 1 {attached}",
                "private 0 0 1"]
        if first:
            lines+=["private 239 0 1","private 240 0 1","private 240 239 1"]
        else:
            lines+=["private 0 239 1","private 0 240 2","private 239 240 2"]
        lines+=["private 240 240 3","private 240 240 4",f"terminal 240 240 240 0 {attached} 0"]
    lines+=["loss 0 0 0"]
    wire=("\n".join(lines)+"\nmemory 1800000000 1750000000 1500000000\n").encode()
    return wire


def rows():
    out=[]
    for key in W.CASES:
        lines,memory=W.parse_stdout(*key,fixture(key),1888000000)
        out.append(dict(layout=key[0],order=key[1],mode=key[2],lines=lines,memory=memory))
    return out


class Check(unittest.TestCase):
    def test_exact_shape(self):
        self.assertEqual(W.CASES,(("g64","mlx_first","retain"),("g64","metal_first","retain"),
                                  ("k32","mlx_first","retain"),("k32","metal_first","retain"),
                                  ("g64","metal_first","mutate"),("k32","metal_first","mutate")))
        result=W.verify(rows())
        self.assertEqual((result["retained_detaches"],result["mutation_vetoes"]),(4,2))
        self.assertEqual(result["data_owners_expired"],1440)
        self.assertEqual(result["grant_bytes"],0)
        self.assertFalse(any(result[k] for k in ("allocator_release_proven","model","live_authority",
                                                 "release_qualified","timing_eligible")))

    def test_active_bytes(self):
        for profile,(clean,bad) in H.items():
            self.assertEqual(W.digest(profile),clean)
            self.assertEqual(W.digest(profile,True),bad)

    def test_order_missing_extra_repeated_substitution(self):
        r=rows()
        for wrong in (r[:-1],r[1:],r+r[:1],r[::-1],r[:4]+r[2:4],r[:3]+r[4:]+r[3:4]):
            with self.assertRaises(ValueError):
                W.verify(wrong)

    def test_corruption_each_event(self):
        r=rows()
        for row in r:
            for i,line in enumerate(row["lines"]):
                row["lines"][i]=line[:-1]+("1" if line[-1]!="1" else "0")
                with self.assertRaises(ValueError):
                    W.verify(r)
                row["lines"][i]=line

    def test_reject_swapped_or_missing_mutation(self):
        for index in (4,5):
            r=rows()
            row=r[index]
            c,m=H[row["layout"]]
            row["lines"]=[x.replace(m,c) for x in row["lines"]]
            with self.assertRaises(ValueError):
                W.verify(r)
            r=rows()
            r[index]["lines"]=r[1+(index-4)*2]["lines"]
            with self.assertRaises(ValueError):
                W.verify(r)

    def test_early_private_credit_and_wrong_alias(self):
        for i in range(6):
            for j in (-2,-3,-4):
                r=rows()
                parts=r[i]["lines"][j].split()
                parts[-1 if j==-2 else 1]="1"
                r[i]["lines"][j]=" ".join(parts)
                with self.assertRaises(ValueError):
                    W.verify(r)

    def test_refuse_skipped_callbacks_and_timestamps(self):
        key=W.CASES[0]
        raw=fixture(key)
        for data in (raw[:-1],raw+b"ok\n",raw.replace(b"\n",b"\r\n"),b"extra\n"+raw,
                     raw.replace(b"private 239 0 1\n",b""),raw.replace(b"stale 1",b"stale 1\nstale 1"),
                     raw.replace(b"abort ",b"abort 0 "),raw.replace(b"memory ",b"memory 0"),
                     raw.replace(b"memory ",b"memory -"),raw.replace(b"memory ",b"memory\t")):
            with self.assertRaises(ValueError):
                W.parse_stdout(*key,data,1800000000)
        with self.assertRaises(ValueError):
            W.expected("g64","mlx_first","mutate")

    def test_shape_and_memory(self):
        reference=rows()
        for field in W.MEMORY:
            for value in (True,0,-1,4<<30,None,1.5,"128"):
                r=deepcopy(reference)
                r[2]["memory"][field]=value
                with self.assertRaises(ValueError):
                    W.verify(r)
        for target in ("memory",None):
            r=rows()
            (r[0] if target is None else r[0][target])["extra"]=0
            with self.assertRaises(ValueError):
                W.verify(r)
        r=rows()
        r[1]["memory"]["metal_max_observed"]=(15<<20)-1
        with self.assertRaises(ValueError):
            W.verify(r)
        self.assertLess(W.verify(reference)["max_observed_bytes"]["task_footprint_peak"],W.CAP)


if __name__=="__main__":
    unittest.main()
