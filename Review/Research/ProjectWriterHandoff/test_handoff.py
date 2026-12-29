"""No launch, build, gate calls or live files. Python fixtures and in-memory rendering only."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"verify.py"))
S=M["S"]
C,V=S["C"],S["V"]
encode,sha=S["encode"],S["digest"]


def mock_report():
    rows=[V["review"](0,C["mock"](0))]
    for i in range(1,10):
        rows.append(V["review"](i,C["mock"](i),rows[0]))
    return dict(pin="4"*64,stamp="5"*64,attempted=10,verified=10,complete=True,failures=[],pending=[],
                matched_control_ids=440,matched_replacement_ids=452,sampled_peak_bytes=10<<30,
                max_lifetime_bytes=3<<30,runs=rows,dispatch=False,release=False,timing_eligible=False,
                answer_quality_scored=False)


def parent():
    record=mock_report()
    return S["proof"](record,record["pin"],record["stamp"])


def mock(i):
    # Start from the two delivered 23-ID controls. B is released last.
    e=C["mock"](2)
    _,run,arm,order,fault=S["commands"]()[i]
    accepted=int(i<4)
    steps=1+int(i!=4)
    copy=i<2
    e.update(run=run,arm=arm,order=order,fault=fault,status="ok" if i<4 else "veto" if i==4 else "cancelled",
             commit_ns=[300,340][:steps],drain_ns=[310,350][:steps],pending_ns=330,audited_ns=360)
    e["counts"].update(submitted=steps,drained=steps,discarded=2-steps,revoked_mask=1-accepted,
                       single_staged=accepted,single_accepted=accepted,pending_at_handoff=2,
                       callbacks=46+accepted,wrapped=1200,returned=1200,unmapped=720 if copy else 480,
                       copied=240 if copy else 0,moved=0 if copy else 240)
    e["memory"].update(writer_bytes=(3 if copy else 2)*117964800,
                       required_bytes=1226833920 if copy else 1108869120,scratch_bytes=34652160)
    for b in e["branches"]:
        b["intermediate_sha256"]=b["preserved_sha256"]=b["active_sha256"]
    a,b=e["branches"]
    a["callback_ns"][-1]=320
    b["callback_ns"][-1]=380
    if accepted:
        a["ids"].append(24)
        a["callback_ns"].append(370)
        a.update(active_sha256="e"*64,active_tokens=8215)
    return e


class Gate(unittest.TestCase):
    def test_parent_rejections(self):
        for change in (lambda r:r.update(complete=False),lambda r:r.update(pending=[9]),
                       lambda r:r.update(failures=[{}]),lambda r:r.update(verified=9),
                       lambda r:r.update(matched_replacement_ids=451),
                       lambda r:r.update(sampled_peak_bytes=12<<30),
                       lambda r:r["runs"].pop(),lambda r:r["runs"][2].update(index=True),
                       lambda r:r["runs"][7].update(received_mask=3),
                       lambda r:r["runs"][9].update(final=["f"*64]*2)):
            d=mock_report()
            change(d)
            with self.assertRaises(ValueError):
                S["proof"](d,d["pin"],d["stamp"])
        with self.assertRaises(ValueError):
            S["proof"](mock_report(),"4"*64,"6"*64)

    def test_no_staging_on_missing_or_failed_authority(self):
        # No stage function may be reached in these negative probes.
        sentinel=Path("not-a-permitted-stage")
        with self.assertRaisesRegex(ValueError,"sealed parent"):
            S["registered"](S["ROOT"],sentinel,None,None,None,None)
        replay=S["replay_parent"]
        fake=dict(HOST=S["CUSTODY"],VERIFY=S["VERIFY"],STAGE=S["STAGE"],
                  replay=lambda *a:dict(mock_report(),failures=[dict(index=9)]))
        with patch.dict(replay.__globals__,{"dependency":lambda *a:fake}):
            with self.assertRaisesRegex(ValueError,"unqualified"):
                S["registered"](S["ROOT"],sentinel,"never","4"*64,"5"*64,"none")

    def test_synthetic_source_proof(self):
        dry,dm=S["compose"]()
        p=parent()
        files,meta=S["compose"](parent=p)
        self.assertIsNone(dm["sealed_parent"])
        self.assertFalse(meta["production"])
        self.assertEqual([k for k in files if files[k]!=dry[k]],[S["A"]["READER"]])
        self.assertIn(b'hashes == ["", ""]',dry[S["A"]["READER"]])
        self.assertIn(b"sealed parent required",files[S["A"]["RECEIPT"]])
        self.assertEqual(S["commands"](),M["commands"]())
        for raw in p["control"]+p["intermediate"]:
            self.assertIn(raw.encode(),files[S["A"]["READER"]])
        doc=dict(schema=1,stage_sha256=sha(encode(meta)),binary="1"*64,objects={k:"3"*64 for k in S["OBJECTS"]},
                 release=S["release_reference"](),release_rechecked=True)
        S["validate_build"](doc,meta,p)
        for altered in (None,dict(p,pin="8"*64),dict(p,stamp="9"*64)):
            with self.assertRaises(ValueError):
                S["validate_build"](doc,meta,altered)
        with self.assertRaises(ValueError):
            S["validate_build"](doc,dm,p)
        doc["release"]["MLX.o"]="f"*64
        with self.assertRaises(ValueError):
            S["validate_build"](doc,meta,p)


class Ownership(unittest.TestCase):
    def test_byte_boundaries_and_independent_control(self):
        # Compact physical tags at each head's existing/allowed/next row.
        # The full payload is deliberately never allocated.
        for reverse in (False,True):
            expected=None
            for copy in (True,False):
                for after_commit in (None,False,True):
                    marker=0x6a^(255 if reverse else 0)
                    held=tuple(object() for _ in range(480))
                    original=tuple(object() for _ in range(480))
                    a,b=original[:240],original[240:]
                    writer=tuple(object() for _ in range(240)) if copy else a
                    self.assertEqual(len(set(held+original+writer)),1200 if copy else 960)
                    self.assertFalse(set(writer).intersection(b))
                    self.assertEqual(writer==a,not copy)
                    image=[]
                    for i in range(240):
                        stride=(64,4,4)[i%3]
                        for head in range(8):
                            prior=(head*2560+2069)*stride
                            addition=(head*2560+2070)*stride
                            self.assertEqual(addition-prior,stride)
                            self.assertLess(addition+stride,(head+1)*2560*stride)
                            old=bytes([i])*stride+bytes([marker])*(2*stride)
                            new=bytearray(old)
                            if after_commit is not False:
                                new[stride:2*stride]=bytes([head])*stride
                            self.assertEqual(new[:stride],old[:stride])
                            self.assertEqual(new[2*stride:],old[2*stride:])
                            image.append(bytes(new[:stride*(1+(after_commit is None))]))
                    if after_commit is None:
                        if expected is None: expected=image
                        self.assertEqual(expected,image)
                        self.assertEqual(sum(map(len,image)),2*46080)
                    else:
                        self.assertEqual(sum(map(len,image)),46080)

    def test_unchanged_preparation_and_numerical_kernels(self):
        base,_=S["A"]["compose"]()
        f,_=S["compose"]()
        native=S["BASE"]
        for file in ("Metal/LongContext.hpp","Metal/ProjectAttention.hpp","Metal/WideNorm.hpp",
                     "ProjectBudget.cpp","Backend.hpp"):
            self.assertEqual(base[native+file],f[native+file])
        metal=native+S["P"]["METAL"]
        body=f[metal].decode()
        stock=base[metal].decode()
        self.assertEqual(body.replace((HERE/"Single.mm.in").read_text(),""),stock)
        single=(HERE/"Single.mm.in").read_text()
        self.assertEqual(single.count("MetalBackend a(LaneTag{}"),1)
        self.assertEqual(single.count("a.encodeLane("),1)
        self.assertNotIn("writer[1]",single)
        self.assertEqual(f[S["A"]["READER"]].split(b"#if OS_PROJECT_PAIRED_HOST")[0],
                         base[S["A"]["READER"]].split(b"#if OS_PROJECT_PAIRED_HOST")[0])

    def test_real_lifecycle_order(self):
        files,_=S["compose"]()
        cpp=files[S["A"]["CPP"]].decode()
        swift=files[S["A"]["READER"]].decode().split("func pairTrial(")[-1]
        lane=(HERE/"Single.mm.in").read_text()
        for text,markers in (
            (swift,("prior.append(","try admit(","try pairPrepare(","candidates.append(",
                    "checkPrivate(","osc_pair_open(","osc_pair_run(","compare: true",
                    "let intermediate","let pendingAt","osc_writer_run(","let unchanged",
                    "let activeA","retained.append(","let audited","osc_writer_finish(",
                    "osc_pair_close(h)","unmapped","try verifyCustody()")),
            (cpp,("c.track->drained()","c.accept()","osc_writer_run(","h->burned=true",
                  "n.prepare()","pairedReplacement(","n.track->drained()","n.verify(done)",
                  "osc_writer_finish(","deliver()","osc_pair_close(","munmap(","h->c->close()")),
            (lane,("owner.views()","a.begin(","a.encodeLane(","owner.maySubmit(","owner.willCommit()",
                   "[cb commit]","owner.submitted()","[cb waitUntilCompleted]","owner.completed()",
                   "a.checkFeedback(","owner.stageIfCurrent("))):
            pos=0
            for marker in markers:
                pos=text.index(marker,pos)+len(marker)
        for marker in ("!first.track->drained()", "first.pending[1]==predictions[1]",
                       "q.serial!=2", "q.ledger!=2", "h->reads!=480", "if (closed!=expected) _exit(78)",
                       "if (fault==2) r.denied=1", "r.wrapped!=480", "allocated!=(copy?240u:0u)",
                       "if (spent) return false", "pending=UINT32_MAX", "r.accepted=1"):
            self.assertIn(marker,cpp)


class Evidence(unittest.TestCase):
    def test_six_commands(self):
        panel=M["panel"]([mock(i) for i in range(6)],parent())
        self.assertEqual((panel["controls"],panel["callbacks"],panel["drained"]),(264,280,11))
        self.assertFalse(panel["dispatch"])
        self.assertEqual([x["a24"] for x in panel["rows"]],["e"*64]*4+[None,None])

    def test_refusals(self):
        p=parent()
        baseline=M["review"](0,mock(0),p)
        for i,mutate in (
            (1,lambda r:r["branches"][0].update(active_sha256="f"*64)),
            (2,lambda r:r["branches"][1].update(preserved_sha256="f"*64)),
            (3,lambda r:r["branches"][1]["callback_ns"].__setitem__(-1,325)),
            (4,lambda r:r["branches"][0]["ids"].append(24)),
            (5,lambda r:r["branches"][0].update(active_tokens=8215)),
            (4,lambda r:r["counts"].update(retries=1)),
            (5,lambda r:r["counts"].update(single_staged=1)),
            (3,lambda r:r["counts"].update(unmapped=720)),
            (2,lambda r:r["counts"].update(returned=1199)),
            (1,lambda r:r["memory"].update(required_bytes=1108869120)),
            (2,lambda r:r.update(peak_resident_bytes=12<<30)),
            (2,lambda r:r.update(pending_ns=360)),
            (1,lambda r:r.update(raw_payload=[])),
            (1,lambda r:r.update(drain_ns=[310])),
            (2,lambda r:r.update(arm="copy"))):
            raw=mock(i)
            mutate(raw)
            with self.assertRaises(ValueError):
                M["review"](i,raw,p,baseline)
        with self.assertRaises(ValueError):
            M["panel"]([mock(i) for i in range(5)],p)
        with self.assertRaises(ValueError):
            M["review"](2,mock(2),dict(p,stamp="9"*64),baseline)


if __name__=="__main__":
    unittest.main()
