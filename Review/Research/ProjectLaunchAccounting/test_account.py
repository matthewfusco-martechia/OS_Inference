"""Synthetic durations and receipts, plus the two immutable public replays."""
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
A=runpy.run_path(str(HERE/"account.py"))
sha,enc,G,K=(A[k] for k in ("sha","enc","G64","K32"))


def feed(i,kind):
    g=kind==G
    n=8192 if g and i<8 else 32704
    doc=i//2%(2 if g else 4)
    arm=(("original","current") if g else ("reference","native"))[(doc+i+(i//4 if g else i//8))%2]
    route=arm if not g else "ref" if arm=="original" else "m5extended" if n==8192 else "m5attnl"
    count=(64 if doc else 56) if n==8192 else (64 if doc else 57) if g else (28,28,49,56)[doc]
    common=dict(index=i,n=n,arm=arm,route=route)
    prompt=sha(f"fixture-{n}-{doc}".encode())
    binary=sha((route if g else "k32").encode())
    labels=dict(archive=f"synthetic-{i}",document=f"sample-{doc}",repeat=1+i//(4 if g else 8)%2)
    j=dict(common,**labels,binary=binary,prompt_sha256=prompt)
    j["expected_count" if g else "count"]=count
    stop=count<64
    ids=[7]*(count-1)+[151645 if stop else 9]
    tokens=sha(enc(ids)[:-1])
    events=[[x,100+t*10,460+t*10,None if x==151645 else 462+t*10] for t,x in enumerate(ids)]
    ret=count*10+200
    s=dict(setup_ns=50,ready_ns=200,turn_ns=250,first_ns=100,last_ns=events[-1][1],
           returned_ns=ret,drained_ns=ret-5,audit_start_ns=ret+10,audit_end_ns=ret+110,
           tokens_sha256=tokens,count=count)
    if g:
        s["active_sha256"]=prompt
    else:
        s["proof"]=dict(active_kv=dict(final=dict(sha256=prompt)))
    exit_seen=250+s["audit_end_ns"]+180
    c=dict(common,cache_rows=n+count-1,events=events,ready_ns=310,go_ns=340,visible_ns=462,
           tokens_sha256=tokens,status="ok",returncode=0,binary=binary,prompt_sha256=prompt,
           policy="natural",engine_drain_ns=ret,host_drain_ns=ret+355,elapsed_ns=exit_seen+20)
    wire=f"R {arm} natural {n} {prompt}\n"
    wire+="".join(f"I {k} {x} {t}\n" for k,(x,t,_,_) in enumerate(events))
    wire+=f'D {count} {ret} {c["cache_rows"]}\n'
    m=dict(exit_seen_ns=exit_seen,fault=None,post="ok",reaped=True)
    extra=dict(before_ns=20,collect_ns=exit_seen+30,after_ns=10)
    e=dict(state=s,clock=c,monitor=m,failure=None,wire_sha256=sha(wire.encode()),**extra)
    j["marker"]=[]
    e.update(side_order=sorted(s),stderr_sha256=sha(
        (b"NATURAL_STATE " if g else b"K32_COMPLETION ")+enc(s)))
    right=not doc
    answer=events[-1][2 if stop else 3]
    r=dict(common,**labels,**extra,status="ok",verified=True,issues=[],outer_returncode=0,guard=None,
           execution_ok=True,returncode=0,elapsed_ns=c["elapsed_ns"],received=count,exact=right,
           outcome="correct_stop" if right else "wrong_stop" if stop else "capped_wrong",
           launch_to_visible_ns=462,engine_ttft_ns=s["first_ns"],engine_last_ns=s["last_ns"],
           launch_to_ready_ns=c["ready_ns"],go_ns=c["go_ns"],launch_to_exit_seen_ns=exit_seen,
           launch_to_wire_drain_ns=c["host_drain_ns"],audit_ns=100,engine_return_ns=ret,
           supervision_ns=exit_seen+60,active_sha256=prompt,active_rows=c["cache_rows"],
           launch_to_answer_ns=answer)
    r["launch_to_correct_ns" if g else "launch_to_credited_stop_ns"]=answer if right else None
    if g:
        r.update(through_audit_ns=s["audit_end_ns"])
    else:
        r.update(engine_setup_ns=s["setup_ns"],engine_ready_ns=s["ready_ns"],engine_drained_ns=s["drained_ns"])
    return j,r,e


def sealed(root,kind,alter=None):
    jobs,rows,events=map(list,zip(*(feed(i,kind) for i in range(16))))
    parent,ev="b"*64,"e"*64
    plan=dict(study=kind,jobs=jobs,reuse=0,limit=64)
    review=dict(complete=True,rows=rows,failure=None,verified=16)
    if kind==G:
        plan.update(timed=dict(pin=parent,evidence=ev),code=dict(study=A["SOURCE"][G]),
                    build=dict(binaries={j["route"]:j["binary"] for j in jobs}))
        review.update(timed_pin=parent,timed_evidence=ev)
    else:
        plan.update(parent=dict(fast=parent,evidence=ev),sources=dict(study=A["SOURCE"][K]),
                    build=dict(binary=jobs[0]["binary"]))
        review.update(fast_pin=parent,fast_evidence=ev)
    files={}
    def store(key,x):
        raw=enc(x)
        (root/key).write_bytes(raw)
        files[key]=sha(raw)
        return files[key]
    pin=previous=store("plan.json",plan)
    for i,(j,r,e) in enumerate(zip(jobs,rows,events)):
        tag=f"{i:02}."
        mark=dict(index=i,pin=pin,previous=previous,archive=j["archive"])
        e["ticket"]=mark
        outer=dict(marker=mark,returncode=0)
        if i==4 and alter:
            alter(r,e,outer)
        outer.update(started=store(tag+"started",mark),receipt=store(tag+"json",dict(marker=mark,event=e)))
        previous=store(tag+"outer",outer)
    receipt=sha(enc(files))
    review.update(pin=pin,evidence=receipt)
    return [root,review,pin,receipt,sha(enc(review))]


class Accounting(unittest.TestCase):
    @unittest.skipUnless("--parents" in sys.argv,"optional published parent fixture suites")
    def test_compatible(self):
        # Use only the two synthetic event writers, rooted in this folder.
        for kind in (G,K):
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                root=Path(tmp)
                if kind==G:
                    suite=runpy.run_path(str(HERE.parent/"ProjectNaturalState/test_natural.py"))
                    p=root/"parent"
                    f=suite["F"]
                    f["records"](p)
                    trial=suite["Cases"]()
                    trial.p=suite["N"]["timed"](p,f["PIN"],f["review"](p,f["PIN"])[2]["evidence"])
                    trial.plan=suite["N"]["registration"](suite["BUILD"],trial.p)
                    trial.jobs=trial.plan["jobs"]
                    trial.pin=sha(enc(trial.plan))
                else:
                    suite=runpy.run_path(str(HERE.parent/"ProjectK32Completion/test_study.py"))
                    suite["Study"].setUpClass()
                    trial=suite["Study"]()
                trial.root=root/"data"
                trial.root.mkdir()
                suite["put"](trial.root/"plan.json",trial.plan)
                report=trial.write(16)
                if kind==G:
                    report=trial.doc()
                result=A["natural"](trial.root,report,trial.pin,report["evidence"],sha(enc(report)))
                self.assertEqual(result["study"],kind)

    def test_frozen(self):
        tight,control=(A["forced"](x) for x in A["PUBLIC"])
        for study,indices,values in ((tight,[0,4],[368668041,341759125]),
                                     (control,[0,2],[320826792,363811376])):
            self.assertFalse(study["timing_eligible"])
            diff=study["first_minus_same_binary_length_later_median"]
            self.assertEqual([d["first_index"] for d in diff],indices)
            self.assertEqual([d["outside_child_ns"][0] for d in diff],values)
            for r in study["rows"]:
                self.assertEqual(r["elapsed_ns"],r["entry_to_endpoint_ns"]+r["outside_child_ns"][0])
                self.assertEqual(r["launch_to_entry_ns"][0],0)
        self.assertEqual(sum(r["exact"] for r in tight["rows"]),2)
        self.assertEqual(sum(r["audit"] for r in control["rows"]),4)

    def test_clocks(self):
        _,_,e=feed(0,G)
        s,c,m=e["state"],e["clock"],e["monitor"]
        b=A["bound"](s,c,m["exit_seen_ns"])
        self.assertEqual(b["launch_to_entry_ns"],[90,105])
        self.assertEqual(b["after_audit_to_exit_seen_ns"],[75,90])
        self.assertEqual(b["exit_seen_to_observer_ns"],20)
        # An internal delivery can tighten the bound independently of R and D.
        c["events"][4][2]-=6
        self.assertEqual(A["bound"](s,c,m["exit_seen_ns"])["launch_to_entry_ns"],[90,104])
        c["ready_ns"]=289
        with self.assertRaisesRegex(ValueError,"no common entry"):
            A["bound"](s,c,m["exit_seen_ns"])

    def test_complete(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            for kind in (G,K):
                result=A["natural"](*sealed(Path(tmp),kind))
                rows=result["rows"]
                self.assertEqual(sum(r["first_in_panel"] for r in rows),3 if kind==G else 1)
                self.assertFalse(rows[8]["first_in_panel"])
                self.assertIsNone(rows[2]["launch_to_correct_stop_ns"])
                self.assertEqual(rows[2]["outcome"],"capped_wrong" if kind==G else "wrong_stop")
                for r in rows:
                    self.assertEqual(r["endpoint_to_observer_ns"],[95,110])
                    self.assertEqual(r["outside_child_ns"],[200,200])

    def test_bad_receipt(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            args=sealed(root,G)
            for i in (2,3,4):
                bad=args.copy()
                bad[i]="9"*64
                with self.assertRaises(ValueError):
                    A["natural"](*bad)
            (root/"02.outer").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                A["natural"](*args)

    def test_refuse_even_with_new_digests(self):
        for change in (lambda r,e,o:o.update(returncode=1),
                       lambda r,e,o:e["monitor"].update(fault="budget"),
                       lambda r,e,o:e["state"].update(turn_ns=1),
                       lambda r,e,o:r.update(launch_to_exit_seen_ns=10),
                       lambda r,e,o:e.update(wire_sha256="0"*64),
                       lambda r,e,o:r.update(archive="other"),
                       lambda r,e,o:r.update(verified=False),
                       lambda r,e,o:r.update(launch_to_credited_stop_ns=100)):
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                with self.assertRaises(ValueError):
                    A["natural"](*sealed(Path(tmp),K,change))


if __name__=="__main__":
    unittest.main(argv=[x for x in sys.argv if x!="--parents"])
