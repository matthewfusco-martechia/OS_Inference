"""Offline tests of the synthetic oracle, source composition and wire invariants."""
import unittest
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
import runpy

HERE=Path(__file__).resolve().parent
O=runpy.run_path(str(HERE/"oracle.py"))
M=runpy.run_path(str(HERE/"measure.py"))
D=M["D"]
Owner,Work,Cut,one=(O[k] for k in ("Owner","Work","Cut","one"))


class Oracle(unittest.TestCase):
    def test_all_receipt_boundaries(self):
        for worker in (0,1):
            for k in (1,8,16,63):
                a=Owner(slot=worker,ordinal=k)
                proof=one(a,"full",("during",40))["result"]
                for at in (10,20,30,40):
                    for edge in ("before","during","after"):
                        where=(edge,at)
                        x=one(a,"retained",where)
                        y=one(a,"quarters",where)
                        self.assertEqual(proof,x["result"])
                        self.assertEqual(proof,y["result"])
                        self.assertEqual(x["layers"],list(range(1,41)))
                        through=at-(10 if edge=="before" else 0)
                        need_save=0<through<40
                        self.assertEqual(x["saved"],20480+1152*through if need_save else 0)
                        self.assertEqual(len(y["layers"]),40+(through if need_save else 0))
                        self.assertFalse(x["queued"])
                        self.assertEqual(x["history"][-1],("next",1-worker))
                        self.assertEqual(sum(name=="emitted" for name,_ in x["history"]),1)

    def test_late_no_retroactive_credit(self):
        x=one(Owner(),"retained",("during",40))
        self.assertEqual(x["saved"],0)
        self.assertEqual([v[0] for v in x["history"]],["issued","emitted","drained","chat","next"])

    def test_cancel_and_revoke(self):
        for k in (10,20,30):
            for fault in ("cancel-parent","revoke-parent","revoke-resume","command-error","decline"):
                x=one(Owner(),"retained",("during",k),fault=fault)
                self.assertFalse(x["committed"])
                self.assertNotIn("emitted",dict(x["history"]))
                self.assertEqual(x["queued"],[1])
            target=one(Owner(),"full",("during",40))["result"]
            for cause,delivered in (("deny-chat",0),("cancel-chat",4)):
                x=one(Owner(),"retained",("after",k),fault=cause)
                self.assertTrue(x["committed"])
                self.assertFalse(x["chat"])
                self.assertEqual(dict(x["history"])["chat"],delivered)
                self.assertEqual(x["result"],target)

    def held(self):
        w=Work(Owner())
        w.layers(0,30)
        state=Cut(w)
        state.foreground(w)
        return w,state

    def test_changed_owner_or_parking_slot(self):
        for field in ("slot","device","epoch","ordinal","seed","planes"):
            w,state=self.held()
            moved=w.owner.planes
            other=replace(w.owner,**{field:tuple((a+65536,n) for a,n in moved)
                                      if field=="planes" else getattr(w.owner,field)+1})
            with self.assertRaises(ValueError):state.take(w,other)
            with self.assertRaises(ValueError):state.take(w,w.owner)
        w,state=self.held()
        self.assertEqual(state.take(w,w.owner),30)
        with self.assertRaises(ValueError):state.take(w,w.owner)

    def test_unpublished_bytes_and_bounds(self):
        for col in (0,1,2,3,4,5,179):
            for h in (0,7):
                w,state=self.held()
                offset=w.address(col,h)
                cell=w.rows[offset]
                w.rows[offset]=cell[:-1]+bytes([cell[-1]^1])
                with self.assertRaises(ValueError):state.take(w,w.owner)
                self.assertIsNone(state.stored)
        w,state=self.held()
        self.assertEqual(len(w.snapshot(30)),34560)
        self.assertEqual(state.byte_count,55040)
        self.assertNotIn(w.address(180,0),w.rows)
        self.assertEqual(state.take(w,w.owner),30)
        with self.assertRaises(ValueError):w.address(240,0)
        with self.assertRaises(ValueError):w.address(10,8)

    def test_no_undrained_invalid_or_duplicate_turn(self):
        a=Owner()
        with self.assertRaises(ValueError):Work(replace(a,ordinal=64))
        with self.assertRaises(ValueError):Work(replace(a,planes=a.planes[:1]+a.planes[:-1]))
        w=Work(a)
        w.layers(0,10)
        w.ring=1
        with self.assertRaises(ValueError):Cut(w)
        w.ring=0
        s=Cut(w)
        with self.assertRaises(ValueError):s.foreground(w,alias=True)
        with self.assertRaises(ValueError):s.take(w,w.owner)
        w,s=self.held()
        with self.assertRaises(ValueError):s.foreground(w)
        with self.assertRaises(ValueError):s.take(w,w.owner)
        w,s=self.held(); w.ring=1
        with self.assertRaises(ValueError):s.take(w,w.owner)


class Source(unittest.TestCase):
    def test_dry_proof(self):
        orig=D["reference"]()
        done=D["render"]()
        names={k for k in done if done[k]!=orig[k]}
        self.assertEqual(names,{D["A"]["BUILD"],D["K"],D["E"]+"Engine.cpp",D["E"]+"DynamicDecode.hpp",
            D["E"]+"BeforeCommit.hpp",D["H"]+"WarmRing.h",D["H"]+"WarmControl.swift",D["H"]+"VetoControl.swift"})
        for path in ("Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift",
                     D["E"]+"ProjectPrefix.cpp",D["E"]+"ProjectBudget.cpp",
                     D["H"]+"InteractiveProducer.swift",D["H"]+"LiveInbox.swift"):
            self.assertEqual(orig[path],done[path])
        metal=done[D["K"]]
        original=orig[D["K"]]
        for operation in (b"dispatch(",b"proj(",b"residual(",b"[cb commit]",b"[cb waitUntilCompleted]"):
            self.assertEqual(metal.count(operation),original.count(operation))
        a=b"            const auto& l = layers[i];"
        b=b"                    })) return "
        self.assertEqual(metal.split(a)[1].split(b)[0],original.split(a)[1].split(b)[0])
        self.assertEqual(metal.count(b"return abandon(i+1);"),1)
        self.assertEqual(metal.count(b"return abandon(40);"),1)
        for predicate in (b"cb.status==MTLCommandBufferStatusCompleted && !cb.error",
                          b"cb.status==MTLCommandBufferStatusNotEnqueued",
                          b"boundary==10*e.blocks",b"quiet(justDrained);",b"quiet(false);",
                          b"tokens.contents)[s]==check->seed"):
            self.assertIn(predicate,metal)
        self.assertIn(b"if (lower==0)",metal)
        self.assertIn(b"unsigned i = lower;",metal)
        self.assertIn(b"p->privatePosition = position - p->prefix",metal)
        self.assertIn(b"sizeof(Saved) <= 65536",done[D["E"]+"BeforeCommit.hpp"])
        engine=done[D["E"]+"Engine.cpp"]
        for expected in (b"~Clear() { model->paused=nullptr; }",b"if (!after(context,request,delivered,resume)) return false;",
                         b"m->paused=&cut;",b"m->dynamicSession && !prefix.planes",b"count==32704 && prefix.length==30660"):
            self.assertIn(expected,engine)

    def test_source_substitution(self):
        orig=D["reference"]()
        for path in (D["K"],D["E"]+"DynamicDecode.hpp",D["H"]+"LiveInbox.swift"):
            with self.assertRaises(ValueError):
                D["transform"]({**orig,path:orig[path]+b" "})

    def test_published_falsifiers(self):
        d=M["audit"]()
        self.assertFalse(d["authorization"] or d["experiment_measured"])
        self.assertEqual(d["warm"]["by_clock"]["intended_ns"]["uniform_queue_allowance_ns"],23919749)
        self.assertEqual(d["quarters"]["32704"]["completed_then_redone"],[20,30,30,20])
        self.assertFalse(d["quarters"]["8192"]["timing_screen"])
        self.assertTrue(d["quarters"]["32704"]["timing_screen"])
        self.assertEqual(d["warm"]["wrong_a"],100)
        self.assertEqual(d["recheck_minus_old_loaded_bytes"]["sampled_peak_bytes"],3473480)
        sample=M["rows"]("w-generation-32704-01")
        for bad in (sample[1:],sample+[sample[0]]):
            with self.assertRaises(ValueError):M["tail"](bad)
        sample[0]["queue_ns"]=0
        with self.assertRaises(ValueError):M["tail"](sample)

    def test_order(self):
        commands=M["schedule"]()
        self.assertEqual(len(commands),24)
        for arm in ("full","quarters","retained"):
            trials=[cmd for cmd,mode in commands if mode==arm]
            self.assertEqual([c[3] for c in trials if c[2]=="decode"],["8","16","16","8"])
            self.assertEqual(sum(c[2]=="alone" for c in trials),4)

    def test_mechanism_only(self):
        # Synthetic timing control. Real archived rows are used only as field templates.
        archived=M["rows"]("y-screen-32704-01")
        trial=[]
        for cmd,arm in M["schedule"]():
            mode,k=cmd[2],int(cmd[3])
            row=next(r.copy() for r in archived if r["mode"]==mode and r["value"]==k)
            row.update(arm=arm,command=cmd,continued_layers=0,redone_layers=0)
            if mode=="decode":
                queue=40_000_000 if arm=="full" else 9_000_000
                row.update(queue_ns=queue,submit_ns=row["private_ns"]+queue,
                           late_ns=3_000_000,overshoot_ns=3_000_000+row["scheduled_delay_ns"],
                           received_during_whole_step=arm=="full",
                           interrupted_in_partial_command=arm!="full",
                           continued_layers=20 if arm=="retained" else 0,
                           redone_layers=20 if arm=="quarters" else 0,
                           resume_to_next_ns=47_000_000 if arm=="quarters" else 24_000_000)
                row["arrival_ns"]=row["submit_ns"]+row["late_ns"]
                row["intended_ns"]=row["arrival_ns"]+row["scheduled_delay_ns"]
            trial.append(row)
        decision=M["decision"]
        self.assertTrue(decision(trial)["mechanism_only"])
        self.assertFalse(any(decision(trial)[k] for k in ("all_answers_correct","p95_established","release")))
        r=next(i for i,row in enumerate(trial) if row["mode"]=="decode" and row["arm"]=="retained")
        for field in ("background_ns","sampled_peak_bytes","redone_layers","continued_layers"):
            altered=deepcopy(trial)
            altered[r][field]+=trial[r][field]//10+1
            self.assertFalse(decision(altered)["mechanism_only"])
        delayed=deepcopy(trial)
        for field in ("intended_ns","arrival_ns","late_ns","overshoot_ns"):
            delayed[r][field]+=9_000_000
        self.assertFalse(decision(delayed)["mechanism_only"])
        with self.assertRaises(ValueError):decision(trial[:-1])
        for field in ("late_ns","swapouts","retention_bytes","scheduled_delay_ns"):
            altered=deepcopy(trial)
            altered[r][field]+=1
            with self.assertRaises(ValueError):decision(altered)

    def receipt(self):
        event=dict(agent_a=dict(requested_ordinal=8,drained_ordinal=8,requested_ns=120,drained_ns=150,
                                native_resume_ns=330),route="agent_a")
        save=dict(saved_layers=20,restored_layers=0,saved_bytes=43520,checked_bytes=0,private_entry=0,carry_ns=125)
        load=dict(saved_layers=0,restored_layers=20,saved_bytes=0,checked_bytes=23040,private_entry=1,carry_ns=350)
        steps=[dict(resumed=False,step=7,ordinal=8,completed_blocks=[{},{}],discarded_ns=130,carry=save),
               dict(resumed=True,step=0,ordinal=8,completed_blocks=[],attempt_ns=340,encoded_ns=360,carry=load)]
        return event,dict(arm="retained",decoders=[dict(slot=0,depth=1,veto=dict(steps=steps))])

    def test_private_wire(self):
        event,marker=self.receipt()
        old=deepcopy(marker)
        parent,counts=M["check_carry"](event,marker,"retained")
        self.assertEqual(marker,old)
        self.assertEqual(parent["arm"],"quarters")
        self.assertEqual(counts["continued_layers"],20)
        self.assertFalse(any("carry" in v for v in parent["decoders"][0]["veto"]["steps"]))
        # This is only the extra witness. The partial mock is never a valid full command receipt.
        for i,k,v in ((0,"saved_layers",10),(0,"saved_bytes",43519),(0,"carry_ns",119),
                      (0,"private_entry",1),(1,"restored_layers",10),(1,"checked_bytes",23039),
                      (1,"private_entry",True),(1,"carry_ns",361)):
            bad=deepcopy(marker)
            bad["decoders"][0]["veto"]["steps"][i]["carry"][k]=v
            with self.assertRaises(ValueError):M["check_carry"](event,bad,"retained")
        for mutation in ("missing","duplicate","overstep","interleaved"):
            bad=deepcopy(marker)
            steps=bad["decoders"][0]["veto"]["steps"]
            if mutation=="missing":steps.pop()
            if mutation=="duplicate":steps.append(steps[-1])
            if mutation=="overstep":steps[-1]["ordinal"]+=1
            if mutation=="interleaved":steps.reverse()
            with self.assertRaises(ValueError):M["check_carry"](event,bad,"retained")


if __name__=="__main__":
    unittest.main()
