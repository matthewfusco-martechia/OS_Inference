"""Model-free admission, fault and evidence tests using frozen natural references."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"device.py"))
Device, CASES, I = (S[k] for k in ("Device","CASES","I"))
example = runpy.run_path(str(HERE.parent/"ProjectPathCheck/test_veto.py"))["example"]


def sample(n=8192,case="cancelled",arrival="encoding"):
    ctx,p,e,w,_,_,ack = example(n,"recheck",8,arrival)
    p["profile"] = "contract"
    cmd = Device.schedule(n,p["profile"])[0][CASES.index(case)]
    e["run"] = w["run"] = cmd[1]
    a,b,c = (e[k] for k in ("agent_a","agent_b","chat"))
    served = case=="served"
    sender = dict(status=case,chat_served=served,agents=[0,1],direct_calls=0,producers=1,
                  separate=True,same_receipt=True,taken_ns=a["return_ns"]+1,action=None)
    e["sender"] = sender
    if not served:
        for i,job in enumerate((a,b)):
            job["allocated_bytes"],job["admission"] = I["ledger"](n,6144 if n==8192 else 30660,"after_b",i)
        for name in ("ids","token_times_ns","callback_times_ns"):
            c[name] = c[name][:4]
        terminal = c["callback_times_ns"][-1]+50
        c.update(status=case,gate_ns=None,end_ns=terminal,last_ns=c["token_times_ns"][-1],
                 cache_sha256=None,reused=None,allocated_bytes=None,active_tokens=None)
        sender["action"] = dict(start_ns=terminal-10,end_ns=terminal+10,ordinal=4,external=True,
                                method="cancel" if case=="cancelled" else "failConsumer")
        e.update(disposition=case,outcome_ns=terminal)
        e["final"].pop("2")
    return ctx,p,e,w,cmd,case,ack


class TestDevice(unittest.TestCase):
    def test_decision(self):
        for n in (8192,32704):
            for arrival in ("early","encoding","late"):
                rows = []
                for status in CASES:
                    args = sample(n,status,arrival)
                    result = Device.verify(*args)
                    self.assertEqual(result["chat_served"],status=="served")
                    self.assertEqual(result["committed_slots"],["0","1","2"] if status=="served" else ["0","1"])
                    rows.append(dict(result,arm=status,swapouts=0,missed_polls=0,
                                     sampled_below_12_gib=True,sampled_peak_bytes=1024))
                summary = Device.outcome(rows,args[1])
                self.assertTrue(summary["contract_verified"])
                self.assertFalse(summary["release_qualified"] or summary["timing_eligible"])
                self.assertEqual(summary["matched_agent_states"],6)
                self.assertEqual(summary["matched_agent_ids"],168 if n==8192 else 147)
                self.assertEqual(summary["known_32k_a_errors"],0 if n==8192 else 3)
                self.assertEqual([summary[k+"_chats"] for k in ("served","cancelled","failed")],[1,1,1])
                self.assertEqual(summary["partial_chat_ids"],8)
                self.assertFalse(Device.outcome(rows[:-1],args[1])["contract_verified"])
                rows[1]["missed_polls"] = 1
                self.assertFalse(Device.outcome(rows,args[1])["contract_verified"])
                with self.assertRaises(ValueError):
                    Device.outcome(rows[::-1],args[1])

    def test_reject_receipt_or_control_drift(self):
        for case in CASES:
            args = sample(32704,case)
            for path,value in [("owner_denied",False),("agent_b.reused",0),
                  ("agent_a.ids.0",999999),("agent_b.ids.1",999999),("chat.ids.1",777),
                  ("final.0.cache_sha256","c"*64),("final.1.active_tokens",1),
                  ("agent_a.native_resume_ns",1),("sender.producers",2),("sender.direct_calls",1),
                  ("sender.agents",[0]),("sender.separate",False),("sender.same_receipt",False),
                  ("sender.taken_ns",1),("chat.admission.paused",0),("chat.admission.shared_rows",1),
                  ("sender.chat_served",case!="served"),("marker.preload.retained_bytes",1),
                  ("marker.decoders.1.initial.submitted",0),("marker.decoders.0.veto.committed",1)]:
                ctx,p,e,w,cmd,arm,ack = args
                e,w = deepcopy(e),deepcopy(w)
                ref = dict(marker=w) if path.startswith("marker.") else e
                *prefix,leaf = path.split(".")
                for k in prefix:
                    ref = ref[int(k)] if isinstance(ref,list) else ref[k]
                ref[int(leaf) if isinstance(ref,list) else leaf] = value
                with self.subTest(case=case,path=path),self.assertRaises(ValueError):
                    Device.verify(ctx,p,e,w,cmd,arm,ack)

    def test_fault_is_not_a_chat_or_an_extra_callback(self):
        for status in ("failed","cancelled"):
            for key,value in (("active_tokens",132),("gate_ns",1),("cache_sha256","c"*64),
                              ("allocated_bytes",0),("status","served"),("reused",0)):
                args = sample(case=status)
                args[2]["chat"][key] = value
                with self.assertRaises(ValueError):
                    Device.verify(*args)
            for key,value in (("ordinal",5),("method","retry"),("start_ns",1),("end_ns",10**12),
                              ("external",False)):
                args = sample(case=status)
                args[2]["sender"]["action"][key] = value
                with self.assertRaises(ValueError):
                    Device.verify(*args)
            args = sample(case=status)
            args[2]["final"]["2"] = args[1]["controls"][2]
            with self.assertRaises(ValueError):
                Device.verify(*args)
            args = sample(case=status)
            args[2]["chat"]["callback_times_ns"].append(123456)
            with self.assertRaises(ValueError):
                Device.verify(*args)

    def test_environment_and_order(self):
        self.assertEqual(Device.files()["veto"]["policy"],S["PIN"])
        for n in (8192,32704):
            commands,arms = Device.schedule(n,"contract")
            self.assertEqual(arms,["served","cancelled","failed"])
            for arm,cmd in zip(arms,commands,strict=True):
                self.assertEqual(cmd,["interactive",f"sender-{n}-{arm}","decode","8"])
                self.assertEqual(Device.options(arm),dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",
                    OS_PROJECT_VETO="recheck",OS_PROJECT_SENDER_DEVICE=arm))
        with self.assertRaises(ValueError):
            Device.options("other")
        with self.assertRaises(ValueError):
            Device.schedule(8192,"screen")


if __name__=="__main__":
    unittest.main()
