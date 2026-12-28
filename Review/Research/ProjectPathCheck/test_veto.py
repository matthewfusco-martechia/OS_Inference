"""Synthetic host clocks over the frozen natural controls. No model or device."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"veto.py"))
Veto, ARMS, L = (S[k] for k in ("Veto","ARMS","L"))
fixture = runpy.run_path(str(L["LIVE"]/"check_warm_test.py"))["fixture"]
control = runpy.run_path(str(L["LIVE"]/"check_warm.py"))
CTX = [dict(classic=runpy.run_path(str(L["ROOT"]/"scripts/project/support.py")))]


def delivery(job, times):
    callbacks = [t+20 for t in times]
    job.update(token_times_ns=times,callback_times_ns=callbacks,first_ns=times[0],
        first_callback_ns=callbacks[0],visible_ns=callbacks[1],last_ns=times[-1],
        gate_ns=times[-1]+500,end_ns=times[-1]+600,return_ns=times[-1]+700)


def commands(job, decoder, arm, drop):
    steps = []
    last = 0
    for resumed in (False,True):
        part = decoder["resumed" if resumed else "initial"]
        count = part["submitted"]
        for j in range(count+int(drop and not resumed)):
            if resumed:
                base = job["drained_ordinal"]
                previous = job["native_resume_ns"] if j<2 else job["callback_times_ns"][base+j-2]
            else:
                base = 1
                previous = job["callback_times_ns"][j]
            start = max(previous+15,last+5)
            row = dict(ordinal=base+j,step=j,resumed=resumed,rechecked=not resumed and arm=="recheck",
                       attempt_ns=start,encoded_ns=start+50)
            last = start+75
            row["discarded_ns" if j==count else "committed_ns"] = last
            steps.append(row)
    return dict(steps=steps,attempted=len(steps),discarded=int(drop),committed=len(steps)-int(drop))


def example(n=8192,arm="recheck",trigger=8,arrival="encoding"):
    refs = control["references"](L["ROOT"]/"docs/prefill/project-cycle/evidence"/f"stop-{n}",n)
    route = ("agent_a","decode","token") if trigger else ("alone","alone","direct")
    event,_,marker = fixture(n,*route,"one",deepcopy(refs))
    marker["arm"] = arm
    p = dict(n=n,controls=refs,scores={name:dict(visible=True,exact=n==8192 or name!="agent_a")
                                      for name in ("agent_a","agent_b","chat_short")})
    if trigger:
        a,c = event["agent_a"],event["chat"]
        drop = arm=="recheck" and arrival=="encoding"
        k = trigger if drop or arrival=="early" else trigger+1
        base = a["first_ns"]
        signal = base+(trigger-1)*1000+25
        submitted = signal+dict(early=1,encoding=25,late=120)[arrival]
        received = submitted+2
        request = base+(k-1)*1000+(90 if drop else 30)
        drained = request+180
        c.update(begin_ns=drained+10,enqueued_ns=submitted,received_ns=received)
        delivery(c,[drained+1000*(i+1) for i in range(len(c["ids"]))])
        resume = c["return_ns"]+100
        delivery(a,[base+i*1000 if i<k else resume+(i-k+1)*1000 for i in range(len(a["ids"]))])
        a["polls"][-1]["at_ns"] = c["begin_ns"]
        a.update(requested_ordinal=k,requested_ns=request,drained_ns=drained,drained_ordinal=k,
                 resume_ns=resume-10,native_resume_ns=resume,native_end_ns=a["last_ns"]+200)
        b = L["C"]["relative"](event["agent_b"],-100000)
        b["enqueued_ns"] = event["agent_b"]["enqueued_ns"]
        event.update(agent_b=b,signal_ns=signal,submit_ns=submitted,received_ns=received,reply_ns=received+1,
                     outcome_ns=c["end_ns"],value=trigger,end_ns=b["return_ns"]+50,
                     audited_ns=b["return_ns"]+100)
        marker["after"]["at_ns"] = event["audited_ns"]+10
        marker["value"] = trigger
        marker["decoders"] = []
        for job in (a,b):
            decoder = control["decoder"](job,"one")
            decoder["veto"] = commands(job,decoder,arm,drop and job is a)
            marker["decoders"].append(decoder)
    cmd = ["interactive",event["run"],event["mode"],str(trigger)]
    return CTX,p,event,marker,cmd,arm,marker["after"]["at_ns"]+1


def screen(n=8192,gain=20_000_000):
    rows = []
    for cmd,arm in zip(*Veto.schedule(n,"screen"),strict=True):
        k = int(cmd[3])
        row = Veto.verify(*example(n,arm,k))
        time = 230_000_000 + (gain if arm=="old" and k else 0)
        row.update(command=cmd,arm=arm,submit_ns=time,intended_ns=time,queue_ns=time-230_000_000,
                   finish_ns=12_000_000_000,missed_polls=0,swapouts=0,
                   sampled_peak_bytes=10000,sampled_below_12_gib=True)
        rows.append(row)
    return rows,dict(n=n,profile="screen")


class VetoChecks(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(Veto.files()["warm"]["policy"],S["WARM"])
        for n in (8192,32704):
            jobs,arms = Veto.schedule(n,"screen")
            self.assertEqual(len(set(j[1] for j in jobs)),16)
            for i,k in enumerate((8,16,16,8)):
                block = slice(i*4,i*4+4)
                self.assertEqual(arms[block],list(ARMS if i<2 else ARMS[::-1])*2)
                self.assertEqual([int(j[3]) for j in jobs[block]],
                                 [0,0,k,k] if i%2==0 else [k,k,0,0])
        for arm in ARMS:
            self.assertEqual(Veto.options(arm),dict(OS_PROJECT_WARM="1",
                OS_PROJECT_WARM_RING="one",OS_PROJECT_VETO=arm))
        with self.assertRaises(ValueError):
            Veto.options("unregistered")

    def test_arrival_windows(self):
        for n in (8192,32704):
            for arm in ARMS:
                idle = Veto.verify(*example(n,arm,0))
                self.assertEqual(idle["attempted"],0)
                for k in (8,16):
                    for arrival in ("early","encoding","late"):
                        row = Veto.verify(*example(n,arm,k,arrival))
                        drop = arrival=="encoding" and arm=="recheck"
                        self.assertEqual(row["arrival_in_encoding"],drop)
                        self.assertEqual(row["discarded"],int(drop))
                        self.assertEqual(row["detected_ordinal"],k if drop or arrival=="early" else k+1)
                        self.assertEqual(row["detection_to_drain_ns"],180)
                        self.assertEqual(row["task_exact"]["agent_a"],n==8192)

    def test_reject_invalid_disposition_and_advance(self):
        for key,value in [("attempted",1),("discarded",0),("committed",1000),
                          ("steps.7.ordinal",9),("steps.7.rechecked",False),
                          ("steps.7.committed_ns",100),("steps.7.discarded_ns",10**12),
                          ("steps.7.attempt_ns",1),("steps.7.encoded_ns",10**10),
                          ("steps.8.step",1),("steps.8.ordinal",9),
                          ("steps.8.rechecked",True),("steps.8.resumed",False),
                          ("steps.8.committed_ns",10**10)]:
            args = example()
            ref = args[3]["decoders"][0]["veto"]
            *prefix,field = key.split(".")
            for name in prefix:
                ref = ref[int(name)] if name.isdigit() else ref[name]
            ref[field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                Veto.verify(*args)
        args = example(8192,"recheck",8,"late")
        entry = args[3]["decoders"][0]["veto"]["steps"][7]
        entry.update(encoded_ns=args[2]["received_ns"]+1,committed_ns=args[2]["received_ns"]+5)
        with self.assertRaises(ValueError):
            Veto.verify(*args)

    def test_reject_owner_reuse_corruption_or_drift(self):
        for path,value in [("owner_denied",False),("chat.reused",1),("chat.admission.paused",0),
                           ("agent_a.cache_sha256","f"*64),("final.1.active_tokens",1),
                           ("chat.ids",[]),("marker.ring","two"),("marker.arm","old"),
                           ("marker.preload.retained_bytes",1),("marker.decoders",[])]:
            args = example(32704)
            obj = dict(args[2],marker=args[3])
            *prefix,leaf = path.split(".")
            for key in prefix:
                obj = obj[key]
            obj[leaf] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                Veto.verify(*args[:2],{k:v for k,v in obj.items() if k!="marker"},*args[3:])

    def test_gate(self):
        for n in (8192,32704):
            rows,p = screen(n)
            result = Veto.outcome(rows,p)
            self.assertEqual(result["winning_ordinals"],[8,16,16,8])
            self.assertTrue(result["advance"])
            self.assertFalse(result["release_qualified"] or result["paired_p95_established"])
            self.assertFalse(Veto.outcome(rows[:-1],p)["advance"])
            rows[3]["arrival_in_encoding"] = False
            self.assertTrue(Veto.outcome(rows,p)["advance"])
            rows[12]["arrival_in_encoding"] = False
            self.assertFalse(Veto.outcome(rows,p)["advance"])
            self.assertFalse(Veto.outcome(*screen(n,19_999_999))["advance"])

    def test_no_regression_or_omitted_attempt(self):
        original,p = screen()
        for i in (1,3):
            for key in (*S["PEAKS"],"missed_polls","swapouts","ticket_correct","sampled_below_12_gib"):
                rows = deepcopy(original)
                rows[i][key] = False if type(rows[i][key]) is bool else 10**10
                self.assertFalse(Veto.outcome(rows,p)["advance"])
        for key,value in (("finish_ns",10**12),("on_time_service",False)):
            rows = deepcopy(original)
            rows[3][key] = value
            self.assertFalse(Veto.outcome(rows,p)["advance"])
        with self.assertRaises(ValueError):
            Veto.outcome(original[1:],p)


if __name__=="__main__":
    unittest.main()
