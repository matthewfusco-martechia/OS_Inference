"""Only approved archives, source bytes and disposable synthetic transactions."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE=Path(__file__).resolve().parent
def offline(event,args):
    if event.startswith(("subprocess.","os.spawn","os.system","socket.")):
        raise AssertionError("outside action")
    if event=="open":
        s=str(args[0])
        if any(x in s for x in ("/.build/","/oscilla-models/",".safetensors",".ids.json")):
            raise AssertionError("no live data")
if __name__=="__main__":
    sys.addaudithook(offline)
X=runpy.run_path(str(HERE/"review.py"))
G,F,S,N,need,encode,pin=(X[k] for k in ("G","F","S","N","need","encode","pin"))
U=G["ROOT"]/"ProjectFitTrial/test_study.py"
G["check"](U,"2c8eeb9fc78fa68680ac721fb871ff8dab933176505866fec6dc947fce3f9337")
T=runpy.run_path(str(U))
bind=S["bind"]
MODES=X["MODES"]
BIN="a"*64
STAGE=G["STAGE"]
OLD,ANCHOR,SHORT,CASES=X["_historical"]()
TOK=T["T"]["Digits"]()


def active(name):
    a=ANCHOR["held_out_dictionary" if name=="dictionary" else name]
    if a["kv"] is not None:
        return deepcopy(a["kv"])
    def mark(n):
        return F["V"]["mark"]("k32",a["prompt"],N,n,[pin([name,n,i]) for i in range(240)])
    pre=mark(N)
    return dict(schema=1,profile="k32",key=32,value=64,pitch=33792,
                checkpoint=F["V"]["CHECKPOINT"],prompt_sha256=a["prompt"],prefill=pre,
                prefix_after_decode=pre["sha256"],final=mark(N+63))


class Writer:
    attempt=T["T"]["Results"].attempt

    def __init__(self,root,study,plan,source):
        self.root,self.s,self.plan=root,study,plan
        root.mkdir()
        self.previous=self.pin=pin(plan)
        S["write"](root/"plan.json",encode(plan))
        self.make=bind(T["T"]["Results"].emit,fixture=source,PIN=plan["registered_cli"])

    def add(self,i,change=None):
        def fix(row,trace):
            trace["before"]["cpu_idle_pct"]=[82,83]
            if change:
                change(row,trace)
        self.make(self,i,None,fix)

    def evidence(self):
        return pin({f.name:X["digest"](f.read_bytes()) for f in self.root.iterdir()})


def panel(root):
    s=T["Synthetic"](T["parent"](root/"arith"))
    s.old=OLD
    plan=s.plan(T["BINARY"])
    w=Writer(root/"trial",s,plan,bind(T["fixture"],control=active))
    def prior_stream(index):
        def change(row,t):
            name=X["PANEL"][index//3]
            if index in (5,11):
                row["token_ids"]=ANCHOR[name]["ids"].copy()
                if index==11:
                    row["token_ids"][60]=(row["token_ids"][60]+1)%151936
        return change
    for i in range(12):
        w.add(i,prior_stream(i))
    report=s.replay(w.root,w.pin,w.evidence())
    approval=dict(head="c"*40,cutover="f"*64,parent_pin=w.pin,parent_evidence=w.evidence())
    return approval,plan,report


class Synthetic(X["Review"]):
    def __init__(self,ctx):
        super().__init__(ctx,STAGE,BIN,TOK,None)
        self.synthetic={(N,k):(encode([i+8]*N)[:-1],None,None,None) for i,k in enumerate(X["NAMES"])}
        self.data=self.synthetic.copy()
        self.anchors=ctx["anchor"]
        self.proof=ctx["operand"]

    def _request(self,job):
        # Deliberately separate the tiny alphabet of public source-test
        # stand-ins from real authorization. The production gate is tested below.
        return self.synthetic[N,job["name"]][0]

    def perfect(self,name):
        if name=="sham":
            return F["canonical"](ANCHOR[name]["target"])+[198]*8
        return ANCHOR[name]["ids"].copy()


def writer(root,ctx):
    s=Synthetic(ctx)
    source=bind(T["fixture"],control=active,S=dict(S,SCHEDULE=X["SCHEDULE"]),
                A=dict(X["A"],PROMPTS={k:v["prompt"] for k,v in ANCHOR.items()}))
    return Writer(root,s,s.expected,source)


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(tmp.cleanup)
        cls.auth,cls.prior,cls.report=panel(Path(tmp.name))
        cls.ctx=X["_accept"](cls.prior,cls.report,cls.auth)
        cls.bank={p.name:p.read_bytes() for p in (Path(tmp.name)/"trial").iterdir()}

    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.w=writer(Path(tmp.name)/"data",self.ctx)

    def replay(self,partial=False):
        w=self.w
        return w.s.replay(w.root,w.pin,w.evidence(),partial=partial)

    def test_all(self):
        for i in range(21):
            self.w.add(i)
        summary=self.replay()
        self.assertEqual(summary["retained_questions"],6)
        self.assertEqual(summary["retained_fields"],32)
        self.assertEqual(summary["full_panel_if_complete"]["correct_positions"],64)
        self.assertEqual(summary["prior_8k"]["fit_attempts"],0)
        self.assertEqual(summary["verdict"],"review_only")
        self.assertFalse(summary["launch_allowed"] or summary["timing_eligible"])
        info=X["summary"](summary)
        self.assertEqual(info["inferred_dispatches"],14*640)
        self.assertEqual(info["responses_checked"],21)
        self.assertEqual(info["sentinel_weight"],0)
        self.assertTrue(all(r["status"]=="passed" for r in info["questions"]))
        self.assertEqual(info["additional_fit_attempts"],6)
        self.assertNotIn("token_ids",str(info))
        self.assertNotIn("prompt_ids",str(info))

    def through(self,count,change=None):
        for i in range(count):
            self.w.add(i,change if i==count-1 else None)

    def test_public_names_and_lengths(self):
        q=self.w.plan
        self.assertEqual(sum(j["denominator"] for j in q["jobs"]),6)
        self.assertEqual([x["name"] for x in q["jobs"][::3]],list(X["NAMES"]))
        self.assertEqual([x["state_roots"] is None for x in q["jobs"][::3]],
                         [False,False,False,False,True,False,True])
        self.assertTrue(all(x["n"]==32704 for x in q["jobs"]))
        self.assertEqual(q["short"]["length"],8192)
        self.assertEqual(q["modeled"]["cache_bytes"],1643642880)
        self.assertEqual(q["modeled"]["with_chat_reserve"],1768161280)
        self.assertEqual(q["modeled"]["extra_dispatches_separate"],640)
        self.assertFalse(q["eligible_for_unseen"])

    def test_denial_before_access(self):
        w=self.w
        X["_inventory"](w.root,w.pin,w.evidence())
        with self.assertRaisesRegex(ValueError,"record digest"):
            X["replay"](w.root,w.pin,"9"*64,None)
        with self.assertRaisesRegex(ValueError,"parent stamps"):
            X["replay"](w.root,w.pin,w.evidence(),None)
        with self.assertRaisesRegex(ValueError,"new source"):
            X["registration"](self.ctx,"b"*64,BIN)
        with self.assertRaisesRegex(ValueError,"new source"):
            X["registration"](self.ctx,STAGE,self.ctx["prior_binary"])
        (w.root/"00.unknown.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"unexpected files"):
            X["_inventory"](w.root,w.pin,w.evidence())

    def test_parent_ledger_without_tokenizer(self):
        end,stats=X["_parent_rows"](self.ctx,self.prior,self.report,self.bank)
        self.assertEqual(end,113000000000)
        self.assertEqual([r["first_change"] for r in stats],[42,None,48,60])
        self.assertEqual([r["prior_fields"] for r in stats],[6,8,7,8])
        self.assertEqual([r["stop_index"] for r in stats],[55]*4)
        for mutation in ("stale","swap","power","time","peak","plane","nonredacted","token"):
            body=self.bank.copy()
            receipt="11.result.json" if mutation in ("plane","nonredacted","token") else "11.trace.json"
            row=X["lib"]["parse"](body[receipt])
            if mutation=="plane":
                T["change_plane"](row,"prefill",1)
            elif mutation=="token":
                row["token_ids"][62]+=1
            else:
                row.update({"stale":dict(previous_sha256="9"*64),"swap":dict(swapouts=1),
                    "power":dict(power_end="Battery Power"),"time":dict(spawn_ns=1),
                    "peak":dict(sampled_peak_bytes=200),"nonredacted":dict(prompt_ids=[1])}[mutation])
            body[receipt]=encode(row)
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                X["_parent_rows"](self.ctx,self.prior,self.report,body)

    def test_unapproved_claims(self):
        for attr,val in (("complete",False),("verdict","resource_hold"),("failures",[1]),
                         ("pending",[11]),("eligible_for_unseen",True),("assisted",True),
                         ("supplied_history",True),("evidence_sha256","4"*64)):
            altered=dict(self.report,**{attr:val})
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                X["_accept"](self.prior,altered,self.auth)
        for i in (0,2,5,11):
            altered=deepcopy(self.report)
            altered["cases"][i]["token_ids"][63]+=1
            with self.assertRaises(ValueError):
                X["_accept"](self.prior,altered,self.auth)

    def test_empty_or_short_prefix(self):
        for i in (0,1,2):
            if i:
                self.w.s.data=self.w.s.synthetic.copy()
                self.w.add(i-1)
            with self.assertRaisesRegex(ValueError,"partial|integrity"):
                self.replay()
            doc=self.replay(True)
            info=X["summary"](doc)
            self.assertEqual(info["spent"],i)
            self.assertIsNone(info["full_panel_if_complete"])
            self.assertIsNone(info["questions"][0]["fitted_result"])
            self.assertEqual(info["questions"][-1]["status"],"unattempted")
            self.assertEqual(info["questions"][0]["control_pair_verified"],i>=2)
            with self.assertRaises(ValueError):
                X["_status"](doc,True,True)

    def test_missing_or_corrupt_suffix(self):
        self.through(2)
        p=self.w.root/"01.trace.json"
        p.unlink()
        with self.assertRaises((OSError,ValueError)):
            self.replay(True)

    def test_failure_marker(self):
        self.through(1)
        self.w.attempt(1)
        (self.w.root/"01.failure.json").write_bytes(encode(dict(phase="verify",code="verify")))
        doc=self.replay()
        self.assertEqual(doc["verdict"],"implementation_failure")
        info=X["summary"](X["_status"](doc,True,False))
        self.assertEqual(info["spent"],2)
        self.assertEqual(info["responses_checked"],1)
        self.assertEqual(info["questions"][0]["status"],"stopped")
        with self.assertRaises(ValueError):
            X["_status"](doc,False,False)
        with self.assertRaises(ValueError):
            X["summary"](dict(doc,full_panel_if_complete={}))

    def test_cancel_partial_stale_chains(self):
        self.through(2)
        self.assertEqual(self.replay(True)["verdict"],"pending")
        with self.assertRaises(ValueError):
            self.replay()
        self.w.attempt(2)
        r=self.replay()
        self.assertEqual(r["first_failure"],dict(index=2,codes=["interrupted"]))
        self.assertEqual(r["pending"],list(range(3,21)))
        self.assertIsNone(r["full_panel_if_complete"])
        with self.assertRaises(ValueError):
            self.w.s.replay(self.w.root,self.w.pin,"9"*64)
        self.w.attempt(3)
        with self.assertRaises(ValueError):
            self.replay()

    def test_sentinel_parent_fit_forced_tail(self):
        self.through(3,lambda row,_:row["token_ids"].__setitem__(60,17))
        r=self.replay()
        self.assertIn("bridge_drift",r["first_failure"]["codes"])
        self.assertTrue(r["cases"][-1]["answer"]["strict_stopped"])
        self.assertEqual(r["retained_questions"],0)
        self.w.attempt(3)
        with self.assertRaises(ValueError):
            self.replay()

    def test_sentinel_fit_state(self):
        self.through(3,lambda row,_:T["change_plane"](row,"final",20))
        self.assertIn("bridge_drift",self.replay()["first_failure"]["codes"])

    def test_old_control_drift(self):
        self.through(4,lambda row,_:T["change_plane"](row,"prefill",1))
        self.assertIn("prior_cache_drift",self.replay()["first_failure"]["codes"])

    def test_no_root_still_pair_required(self):
        self.through(14,lambda row,_:T["change_plane"](row,"final",6))
        r=self.replay()
        self.assertEqual(r["first_failure"]["index"],13)
        self.assertIn("shadow_active_drift",r["first_failure"]["codes"])

    def test_forced_tail_control_drift(self):
        self.through(5,lambda row,_:row["token_ids"].__setitem__(50,41))
        r=self.replay()
        self.assertIn("stock_64_drift",r["first_failure"]["codes"])
        self.assertTrue(r["cases"][-1]["same_through_stop"])

    def test_fit_tail_only_outside_score(self):
        self.through(6,lambda row,_:row["token_ids"].__setitem__(63,41))
        r=self.replay(True)
        self.assertEqual(r["verdict"],"pending")
        self.assertEqual(r["cases"][-1]["forced_tail_differences"],[63])
        self.assertEqual(r["retained_questions"],1)

    def test_literal_and_stop_veto(self):
        def shift(row,t):
            row["token_ids"][21]=151645
        self.through(6,shift)
        r=self.replay()
        self.assertEqual(r["verdict"],"scored_negative")
        self.assertEqual(r["cases"][-1]["losses"]["literal"],[4])
        self.assertFalse(r["cases"][-1]["answer"]["private_correct"])
        self.assertIn("wrong_answer_or_stop",r["first_failure"]["codes"])
        info=X["summary"](r)
        self.assertEqual(info["questions"][1]["fitted_result"]["fields"],3)
        self.assertEqual(info["questions"][1]["status"],"stopped")
        self.assertEqual(info["pending"][0],6)
        self.assertIsNone(info["full_panel_if_complete"])
        self.assertEqual(r["new_questions_attempted"],1)
        self.assertEqual(r["retained_questions"],0)

    def test_unchanged_visible_wrong_stop(self):
        self.through(6,lambda row,_:row["token_ids"].__setitem__(27,151643))
        r=self.replay()
        self.assertEqual(r["verdict"],"scored_negative")
        self.assertTrue(r["cases"][-1]["answer"]["strict_stopped"])
        self.assertFalse(r["cases"][-1]["answer"]["canonical"])

    def test_ticket_crosses_only_after_stop(self):
        def leak(row,t):
            foreign=X["lib"]["work"]["SECRETS"]["agent_b"]
            row["token_ids"][28:34]=[15+int(c) for c in foreign]
        self.through(6,leak)
        r=self.replay()
        self.assertEqual(r["verdict"],"privacy_hold")
        self.assertTrue(r["cases"][-1]["answer"]["canonical"])
        self.assertTrue(r["cases"][-1]["answer"]["foreign"])

    def test_changed_literal_but_all_target_runs_found(self):
        name="agent_b"
        ids=ANCHOR[name]["ids"][:27]
        # A single digit followed by a space shifts raw positions.
        ids=[16,220]+ids+[151645]+[198]*34
        a=X["_answer"](self.ctx,TOK,name,ids)
        self.assertTrue(all(a["positions"]) and all(a["anywhere"]))
        self.assertFalse(a["canonical"] or a["strict_stopped"] or all(a["raw_slots"]))

    def test_exact_no_stop(self):
        ids=ANCHOR["agent_a"]["ids"][:27]+[220]*37
        a=X["_answer"](self.ctx,TOK,"agent_a",ids)
        self.assertTrue(a["exact"])
        self.assertFalse(a["strict_stopped"] or a["canonical"])

    def test_pressure(self):
        self.through(4,lambda row,_:row["fit_probe"].update(mlx_peak_bytes=12<<30))
        self.assertEqual(self.replay()["verdict"],"resource_hold")

    def test_idle_floor(self):
        self.through(1,lambda row,t:t["before"].update(cpu_idle_pct=[80,64]))
        self.assertEqual(self.replay()["verdict"],"resource_hold")

    def test_lost_witness(self):
        self.through(6,lambda row,_:row["fit_probe"].update(changed_decode=0))
        with self.assertRaises(ValueError):
            self.replay()

    def test_unlisted_input_denied_first(self):
        s=self.w.s
        s.load=lambda _:self.fail("unapproved access")
        for changes in (dict(name="stranger"),dict(n=8192),dict(index=True)):
            with self.assertRaises(ValueError):
                X["Review"]._request(s,dict(s.expected["jobs"][0],**changes))

    def test_different_length_or_terminator(self):
        s=self.w.s
        job=s.expected["jobs"][3]
        for raw in (encode([0]*8192),encode([0]*32704)[:-1]):
            s.load=lambda _:raw
            with self.assertRaises(ValueError):
                X["_input"](job["name"],raw,X["digest"](raw))
        for j in (0,3,12,15):
            job=s.expected["jobs"][j]
            raw=encode([0]*32704)
            if not job["trailing_lf"]:
                raw=raw[:-1]
            s.load=lambda _:raw
            self.assertEqual(X["_input"](job["name"],raw,X["digest"](raw)),raw)
            with self.assertRaises(ValueError):
                X["Review"]._request(s,job)


class Source(unittest.TestCase):
    def test_public_operand(self):
        p=X["_operand"]()
        self.assertIs(p["verified_synthetic_operands"],True)
        self.assertFalse(p["model_executed"])
        self.assertEqual(p["prefill_order"],"prefill_one_round")

    def test_independent_parent_packages(self):
        report=X["parents"]()
        self.assertEqual(report["controls"],8)
        self.assertEqual(report["fit_32k"],dict(questions=4,strict_stopped=4,fields=32,
                                               original_fields=29,positions=32))
        self.assertEqual(report["prior_32k"],dict(questions=10,strict_stopped=8,fields=61,positions=64))
        self.assertEqual(report["fitted_transfer_questions_measured"],0)
        self.assertEqual([r["changed_ids"] for r in report["fit"]],[22,0,16,4])
        self.assertEqual(report["possible_exit_miss_rows"],[5])
        self.assertEqual(report["plane_hashes_checked"],5760)
        self.assertFalse(report["primary_scorer_replayed"] or report["transfer_measured"])
        self.assertEqual([r["first_change"] for r in report["fit"]],[42,None,48,60])

    def test_absent_or_substituted_index(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            for kind in X["PARENTS"]:
                path=Path(tmp)/kind
                path.mkdir()
                package=bind(X["_package"],BANK=Path(tmp))
                with self.assertRaisesRegex(ValueError,"missing or unsafe"):
                    package(kind)
                (path/"index.json").write_bytes(encode({"schema":1}))
                with self.assertRaisesRegex(ValueError,"wrong public digest"):
                    package(kind)

    def test_rebuilt_signed_plan_only(self):
        ctx=X["_parents"](dict(head="a"*40,cutover="f"*64))[0]
        planned=X["registration"](ctx,STAGE,BIN)
        self.assertEqual(planned["parent"]["parent_pin"],X["PARENT_PIN"])
        self.assertEqual(planned["runner"],G["ORIGINAL_RUNNER"])
        with TemporaryDirectory(dir=HERE) as tmp:
            folder=Path(tmp)
            for key in ("stage","stager","runner","build_inputs","jobs","assisted"):
                changed=dict(planned)
                changed[key]=("d"*64 if key not in ("jobs","assisted")
                              else list(reversed(planned["jobs"])) if key=="jobs" else True)
                (folder/"plan.json").write_bytes(encode(changed))
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,"registration drift"):
                    X["replay"](folder,pin(changed),pin({"plan.json":pin(changed)}),None,partial=True)

    def test_top_level_interruption_no_output(self):
        ctx,end,_,report=X["_parents"](dict(head="b"*40,cutover="9"*64))
        self.assertGreater(end,0)
        planned=X["registration"](ctx,STAGE,BIN)
        calls=[]
        class StandIn:
            tok=TOK
            def __init__(self,path,operand):
                calls.append(operand)
            def replay(self,folder,registered,evidence):
                self_case.assertEqual(folder,X["BANK"]/X["FIT"]/"data")
                self_case.assertEqual((registered,evidence),(X["PARENT_PIN"],X["PARENT_EVIDENCE"]))
                return X["lib"]["parse"](report)
        self_case=self
        with TemporaryDirectory(dir=HERE) as tmp:
            folder=Path(tmp)
            name=folder/"absent-synthetic-tokenizer"
            def load(file,want,limit):
                self.assertEqual(file,name)
                self.assertEqual(want,ctx["old"]["inputs"]["tokenizer.json"])
            check=bind(X["replay"],S=dict(S,Study=StandIn),_load=load)
            (folder/"plan.json").write_bytes(encode(planned))
            hashes={"plan.json":pin(planned)}
            pending=check(folder,pin(planned),pin(hashes),name,partial=True,stopped=None)
            self.assertEqual(pending["spent"],0)
            self.assertIsNone(pending["first_failure"])
            marker=dict(plan=pin(planned),index=0,previous=pin(planned))
            (folder/"00.attempt.json").write_bytes(encode(marker))
            hashes["00.attempt.json"]=pin(marker)
            doc=check(folder,pin(planned),pin(hashes),name,partial=False,stopped=True)
            self.assertEqual(doc["first_failure"],dict(index=0,codes=["interrupted"]))
            self.assertIsNone(X["summary"](doc)["full_panel_if_complete"])
            self.assertEqual(len(calls),2)

    def test_fresh_source_framing(self):
        r=G["R"]
        select=r["L"]["select"]
        host,_=select["source"]()
        p=G["REPO"]/"Review"/G["READER"]
        G["check"](p,host["STOCK"][G["READER"]])
        actual=r["reader"](select["prefill"](p.read_text(),32,64))
        cli=G["ORDER"]["table"](G["OLD"])+b'\n        guard env["OS_REQUIRE_POWER"] == "1",'
        old={G["COMMAND"]:cli,G["READER"]:actual.encode(),"sentinel":b"fixed"}
        fresh=G["_edit"](old,ANCHOR)
        self.assertEqual(fresh["sentinel"],old["sentinel"])
        self.assertIn(b'OS_FIT_TRANSFER',fresh[G["COMMAND"]])
        self.assertIn(b"encoded + Data([10])",fresh[G["READER"]])
        for n,a in ANCHOR.items():
            for key in (G["COMMAND"],G["READER"]):
                self.assertEqual(fresh[key].count(a["prompt"].encode()),int(n in X["NAMES"]))
        self.assertNotIn(X["SHORT"].encode(),fresh[G["COMMAND"]])
        with self.assertRaises(ValueError):
            G["_edit"](fresh,ANCHOR)

    def test_no_missing_source_fallback(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            with self.assertRaisesRegex(ValueError,"stock bytes"):
                G["compose"](Path(tmp))
        with self.assertRaisesRegex(ValueError,"wrong fit stage"):
            G["verify_parent_sources"]({},b"{}")


from hashlib import sha256
CAP=X["PREFIX"]
def generator(toy):
    # Only this fake function gets rebound. No original prompt is generated.
    if SIZES!=(N,) or len(CASES)!=1:
        raise AssertionError("wider generation")
    name,=CASES
    toy.calls.append(name)
    row=toy.rows[name]
    case=dict(toy.cases[name],common_tokens=common(row,row if name=="baseline" else []))
    return {"cases":[case]},{case["path"]:encode(row)}


def matching(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


class Provider(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.rows={k:[4]*CAP+[30+i]*(N-CAP) for i,k in enumerate(X["NAMES"])}
        self.data={k:encode(v) if k in X["LF"] else encode(v)[:-1] for k,v in self.rows.items()}
        sha={k:sha256(b).hexdigest() for k,b in self.data.items()}
        self.cases={k:dict(path=f"{N}/{k}.json",name=k,length=N,size=N,project_tokens=CAP,
            common_tokens=N if k=="baseline" else CAP,session="owner" if k=="baseline" else k,
            sha256=sha[k]) for k in X["PROJECT"]}
        for k,(i,seed,doc) in X["STATIONS"].items():
            self.cases[k]=dict(arm="original",index=i,seed=seed,document=doc,split=k.rsplit("_",1)[0],
                               prompt_sha256=sha[k],request_order=list("abcdefgh"),record_starts=list(range(8)))
        prior=dict(NAMES="abcdefgh",records_for_seed=lambda s:(None,range(8)),prompt=self.prompt)
        work=dict(PUBLIC={N:CAP},common=matching,generate=generator)
        x=dict(X,lib=dict(work=work),O=dict(prior=prior))
        self.ctx=dict(anchor={k:dict(prompt=h) for k,h in sha.items()},cases=self.cases)
        self.primary=SimpleNamespace(tok=self,data={(N,"sham"):(self.data["sham"],)})
        self.load=X["_reader"](x,self.ctx,self.primary,bind)

    def prompt(self,tok,n,seed,*,document):
        self.assertIs(tok,self)
        self.assertEqual(n,N)
        role,=[k for k,(_,s,doc) in X["STATIONS"].items() if (seed,document)==(s,doc)]
        self.calls.append(role)
        return self.rows[role],list(range(8))

    def test_restriction(self):
        for name in ("held_out_dictionary","other","original","archive_logbook","chat_short","../chat",None):
            self.assertRaises(ValueError,self.load,name)
        self.assertFalse(self.calls)

    def test_all_roles_exactly_once(self):
        for name in X["NAMES"]:
            prior=len(self.calls)
            self.assertEqual(self.load(name),self.data[name])
            self.assertEqual(self.load(name),self.data[name])
            self.assertEqual(len(self.calls),prior+int(name!="sham"))
        self.assertEqual(self.calls,list(X["ADDED"]))

    def test_wrong_public_prefix(self):
        self.load("agent_a")
        self.rows["chat"][0]=5
        self.assertRaisesRegex(ValueError,"public slice",self.load,"chat")

    def test_unapproved_private_change(self):
        self.rows["agent_b"][-1]=6
        self.assertRaisesRegex(ValueError,"input identity",self.load,"agent_b")

    def test_dictionary_order_and_position(self):
        self.cases["archive_dictionary"]["request_order"].reverse()
        self.assertRaisesRegex(ValueError,"station order",self.load,"archive_dictionary")
        self.assertFalse(self.calls)
        self.cases["held_out_logbook"]["record_starts"][6]=7
        self.assertRaisesRegex(ValueError,"station offsets",self.load,"held_out_logbook")

    def test_no_alternate_seed_or_legacy_role(self):
        self.cases["held_out_logbook"]["seed"]+=1
        self.cases["chat"]["session"]="agent_a"
        self.assertRaises(ValueError,self.load,"held_out_logbook")
        self.assertRaises(ValueError,self.load,"chat")
        self.assertFalse(self.calls)

    def test_sham_trailing_lf(self):
        self.primary.data[N,"sham"]=(self.data["sham"]+b"\n",)
        self.assertRaisesRegex(ValueError,"input identity",self.load,"sham")


if __name__=="__main__":
    unittest.main()
