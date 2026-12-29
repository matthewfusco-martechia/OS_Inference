"""No launch or model. Use published IDs and synthetic in-memory current-row receipts."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
V,D,O,R,digest,encode,parse = (S[k] for k in ("V","D","O","R","digest","encode","parse"))
T = O["trusted"](HERE.parent/"ProjectDigitChoice/test_study.py",
                 "cede562c2c19f02fda1eeea0fa03c5aa1633da2e8dd30a5f68cfd2a82e6a26ca")
BANK = T["BANK"]
PRIOR = V["historical"](BANK)
OLD = BANK["anchors"]["k32"]
BINARY = {"k32":T["BINS"]["k32"]}
CHECK_SOURCE = False


def sha(obj):
    return digest(encode(obj))


def observed(ids):
    if ids[48]==OLD[48]:
        return deepcopy(PRIOR["record"])
    vote = ids[48]
    scores = {t:0x3fff if t==151645 else 0x3f00 for t in R["CHOICES"]}
    scores[vote] = 0x4000
    rows = [[t,b,sum(z>b for z in scores.values()),list(scores.values()).count(b)] for t,b in scores.items()]
    return dict(index=48,step=47,ring=2,witness=[32751,32752,2**32-1,0,vote,ids[47],vote],
                cpu_argmax=vote,finite=151936,selected=rows,bands=[0]*6+[151936-13],
                outside_first=0,outside_max=0x3e00,payload_sha256=sha(rows))


def fixture(i,kind="recover"):
    row = T["synthetic"](0)
    candidate = i==2
    ids = list(PRIOR["full"] if candidate and kind in ("recover","wrong") else OLD)
    if candidate and kind=="wrong":
        ids[50] = 15 if ids[50]!=15 else 16
    a = deepcopy(BANK["earlier"])
    changed = candidate and kind!="no_effect"
    if changed:
        a["final"] = T["cache"]("k32")["final"]
    layers = []
    for j in range(40):
        x = int(changed and j>4)
        y = int(changed and j>=4)
        layers.append(dict(packed=sha(["pack",x,j]),live=sha(["live",x,j]),query=sha(["q",x,j]),
                           attention=sha(["att",y,j]),distinct=[15,8],
                           changed_slots=40 if y else 0,changed_words=201*y))
    mode = S["MODES"][i]
    header = V["prefix"]([sha(["prefix",t]) for t in range(240)])
    mark = dict(mode=mode,selector=i,position=32751,consumed=ids[47],blocks=256,prefix=header,
                layers=layers,checked_slots=409600 if i else 0,observed_shadow=81920 if i else 0,
                observed_bf16=81920 if candidate else 0,shadow_diffs=0)
    row.update(token_ids=ids,active_kv=a,prompt_ids=None,text=None,choice=dict(schema=2,mode=mode,
               prompt_sha256=V["P"],bytes=V["BYTES"],mlx_prefill_peak_bytes=600,current=mark,
               records=[observed(ids)]))
    return row


class Trial(S["Study"]):
    def __init__(self):
        self.lib,self.tok = O["lib"],T["Alphabet"]()
        # All ones is expressly unauthorized in the unmodified validator.
        self.data = {(32704,"original"):(encode([1]*32704)[:-1],None,None,None)}
        self.attach(deepcopy(BANK))
        self.after = 0

    def describe(self,job,row,proc):
        return super().describe(job,dict(row,prompt_ids=None),proc)


class Data:
    """In-memory marker, result and trace bytes. The pinned primary scanner handles them."""
    def __init__(self):
        self.study = Trial()
        self.root = self
        self.plan = self.study.plan(BINARY)
        raw = encode(self.plan)
        self.pin = self.previous = digest(raw)
        self.files = {"plan.json":raw}

    def is_dir(self): return True
    def is_symlink(self): return False
    def iterdir(self): return map(Path,self.files)
    def __truediv__(self,name): return Path(name)

    def write(self,path,raw):
        if path.name in self.files:
            raise ValueError("started")
        self.files[path.name] = raw

    def read(self,path,pin=None):
        raw = self.files[path.name]
        if pin is not None and digest(raw)!=pin:
            raise ValueError("unsealed")
        return raw

    def add(self,i,kind="recover",edit=None):
        def change(row,t):
            row.update(fixture(i,kind),prompt_ids=[1]*32704)
            if edit:
                edit(row,t)
        with patch.dict(T["G"],write=self.write):
            T["Test"].add(self,i,change)

    def replay(self,pin=None,partial=False):
        # The repeated call uses the same inherited, pinned chain scanner.
        with patch.dict(S["C"]["scan"].__globals__,read=self.read):
            return self.study.replay(self,self.pin,pin,partial)


class Test(unittest.TestCase):
    def test_public_controls_and_timing(self):
        self.assertEqual(PRIOR["full"][:48],OLD[:48])
        self.assertEqual((PRIOR["full"][48],OLD[48]),(220,151645))
        self.assertEqual(PRIOR["decision"]["space_minus_best_stop"]["raw"],-3.375)
        self.assertEqual(V["receipt"](fixture(0),"off")["prior_rows"],32751)
        self.assertEqual(V["receipt"](fixture(1),"shadow")["changed_reads"],[0,0])
        with self.assertRaises(ValueError):
            V["receipt"](dict(fixture(0),prompt_ids=[1]*32704),"off")

    def test_matched_success_and_pin(self):
        d = Data()
        for i in range(3):
            d.add(i)
        v = d.replay()
        self.assertEqual(v,d.replay(v["evidence_sha256"]))
        self.assertTrue(v["complete"] and v["scored"])
        self.assertFalse(v["timing_eligible"] or v["release_qualified"] or v["eligible_for_unseen"])
        r = v["cases"][2]["result"]
        self.assertTrue(r["exact_recovery"])
        self.assertEqual((r["first_changed_id"],r["first_changed_attention"]),(48,4))
        self.assertEqual(r["changes"]["official"],dict(gained=["Elm"],lost=[]))
        with self.assertRaisesRegex(ValueError,"evidence drift"):
            d.replay("f"*64)

    def test_scored_failures(self):
        for kind,why in (("stop","no_space"),("no_effect","unchanged_attention"),
                         ("wrong","not_exact_through_stop")):
            d = Data()
            for i in range(3): d.add(i,kind)
            r = d.replay()
            self.assertTrue(r["scored"] and not r["complete"])
            self.assertEqual(r["status"],"scored_negative")
            self.assertIn(why,r["failures"][0]["codes"])
            self.assertEqual(r["cases"][2]["result"]["unchanged_stop_falsifies_local_sufficiency"],
                             kind=="stop")

    def test_unsafe_shadow_or_arm(self):
        for i,edit in ((0,dict(selector=1)),(1,dict(shadow_diffs=1)),(1,dict(blocks=1024)),
                       (1,dict(blocks=128)),(2,dict(observed_bf16=0)),(2,dict(checked_slots=0)),
                       (2,dict(consumed=0)),(2,dict(position=32750))):
            v = fixture(i)
            v["choice"]["current"].update(edit)
            with self.assertRaises(ValueError):
                V["receipt"](v,S["MODES"][i])
        for i in (0,1):
            v = fixture(i)
            v["choice"]["current"]["layers"][5].update(changed_slots=1,changed_words=3)
            with self.assertRaises(ValueError):
                V["receipt"](v,S["MODES"][i])

    def test_no_continuation_after_control_loss(self):
        for mutation,code in (
            (lambda row,t:row["token_ids"].__setitem__(63,19),"archived_ids"),
            (lambda row,t:row["choice"]["records"][0].update(payload_sha256="5"*64),"archived_logits"),
            (lambda row,t:row.update(active_kv=T["cache"]("k32")),"archived_k32_state"),
            (lambda row,t:row.update(resident_bytes=12<<30),"high_water")):
            d = Data()
            d.add(0,edit=mutation)
            report = d.replay()
            self.assertIn(code,report["failures"][0]["codes"])
            self.assertEqual(report["pending"],[1,2])
            self.assertEqual(report["status"],"invalid")
            d.add(1)
            with self.assertRaisesRegex(ValueError,"continued after failure"):
                d.replay()

    def test_earlier_state_and_locality(self):
        for mutation,code in (
            (lambda x:x.update(prefix=V["prefix"]([sha(i) for i in range(240)])),"earlier_rows"),
            (lambda x:x["layers"][4].update(live="1"*64),"changed_input_before_effect"),
            (lambda x:x["layers"][4].update(changed_slots=0,changed_words=0),"off_column_effect")):
            d = Data()
            d.add(0)
            d.add(1)
            d.add(2,edit=lambda r,t:mutation(r["choice"]["current"]))
            v = d.replay()
            self.assertEqual(v["status"],"invalid")
            self.assertIn(code,v["failures"][0]["codes"])

    def test_partial_and_spent(self):
        d = Data()
        d.add(0)
        self.assertEqual(d.replay(partial=True)["pending"],[1,2])
        with self.assertRaisesRegex(ValueError,"unfinished"):
            d.replay()
        d.files["01.attempt.json"] = encode(dict(index=1,plan=d.pin,previous=d.previous))
        self.assertEqual(d.replay()["failures"],[dict(index=1,codes=["interrupted"])])
        with self.assertRaisesRegex(ValueError,"started"):
            d.add(1)

    def test_job_and_load_guards(self):
        d = Data()
        self.assertEqual(d.plan["jobs"][0]["prompt_file_sha256"],V["P"])
        self.assertEqual([j["mode"] for j in d.plan["jobs"]],["off","shadow","bf16"])
        self.assertEqual(len(parse(S["inputs"](d.plan["objects"]))["objects"]),20)
        with self.assertRaises(ValueError):
            S["inputs"](d.plan["objects"][:-1])
        d.plan["jobs"][2]["name"] = "sham"
        d.files["plan.json"] = encode(d.plan)
        d.pin = digest(d.files["plan.json"])
        with self.assertRaisesRegex(ValueError,"plan drift"):
            d.replay()
        for update in (dict(swapouts=1),dict(power_end="Battery Power"),
                       dict(before={"cpu_idle_pct":[40,80],"gpu_busy_pct":16})):
            d = Data()
            d.add(0,edit=lambda r,t:t.update(update))
            with self.assertRaises(ValueError):
                d.replay()

    def test_only_registered_selector(self):
        # The nested launch hook must remove the old variable and reject
        # unrelated selectors, with no actual operating-system process.
        proxy = SimpleNamespace(Popen=lambda command,*,env:env)
        self.assertIs(S["capture"].__globals__["subprocess"].Popen,S["invoke"])
        self.assertIs(S["run"].__globals__["g"]["capture"],S["capture"])
        self.assertIs(S["main"].__globals__["run"],S["run"])
        with patch.dict(S["invoke"].__globals__,subprocess=proxy):
            for mode in S["MODES"]:
                env = dict(OS_CHOICE_MARGIN=mode,OS_REQUIRE_POWER="1")
                self.assertEqual(S["invoke"]([],env=env),
                                 dict(OS_CURRENT_ROW=mode,OS_REQUIRE_POWER="1"))
            for edit in (dict(OS_CURRENT_ROW="off"),dict(OS_CHOICE_MARGIN="other"),
                         dict(OS_REQUIRE_POWER="0")):
                with self.assertRaises(ValueError):
                    S["invoke"]([],env=dict(env,**edit))

    def test_nonlocal_id_and_prefix_digest(self):
        d = Data()
        d.add(0)
        d.add(1)
        d.add(2,edit=lambda r,t:r["token_ids"].__setitem__(1,18))
        bad = d.replay()
        self.assertEqual(bad["status"],"invalid")
        self.assertIn("earlier_id_change",bad["failures"][0]["codes"])
        row = fixture(2)
        row["choice"]["current"]["prefix"]["planes"][0] = "b"*64
        with self.assertRaises(ValueError):
            V["receipt"](row,"bf16")

    def test_layout(self):
        self.assertEqual(311296+40*98304+16384,V["BYTES"])
        for b in (64,128,256):
            self.assertLessEqual(10304+40*b,98304//4)
            self.assertLessEqual(2*10240+40*b,40*1024)
            self.assertEqual(32751%b,b-17)
            allowed = [slot for slot in range(40*b) if slot%b==32751%b]
            self.assertEqual(len(allowed),40)
        self.assertEqual((32751*48640,33792*48640),(1593008640,1643642880))

    def test_render(self):
        if not CHECK_SOURCE:
            self.skipTest("optional pinned source check")
        st = runpy.run_path(str(HERE/"stage.py"))
        f,raw = st["render"]()
        self.assertEqual(digest(raw),S["STAGE"])
        old,_ = st["source"]()["render"]("k32")
        a,b = [data[st["METAL"]].decode() for data in (old,f)]
        def block(src,start,end):
            pos = src.index(start)
            return src[pos:src.index(end,pos)]
        for start,end in (("dispatch(append4","const bool share"),("dispatch(pass2",";"),
                          ("proj(l.out","if (snapshots && step ==")):
            self.assertEqual(block(a,start,end),block(b,start,end))
        header = f[st["HEADER"]].decode()
        prior = old[st["HEADER"]].decode()
        self.assertTrue(header.startswith(prior.split(')metal";')[0]))
        tail = prior[prior.rindex("#pragma clang loop unroll(full)",0,prior.index("float score = simd_sum(dot(q[i]")):
                     prior.index(')metal";')]
        self.assertEqual(header.count(tail),2)
        self.assertIn("step == 47 && p->currentMode",b)
        self.assertIn("if (snapshots && step == 47)",b)
        self.assertIn("copy(p->currentMode == 2 ? 2*span : 0, false)",b)
        self.assertIn("copy(0, true)",b)
        self.assertEqual(b.count("[b copyFromBuffer:"),5)
        self.assertIn("rows == n + 47",f[st["READER"]].decode())
        self.assertEqual(parse(raw)["prompts"],{"32704/original":V["P"]})


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--check-source",action="store_true")
    options,rest = p.parse_known_args()
    CHECK_SOURCE = options.check_source
    unittest.main(argv=[__file__,*rest])
