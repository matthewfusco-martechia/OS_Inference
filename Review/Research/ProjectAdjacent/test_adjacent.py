"""CPU only. Optional --parent PATH reads two frozen Swift text files in memory."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import re
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE/"adjacent.py"))
gen, encode, digest = (study[k] for k in ("gen","encode","digest"))
cases = study["CASES"]
names = study["METHODS"]
parent = None


def fixture():
    results = []
    for pos, geo in cases:
        n, start, m = (pos[k] for k in ("n","start","m"))
        # Make the short path artificially slow. It cannot affect the gate.
        durations = [100, 90 if n==32704 else 200]
        results.append(dict(pos,**geo,phase="full",source=study["SOURCE"],unsupported_checks=13,
            kv_words=(start+m)*2048,short_fallback_words=geo["values"] if n==8192 else 0,
            device="Apple M5 Pro",ram_bytes=48<<30,methods=names,
            warmup_bf16_diff_count=dict.fromkeys(names,0),warmup_nonfinite_count=dict.fromkeys(names,0),
            mlx_active_before=[111]*16,mlx_peak_active=[222]*16,
            trials=[dict(method=names[i],ns=durations[i],bf16_diff_count=0,nonfinite_count=0,
                         mlx_peak_growth_bytes=111) for i in study["ORDER"]]))
    return results


def records(rows,pin):
    raw = b"".join(json.dumps(r).encode()+b"\n" for r in rows)
    clock = dict(registration=pin,elapsed_ns=1000000,wall_ns=1000100,start_power="AC Power",
                 end_power="AC Power",swapouts=0,samples_sha256=digest(raw))
    return raw,clock


def validate(rows):
    return study["summarize"](*records(rows,"a"*64),"a"*64)


class AdjacentTest(unittest.TestCase):
    def test_copy_coverage(self):
        # Address in BF16 words for every vector element of one K or V slab.
        for head in range(8):
            words = {}
            for lane in range(256):
                row, segment = divmod(lane, 8)
                for j in (0,1):
                    src = row*128+2*segment+j
                    dst = row*16+2*segment+j
                    for i in range(8):
                        self.assertNotIn(dst*8+i,words)
                        words[dst*8+i] = head*128+src*8+i
            expected = [r*1024+head*128+c for r in range(32) for c in range(128)]
            self.assertEqual([words[i] for i in range(4096)],expected)
        self.assertEqual((4096+4096)*2,16384)

    def test_uniform_barriers_and_seams(self):
        remainders = set()
        copies = idle = visits = 0
        for pos,_ in cases:
            n,start,m = (pos[k] for k in ("n","start","m"))
            end, shared = start+m, start//32
            remainders.add(end % 32)
            self.assertEqual((m+63)//64,32)
            self.assertLessEqual(shared*32,start)
            self.assertGreater((shared+1)*32,start)
            rows = []
            for pair in range(16):
                outer = min((end+31)//32,(start+(pair+1)*128+31)//32)
                limits = []
                for sg in range(8):
                    q = (2*pair+(sg>>2))*64
                    tm = (sg & 3)*16
                    self.assertLess(q+tm,m)
                    rows.extend(range(q+tm,min(q+tm+16,m)))
                    limit = min((end+31)//32,(start+q+95)//32)
                    limits.append(limit)
                    self.assertEqual(limit,(start+min(q+64,m)+31)//32)
                    self.assertLessEqual(shared,(start+q)//32)
                    live = [b for b in range(shared,outer) if b<limit]
                    self.assertEqual(live,list(range(shared,limit)))
                    for b in live:
                        self.assertLess(b*32,end)
                        # Any complete unmasked slab is visible to the first query.
                        if b < (start+q)//32:
                            self.assertLessEqual((b+1)*32,start+q)
                    self.assertLessEqual(outer-limit,2)
                self.assertEqual(limits,4*[limits[0]]+4*[outer])
                if n==32704:
                    copies += shared*40*39
                    idle += (outer-limits[0])*40*39
                    visits += (outer+limits[0])*40*39
            self.assertEqual(rows,list(range(m)))
        self.assertEqual(remainders,{0,4,8,12,16,20,24,28,31})
        self.assertEqual((copies,idle,visits),(191143680,745680,407693520))

    def test_equal_threshold_and_pair_coverage(self):
        rows = fixture()
        info = validate(rows)
        self.assertTrue(info["advance_to_first_reads"])
        self.assertFalse(info["eligible_for_release"])
        self.assertEqual((info["pairs"],info["trials"]),(144,288))
        self.assertEqual(info["attention_words_per_pass"],188426240)
        self.assertEqual(info["short_fallback_words"],(2048+2048+2047)*5120)
        self.assertEqual(info["kv_words"],602869760)
        self.assertEqual(study["ROUNDS"].count([0,1]),4)
        self.assertEqual(study["ROUNDS"].count([1,0]),4)
        # Move the second middle sample by one ns. A partial long result
        # cannot be rescued by any number of improved short results.
        chosen = [t for t in rows[-1]["trials"] if t["method"]=="adjacent"]
        for t in chosen[4:]:
            t["ns"] += 1
        self.assertFalse(validate(rows)["advance_to_first_reads"])

    def test_short_long_and_warmup_numerics(self):
        for edit in [lambda r:r[0]["trials"][0].update(bf16_diff_count=1),
                     lambda r:r[1]["trials"][-1].update(nonfinite_count=1),
                     lambda r:r[3]["warmup_nonfinite_count"].update(adjacent=1),
                     lambda r:r[-1]["warmup_bf16_diff_count"].update(resident=7)]:
            rows = fixture()
            edit(rows)
            report = validate(rows)
            self.assertFalse(report["exact"])
            self.assertFalse(report["advance_to_first_reads"])
            self.assertEqual(len(report["failures"]),1)

    def test_invalid_data(self):
        for edit in [lambda r:r.pop(), lambda r:r.reverse(), lambda r:r[2].update(source="a"*64),
                     lambda r:r[1].update(short_fallback_words=0), lambda r:r[0].update(unsupported_checks=12),
                     lambda r:r[3].update(kv_words=1),lambda r:r[4].update(seed=0),
                     lambda r:r[5].update(capacity=32704),lambda r:r[6]["trials"].pop(),
                     lambda r:r[7]["trials"].append(r[7]["trials"].pop(0)),
                     lambda r:r[8]["trials"][0].update(method="adjacent"),
                     lambda r:r[9]["trials"][1].update(ns=True),
                     lambda r:r[10]["trials"][1].update(ns=10**8),
                     lambda r:r[11]["trials"][1].update(nonfinite_count=False),
                     lambda r:r[-1]["trials"][1].update(mlx_peak_growth_bytes=0)]:
            rows = fixture()
            edit(rows)
            with self.assertRaises(ValueError):
                validate(rows)
        pin = "4"*64
        raw, clock = records(fixture(),pin)
        for changes in [dict(swapouts=1),dict(swapouts=False),dict(end_power="Battery Power"),
                        dict(wall_ns=999999999),dict(registration="5"*64),dict(samples_sha256=pin)]:
            with self.assertRaises(ValueError):
                study["summarize"](raw,dict(clock,**changes),pin)
        bad = raw.replace(b'{"n":',b'{"n": 8192, "n":',1)
        with self.assertRaises(ValueError):
            study["summarize"](bad,dict(clock,samples_sha256=digest(bad)),pin)
        for token in (b"NaN",b"1e999",b"-Infinity"):
            bad = raw.replace(b'"ns": 100',b'"ns": '+token,1)
            with self.assertRaises(ValueError):
                study["summarize"](bad,dict(clock,samples_sha256=digest(bad)),pin)

    def test_journal(self):
        manifest = json.loads(study["JOURNAL"])
        self.assertEqual(manifest["generator"],digest((HERE/"sources.py").read_bytes()))
        self.assertEqual(manifest["scripts"],gen["SCRIPTS"])
        self.assertEqual(manifest["parent_inputs"],gen["BASE"])
        self.assertEqual(manifest["source"],study["SOURCE"])
        self.assertEqual(manifest["group"],[32,8,1])
        self.assertEqual(manifest["shared_bytes"],16384)
        self.assertEqual(manifest["rounds"],study["ROUNDS"])
        self.assertEqual(len(study["OBJECTS"]),22)
        with self.assertRaises(ValueError):
            study["layout"](dict(manifest,shared_bytes=8192),"b"*64,study["OBJECTS"])
        with self.assertRaises(ValueError):
            study["layout"](manifest,"b"*64,dict(study["OBJECTS"],injected="e"*64))

    def test_source(self):
        if parent is None:
            self.skipTest("Use --parent sourcem5attnl to reconstruct the frozen source")
        files = study["generated"](parent)
        extra = files["M5AdjacentSource.swift"].decode()
        control = files[gen["HEADER"]].decode()
        body = extra[extra.index("void oscilla_q_adjacent("):]
        suffix = body[body.index("  const int pairLimit"):body.index("  // Normalize output")]
        head = body[:body.index("  const int pairLimit")]
        self.assertEqual(head.count("threadgroup_barrier(mem_flags::mem_threadgroup)"),2)
        self.assertEqual(body.count("threadgroup_barrier(mem_flags::mem_none)"),3)
        self.assertEqual(head.count(".template load<T, 128, 1>(shared"),2)
        self.assertEqual(suffix.count("if (liveTile)"),2)
        self.assertLess(suffix.index("if (liveTile)"),suffix.index("threadgroup_barrier"))
        self.assertGreater(suffix.rindex("if (liveTile)"),suffix.index("threadgroup_barrier"))
        self.assertEqual(body.count("NAXFrag_t::mma("),4)
        self.assertEqual(body.count("Stile.template row_reduce<SumOp>"),2)
        self.assertEqual(body.count("Stile.template row_reduce<MaxOp>"),2)
        self.assertEqual(control[control.index("  // Normalize output"):],
                         extra[extra.index("  // Normalize output"):])
        # The same sequence of arithmetic and mask statements survives.
        original = control[control.index(gen["FIRST"]):]
        sequence = r"(?m)^\s*(.*(?:frag_at\(|mma\(|row_reduce<|row_bin_op<|exp2\(|fg\[loc\]|id < TD;|ik < TK;|id < TV;).*)$"
        self.assertEqual(re.findall(sequence,original),re.findall(sequence,body))
        swift = files["M5Adjacent.swift"]
        self.assertIn(b"M5AttentionNext.convert(mode,",swift)
        self.assertIn(b"threadGroup: (32, 8, 1)",swift)
        self.assertIn(b"maxThreadgroupMemoryLength >= 16 * 1024",swift)
        self.assertIn(b'grid: (16 * 32, 40 * 8, 1)',swift)
        self.assertIn(b'module-cache-path "$PWD/$bin/modules"',files["build.sh"])
        self.assertEqual(files["manifest.json"],study["JOURNAL"])
        for key in gen["BASE"]:
            self.assertEqual(files[key],(parent/key).read_bytes())
        with self.assertRaises(ValueError):
            gen["source"](control.replace(gen["EDGE"],"changed edge"))

    def test_registered_replay(self):
        manifest = json.loads(study["JOURNAL"])
        plan = study["layout"](manifest,"b"*64,study["OBJECTS"])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            root = out/"records"
            root.mkdir()
            pin = digest(encode(plan))
            raw,clock = records(fixture(),pin)
            (root/"plan.json").write_bytes(encode(plan))
            (root/"samples.jsonl").write_bytes(raw)
            (root/"clock.json").write_bytes(encode(clock))
            result = study["replay"](out,pin)
            self.assertTrue(result["advance_to_first_reads"])
            self.assertEqual(result,study["replay"](out,pin,result["evidence_sha256"]))
            for p,e in [(pin,"1"*64),("2"*64,None)]:
                with self.assertRaises(ValueError):
                    study["replay"](out,p,e)
            # Preserve the original evidence digest outside the untrusted input.
            changes = fixture()
            changes[-1]["trials"][-1]["ns"] += 1
            altered, new_clock = records(changes,pin)
            (root/"samples.jsonl").write_bytes(altered)
            (root/"clock.json").write_bytes(encode(new_clock))
            with self.assertRaises(ValueError):
                study["replay"](out,pin,result["evidence_sha256"])
            link = root/"samples.jsonl"
            link.rename(out/"real")
            link.symlink_to(out/"real")
            with self.assertRaises(ValueError):
                study["replay"](out,pin)
            link.unlink()
            (out/"real").rename(link)
            (root/"clock.json").write_bytes(encode(clock))
            with self.assertRaises(ValueError):
                study["replay"](out,pin)
            (root/"samples.jsonl").write_bytes(raw)
            changed = deepcopy(plan)
            changed["gate"]["minimum_pct"] = 5
            (root/"plan.json").write_bytes(encode(changed))
            with self.assertRaises(ValueError):
                study["replay"](out,digest(encode(changed)))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    parent = parser.parse_args().parent
    unittest.main(argv=["test_adjacent.py"])
