"""Source-only tests. No original prompts, native outputs or trial directories."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import argparse, ast, json, runpy, unittest

HERE = Path(__file__).resolve().parent
I = HERE.parents[1]
if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', type=Path, default=I)
    args, remaining = parser.parse_known_args()
    I = args.root.resolve()
R = I/'Research/FitTransferRetry'
v = runpy.run_path(str(HERE/'veto.py'))


def encode(d): return (json.dumps(d, sort_keys=True, separators=(',', ':'))+'\n').encode()


def pin(d): return sha256(encode(d)).hexdigest()


def source(path, h):
    raw = path.read_bytes()
    v['require'](sha256(raw).hexdigest() == h, 'source')
    return raw

logical = I/'Review/Research/ProjectActiveKV/logical.py'
source(logical, '107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634')
kv = runpy.run_path(str(logical))


def selected(path, h, names, **env):
    tree = ast.parse(source(path, h))
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in names]
    v['require'](len(tree.body) == len(names), 'function selection')
    exec(compile(tree, str(path), 'exec'), env)
    return env


def answer(ctx, tok, name, ids):
    i = ids.index(151645)
    canonical = tokens(ctx['anchor'][name]['target'])
    ok = ids[:i+1] == canonical
    return dict(canonical=ok, exact=ok, correct=len(canonical)//7 if ok else 0, stop_index=i, foreign=False)


def tokens(words): return [220 if c == ' ' else 15+int(c) for c in ' '.join(words)]+[151645]
X = dict(N=32704, NAMES=v['NAMES'], SCHEDULE=[(n, m) for n in v['NAMES'] for m in v['MODES']],
       O=dict(stamp=pin), L=dict(idle=lambda _:None), C=dict(ROUTE={}), LIMIT=12<<30,
       S=dict(bind=lambda f, **kw:f), A=dict(marker=lambda *args:{}), encode=encode,
       _answer=answer, summary=lambda d:d)
retry = selected(R/'retry.py', '2e0f652177a6f9410e233dfac0923b30bb1f316a24b7dad537df72ef03255459',
               {'natural', 'check_panel'}, X=X, V=kv, F=dict(same=v['same'], stamp=pin), N=X['N'],
               sha256=sha256, require=v['require'])
Chain = selected(R/'receipts.py', 'a58e47d86ce4643abe769e9cf785d0f5b30e3779b5e50d22daa54346b290be7c',
               {'resources', '_Chain'}, R=retry, X=X, V=dict(DESIGN=v['DESIGN']), N=dict(gate=lambda *_:None),
               require=v['require'], same=v['same'], pin=pin, json=json)['_Chain']


def cache(prompt, cursor, fit):

    def m(n):
        planes = [pin([prompt, n, i, fit and i not in (0, 3, 4, 5)]) for i in range(240)]
        return v['mark'](prompt, n, planes, {})
    pre = m(32704)
    return dict(schema=1, profile='k32', key=32, value=64, checkpoint=kv['CHECKPOINT'],
                pitch=33792, prompt_sha256=prompt, prefill=pre, prefix_after_decode=pre['sha256'], final=m(cursor))


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = dict(anchor={}, operand=dict(prefill_order='synthetic'))
        cls.doc = dict(plan=pin(1), evidence=pin(2), cases=[], complete=True, retained_questions=6)
        cls.doc.update(first_failure=None, spent=21, retained_fields=32, sentinel_denominator=0, verdict='review_only')
        cls.forced, cls.natural = [], []
        jobs = []
        for i, (name, mode) in enumerate(X['SCHEDULE']):
            p = pin(name)
            words = [str(100000+j) for j in range(4 if 3 <= i < 15 else 8)]
            ids = tokens(words)
            full = ids+[0]*(64-len(ids))
            cls.ctx['anchor'][name] = dict(target=words, prompt=p, ids=full)
            a = cache(p, 32767, mode == 'fit')
            jobs.append(dict(index=i, name=name, mode=mode, prompt_file_sha256=p))
            cls.forced.append(dict(active_kv=a, token_ids=full, native_active_rows=32767,
                                   prompt_ids=None, text=None, reused_tokens=0,
                                   fit_probe=dict(mode=mode, prompt_sha256=p)))
            cls.doc['cases'].append(dict(name=name, mode=mode, index=i, failures=[], state=dict(
                predictions_sha256=pin(full), prefill_sha256=a['prefill']['sha256'], final_sha256=a['final']['sha256'])))
            cursor = 32703+len(ids)
            raw = dict(active_kv=cache(p, cursor, mode == 'fit'), native_active_rows=cursor,
                     forced_evidence=pin(2), prompt_ids=None, text=None, token_ids=ids, finish='eos', reused_tokens=0,
                     resident_bytes=150, phys_footprint_peak_bytes=200, fit_probe=dict(mlx_peak_bytes=100, mode=mode, prompt_sha256=p),
                     callback_ns=list(range(1, len(ids)+1)))
            trace = dict(before=dict(cpu_idle_pct=[81, 89], gpu_busy_pct=9), power='AC Power', swapins=0, swapouts=0,
                       exit=0, elapsed_ns=3000000000, startup_observed=True,
                       samples=[dict(ns=t*10**9, bytes=200) for t in (1, 2)])
            cls.natural.append(dict(result=raw, trace=trace))
        plan = dict(study='fit-transfer-01', registered_cli=dict(k32=pin(6)), jobs=jobs)
        cls.files = {'plan.json':encode(plan)}
        previous = cls.doc['plan'] = pin(plan)
        for i, row in enumerate(cls.forced):
            cls.files[f'{i:02}.attempt.json'] = encode(dict(plan=pin(plan), index=i, previous=previous))
            # Exercise native formatting that does not round-trip through sorted Python JSON.
            cls.files[f'{i:02}.result.json'] = json.dumps(row).encode()
            trace = dict(previous_sha256=previous, index=i, binary_sha256=pin(6), checkpoint_sha256=kv['CHECKPOINT'])
            cls.files[f'{i:02}.trace.json'] = encode(trace)
            previous = pin(trace)
        evidence = pin({k:sha256(b).hexdigest() for k, b in cls.files.items()})
        cls.doc['evidence'] = evidence
        for r in cls.natural:
            r['result']['forced_evidence'] = evidence
        cls.binding = dict(design=v['DESIGN'], phase='natural', plan=pin(plan), evidence=evidence,
                         source=pin(3), binary=pin(4), outer=pin(5))

    def setUp(self):
        self.rows = deepcopy(self.natural)

    def chain(self):
        return Chain(self.ctx, None, self.doc, [r['token_ids'] for r in self.forced], pin(3), pin(4), pin(5))

    def seal(self):
        c = self.chain()
        hashes = []
        for i, r in enumerate(self.rows):
            name, mode = X['SCHEDULE'][i]
            r['attempt'] = dict(index=i, name=name, mode=mode, previous=hashes[-1] if hashes else c.head, **c.binding)
            hashes.append(pin(r))
        return hashes

    def audit(self, pins=None):
        return v['audit'](self.chain(), self.files, self.binding, self.rows, self.seal() if pins is None else pins)

    def gap(self, reason):
        pins = self.seal()
        old = self.chain()
        for r, h in zip(self.rows, pins): status = old.collect(r, h)
        self.assertTrue(status['complete'])
        with self.assertRaisesRegex(ValueError, reason): self.audit(pins)

    def replace_plane(self, i, k, h):
        a = self.rows[i]['result']['active_kv']
        f = a['final']
        f['planes'][k] = h
        a['final'] = v['mark'](a['prompt_sha256'], f['active_tokens'], f['planes'], {})

    def test_prefix(self):
        pins = self.seal()
        self.assertEqual(v['prefix'](self.chain(), self.files, self.binding, self.rows[:3], pins[:3])['checked'], 3)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            v['audit'](self.chain(), self.files, self.binding, self.rows[:20], pins[:20])
        partial = self.files.copy()
        del partial['20.result.json']
        with self.assertRaisesRegex(ValueError, 'forced inventory'):
            v['prefix'](self.chain(), partial, self.binding, self.rows[:3], pins[:3])

    def test_changed_forced_bytes(self):
        for key in ('20.trace.json', '10.result.json', '00.attempt.json', 'plan.json'):
            edited = dict(self.files)
            edited[key] += b' '
            with self.assertRaisesRegex(ValueError, 'forced digest'):
                v['audit'](self.chain(), edited, self.binding, self.rows, self.seal())

    def test_failed_forced(self):
        c = self.chain()
        c.doc = dict(c.doc, first_failure=dict(index=0))
        with self.assertRaisesRegex(ValueError, 'forced gate'):
            v['audit'](c, self.files, self.binding, self.rows, self.seal())

    def test_wrong_binding(self):
        for key in ('design', 'phase', 'source', 'binary', 'outer', 'plan', 'evidence'):
            with self.assertRaisesRegex(ValueError, 'binding'):
                v['audit'](self.chain(), self.files, dict(self.binding, **{key:pin(100)}), self.rows, self.seal())

    def test_failure_receipt(self):
        self.rows[0] = dict(failure='timeout')
        with self.assertRaisesRegex(ValueError, 'failed receipt'):
            self.audit()

    def test_terminal(self):
        pins = self.seal()
        pins[-1] = pin(101)
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.audit(pins)

    def test_design(self):
        raw = source(R/'registration.json', v['DESIGN'])
        design = json.loads(raw)
        self.assertEqual([(j['name'], j['mode']) for j in design['jobs']], X['SCHEDULE'])
        self.assertEqual(sum(j['fields']*j['transfer'] for j in design['jobs']), 32)
        self.assertEqual(design['phases'], ['forced64', 'natural'])

    def test_clean(self):
        self.assertEqual(self.audit(), dict(checked=21, additional_credit=0, launch_allowed=False))

    def test_copy_off_into_fit(self):
        self.rows[5]['result']['active_kv']['final'] = self.rows[3]['result']['active_kv']['final']
        self.gap('fit unchanged')

    def test_layer_zero(self):
        self.replace_plane(5, 3, pin('different V'))
        self.gap('layer zero')

    def test_old_cursor(self):
        self.replace_plane(2, 22, self.forced[2]['active_kv']['final']['planes'][22])
        self.gap('stale plane')

    def test_cross_prompt(self):
        self.replace_plane(5, 22, self.rows[0]['result']['active_kv']['final']['planes'][22])
        self.gap('stale plane')

    def test_wrong_slot(self):
        self.replace_plane(5, 22, self.rows[3]['result']['active_kv']['final']['planes'][23])
        self.gap('stale plane')

    def test_shadow(self):
        self.replace_plane(1, 15, pin('drift'))
        with self.assertRaisesRegex(ValueError, 'shadow drift'): self.audit()

    def test_reordered(self):
        pins = self.seal()
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaisesRegex(ValueError, 'binding'): self.audit([pins[1], pins[0], *pins[2:]])

    def test_stale(self):
        pins = self.seal()
        self.rows[0]['attempt']['outer'] = pin('stale')
        pins[0] = pin(self.rows[0])
        with self.assertRaisesRegex(ValueError, 'binding'): self.audit(pins)

    def test_timeout(self):
        self.rows[0]['trace']['elapsed_ns'] = 360000000001
        with self.assertRaisesRegex(ValueError, 'deadline'): self.audit()

    def test_wrong_stop(self):
        self.rows[0]['result']['token_ids'][-1] = 151643
        with self.assertRaisesRegex(ValueError, 'stream drift'): self.audit()

    def test_lost_last_field(self):
        for i in (5, 20):
            ids = self.rows[i]['result']['token_ids']
            for changed in (ids[:-8]+[151645], ids[:-2]+[16, 151645]):
                with self.assertRaisesRegex(ValueError, 'complete fitted answer'):
                    v['complete'](dict(token_ids=changed+[0]*(64-len(changed))),
                        dict(token_ids=changed, reused_tokens=0, finish='eos'),
                        self.ctx['anchor'][X['SCHEDULE'][i][0]], 'fit')

    def test_unequal_feedback(self):
        raw = deepcopy(self.rows[2]['result'])
        raw['token_ids'][0] += 1
        raw['active_kv']['final']['planes'][3] = pin('allowed when feedback differs')
        v['compare'](self.rows[0]['result'], raw, 'fit')
if __name__ == '__main__': unittest.main(argv=['test_veto.py', *remaining])
