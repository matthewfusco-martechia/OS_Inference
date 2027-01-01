"""Offline end-to-end exercise of the first handoff using invented IDs."""
import ast
import copy
import hashlib
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
import unittest

HERE = Path(__file__).resolve().parent
binding = Box(**runpy.run_path(str(HERE / 'binding.py')))
retention = Box(**runpy.run_path(str(HERE / 'retention.py')))
records = runpy.run_path(str(HERE.parent / 'NaturalReceiver' / 'records.py'))
pack, pin, need = binding.pack, binding.pin, binding.need


def digest(data):
    return hashlib.sha256(data).hexdigest()


def public_inputs(scope):
    # Extract only the original verification body. Supply in-memory fake parents.
    source = (HERE.parent / 'FitTransferRetry' / 'verify.py').read_bytes()
    need(digest(source) == 'de777d36608cf52d1e31786db11f77b4715766da56796e46ef29ebc310c8a21e',
         'source drift')
    method, = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == 'inputs']
    exec(compile(ast.Module([method], []), '<public check>', 'exec'), scope)
    return scope['inputs']


class Case(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.local, self.external = root / 'worker', root / 'witness'
        for path in self.local, self.external:
            path.mkdir(mode=0o700)
        self.key = ('forced-00', pin('cutover'), pin('previous'), '12345')
        self.checked = []
        self.sub = dict(head='a' * 40, cutover=self.key[1])
        self.trust = dict(subject=self.sub, binding=pin('binding'))
        self.reference = {name: pack([i] * 32704).removesuffix(b'' if 1 <= i <= 4 else b'\n')
                          for i, name in enumerate(binding.NAMES)}
        self.files = dict(self.reference)
        self.hashes = {f'32704/{name}': digest(data) for name, data in self.reference.items()}
        self.plan = dict(jobs=[dict(name=name, mode=mode, index=3*i+k)
                          for i, name in enumerate(binding.NAMES)
                          for k, mode in enumerate(('off', 'shadow', 'fit'))])
        self.events = [dict(action='identity', subject=self.sub, tokenizer_after=pin('tokenizer')),
                       dict(action='build', status=dict(pin=pin('build'))),
                       dict(action='register', record=dict(binding=self.trust['binding']),
                            status=dict(pin=pin('registration')), plan=self.plan)]
        self.study = Box(expected=copy.deepcopy(self.plan), _request=self.request)
        self.owner = Box(d=self.local, sub=copy.deepcopy(self.sub), ctx=dict(study=self.study),
                         binding=self.trust['binding'], tokenizer=object())
        self.tokenizer = self.owner.tokenizer
        self.context = dict(old=dict(inputs={'tokenizer.json': pin('tokenizer')}),
                            operand=dict(pin='test', evidence='test'), anchor={})
        fake = Box(replay=lambda *a, **kw: 'test parent')
        x = dict(NAMES=binding.NAMES, _load=self.load, digest=digest,
                 _parents=lambda _: (self.context, 0, [], 'test parent'),
                 _reader=lambda *a: self.reference.__getitem__, _report=lambda r: r,
                 BANK=root, FIT='fit', OPERAND='operand', PARENT_PIN='pin',
                 PARENT_EVIDENCE='fake', S=dict(Study=lambda *a: fake))
        self.public = dict(X=x, R=dict(register=lambda _: self.plan),
                           inputs=public_inputs(dict(X=x, G=dict(prompts=lambda _: self.hashes),
                                                     require=need)))
        self.handoffs = 0
        self.keep, self.spend = self.pair()

    def pair(self):
        return retention.simulated_pair(self.local, self.external, records,
                                        binding.commitment, self.project)

    def project(self, *key):
        need(key == self.key, 'different request')
        return copy.deepcopy((self.trust, self.events))

    def request(self, job):
        self.checked.append(job['name'])
        return self.files[job['name']]

    def load(self, value, expected, limit):
        need(value is self.tokenizer and expected == pin('tokenizer') and limit == 64 << 20,
             'tokenizer')
        self.checked.append('tokenizer')

    def compare(self, *args):
        return self.events[2]['record'], {}, dict(next_index=0)

    def audit(self, *args):
        return dict(state='pending', at='forced-00', reason='prefix ends here',
                    forced_verified=0, natural_verified=0, launch_allowed=False,
                    additional_credit=0)

    def once(self, join, *events):
        def check(design, inputs):
            need(design == self.plan and inputs == self.hashes, 'replay')
        return check

    def prefix(self, anchor):
        trust, events, second = self.spend(*self.key)
        need(second == anchor, 'crossed commitment')
        return binding.first(self.owner, self.public, self.compare, self.audit,
                             self.once, None, trust=trust, events=events,
                             previous=self.key[2], request=self.key[3], anchor=second)

    def call(self, prefix):
        prefix(self.owner.d, self.owner.sub, self.events[1]['status'],
               self.events[2]['status'], [], self.owner.ctx)
        self.handoffs += 1

    def test_complete_synthetic_replay(self):
        anchor = self.keep(*self.key)[2]
        prefix = self.prefix(anchor)
        self.call(prefix)
        self.assertEqual(self.checked, ['tokenizer']*2 + list(binding.NAMES) + ['tokenizer'])
        with self.assertRaises(ValueError):
            self.call(prefix)
        self.assertEqual(self.handoffs, 1)
        with self.assertRaises(FileExistsError):
            self.pair()[1](*self.key)

    def test_framing_even_when_all_synthetic_digests_agree(self):
        def amend(case, name, data):
            case.files[name] = case.reference[name] = data
            case.hashes['32704/' + name] = digest(data)
        for name in binding.NAMES:
            with self.subTest(name=name):
                original = self.files[name]
                data = original.rstrip(b'\n') if original.endswith(b'\n') else original + b'\n'
                amend(self, name, data)
                # Isolate only the inner guard. No durable file is consumed here.
                trust, events = self.project(*self.key)
                prefix = binding.first(self.owner, self.public, self.compare, self.audit,
                                       self.once, None, trust=trust, events=events,
                                       previous=self.key[2], request=self.key[3],
                                       anchor=binding.commitment(*self.key, trust, events))
                with self.assertRaisesRegex(ValueError, 'framing'):
                    self.call(prefix)
                self.assertEqual(self.handoffs, 0)
                amend(self, name, original)
                with self.assertRaisesRegex(ValueError, 'spent'):
                    self.call(prefix)

    def test_tokenizer_change_during_owner_reads(self):
        def changed(job):
            raw = self.request(job)
            if job['index'] == 18:
                self.owner.tokenizer = object()
            return raw
        self.study._request = changed
        prefix = self.prefix(self.keep(*self.key)[2])
        with self.assertRaisesRegex(ValueError, 'tokenizer changed'):
            self.call(prefix)
        self.assertEqual(self.handoffs, 0)

    def test_source_change_during_owner_reads(self):
        def changed(job):
            raw = self.request(job)
            if job['index'] == 18:
                self.study.expected.update(cursor=10)
            return raw
        self.study._request = changed
        prefix = self.prefix(self.keep(*self.key)[2])
        with self.assertRaisesRegex(ValueError, 'registration history'):
            self.call(prefix)
        self.assertEqual(self.handoffs, 0)

    def test_claim_before_failure(self):
        anchor = self.keep(*self.key)[2]
        self.events[1]['status']['pin'] = pin('changed')
        with self.assertRaises(ValueError):
            self.prefix(anchor)
        with self.assertRaises(FileExistsError):
            self.pair()[1](*self.key)
        self.assertEqual(self.handoffs, 0)

    def test_independent_spend(self):
        self.keep(*self.key)
        self.spend(*self.key)
        (self.local / 'spent').unlink()
        with self.assertRaises(FileExistsError):
            self.pair()[1](*self.key)

    def test_crossed_anchor(self):
        self.keep(*self.key)
        with self.assertRaises(ValueError):
            self.prefix(pin('other'))
        self.assertEqual(self.handoffs, 0)

    def test_request(self):
        for position, bad in enumerate(('forced-01', 'x', '0'*64, '１２３')):
            key = list(self.key)
            key[position] = bad
            with self.assertRaises(ValueError):
                self.keep(*key)

    def test_distinct_stores(self):
        for path in (self.local, self.local/'nested', self.local.parent):
            with self.assertRaises(ValueError):
                retention.simulated_pair(self.local, path, records, binding.commitment, self.project)

    def test_changed_directory(self):
        self.keep(*self.key)
        self.external.rename(self.external.with_name('old'))
        self.external.mkdir(mode=0o700)
        with self.assertRaises(ValueError):
            self.spend(*self.key)

    def test_foreign_permissions(self):
        self.local.chmod(0o755)
        with self.assertRaises(ValueError):
            self.keep(*self.key)


def reject(change):
    def exercise(self):
        anchor = self.keep(*self.key)[2]
        change(self)
        with self.assertRaises((ValueError, OSError)):
            self.call(self.prefix(anchor))
        self.assertEqual(self.handoffs, 0)
        with self.assertRaises(FileExistsError):
            self.spend(*self.key)
    return exercise


for item in binding.NAMES:
    setattr(Case, 'test_changed_' + item, reject(
        lambda case, name=item: case.files.__setitem__(name, b'[0]' + case.files[name])))
for k, change in {
    'partial_claim': lambda case: (case.local / 'claim-12345').write_bytes(b'{'),
    'missing_witness': lambda case: (case.external / 'retained-12345').unlink(),
    'link': lambda case: os.link(case.local/'claim-12345', case.local/'copy'),
    'mode': lambda case: (case.local/'claim-12345').chmod(0o644),
    'other_witness': lambda case: (case.external/'retained-12345').write_bytes(b'{}'),
    'tokenizer': lambda case: setattr(case.owner, 'tokenizer', object()),
    'binding': lambda case: setattr(case.owner, 'binding', pin('elsewhere')),
    'linefeed': lambda case: case.files.update(sham=case.files['sham']+b'\n'),
    'order': lambda case: case.public['X'].update(NAMES=binding.NAMES[::-1]),
    'already_spent': lambda case: setattr(case, 'audit', lambda *_: dict(state='spent')),
    'changed_parent': lambda case: case.reference.update(sham=b'[]'),
    'changed_plan': lambda case: case.study.expected.update(cursor=1)
}.items():
    setattr(Case, 'test_' + k, reject(change))


if __name__ == '__main__':
    unittest.main()
