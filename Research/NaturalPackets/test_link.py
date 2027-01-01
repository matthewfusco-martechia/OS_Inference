"""Synthetic collector packets joined to the public journal. No execution or admission."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest
import tempfile

HERE = Path(__file__).resolve().parent


def pinned(path, expected):
    if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('source drift')
    return runpy.run_path(str(path))


S = pinned(HERE/'seam.py','d154a02660e19a4203364c5910eec50e66a7e32a860ae09a249f410f841e73dd')
T = pinned(HERE.parent/'NaturalLifetime/tail.py',
           'b9abd2b0c72140496e1d3a917b16c391b8e5f5e9c686795ce3bd45b65ca4b689')
enc, sha, need = S['encode'], S['sha'], S['need']
C, L = T['C'], T['L']
BINDING = dict(phase='natural',source=L['sample'](0)['source'],binary=L['sample'](0)['binary'],
               **{k:sha(k.encode()) for k in ('design','plan','evidence','outer')})
START = dict(primary=sha(enc(BINDING)),outer=sha(b'synthetic outer build'),receiver=L['sample'](0)['build'])


def marker(i, previous):
    return enc(dict(BINDING,index=i,previous=previous,name='synthetic',mode=('off','shadow','fit')[i%3]))


def history(data):
    return C['history'](data,L['BUILD'],L['ORIGIN'])


def checked(data, retained, count):
    report = S['audit'](data, count=count, retained=retained, prior=START, marker_for=marker,
                        trusted=L['ORIGIN'], build=L['BUILD'])
    need(report['launch_allowed'] is report['credit'] is False, 'scope')
    return report['heads']


def panel(n, crossing=None, *, framed=True):
    """Rebuild every downstream synthetic seal, including the EOS witness and precommit."""
    data, loads = T['fixture'](n)
    retained = []
    prior = START.copy()
    files = data['files']
    for i, (_, _, old, raw, stdout) in enumerate(data['packets']):
        if crossing and i==1:
            target, source = crossing
            prior[target] = prior[source]
        attempt = marker(i,prior['primary'])
        receipt = enc(dict(attempt=json.loads(attempt),trace=json.loads(old)['trace'],result={'synthetic':True}))
        terminal = sha(receipt)
        # Produce fresh synthetic stdout. Do not edit retained packet bytes.
        stdout = json.dumps(json.loads(stdout)).encode() + (b'\n' if framed else b'')
        events = list(map(json.loads,raw.splitlines()))
        for row in events:
            if 'raw_sha256' in row:
                row.update(raw_sha256=sha(stdout),raw_bytes=len(stdout),terminated=framed)
            if 'stdout' in row:
                row['stdout'] = sha(stdout)
        events[-1] = dict(terminal=terminal)
        log = b''.join(map(enc,events))
        supervisor = b'accuracy99 '+terminal.encode()+b'\n'
        action, request = f'natural-{i:02}', str(101+i)
        claim = dict(action=action,previous=prior['outer'])
        outer = enc(dict(claim,file=action+'.supervisor-'+request,observations=action+'.log',
                         exit=0,stdout=sha(supervisor),log=sha(log),terminal=terminal))
        evidence = dict(request=request,claimed=enc(claim),terminal=terminal,outer_pin=sha(outer),
                        supervisor=supervisor,notice=b'accuracy99',load_bytes=loads[i])
        retained.append(evidence)
        data['packets'][i] = (outer,attempt,receipt,log,stdout)
        k = f'{i:02}.'
        pre = sha(C['precommit'](i,prior['receiver'],attempt,files[k+'challenge'],data))
        data['commitments'][i] = pre
        frame = files[k+'frame']
        files[k+'frame'] = b'FITEND01'+bytes.fromhex(pre)+bytes.fromhex(sha(stdout))+frame[72:]
        witness = json.loads(files[k+'witness'])
        files[k+'witness'] = enc(dict(witness,attempt=sha(attempt),stdout=sha(stdout)))
        link = json.loads(files[k+'delivery'])
        files[k+'delivery'] = enc(dict(link,precommit=pre,stdout=sha(stdout),frame=sha(files[k+'frame']),
                                      witness=sha(files[k+'witness']),outer=sha(outer),
                                      receipt=terminal,telemetry=sha(log)))
        data['receiver_tail'] = sha(files[k+'delivery'])
        prior = dict(primary=terminal,outer=sha(outer),receiver=data['receiver_tail'])
    return data,tuple(retained)


class Links(unittest.TestCase):
    def setUp(self):
        self.first,self.evidence = panel(1)
        self.accepted = checked(self.first,self.evidence,1)
        self.assertEqual(len(set(self.accepted.values())),3)
        self.assertEqual(len(self.first['packets'][0][3].splitlines()),28)

    def test_pair(self):
        data,evidence = panel(2)
        self.assertEqual(len(data['packets'][1][3].splitlines()),30)
        self.assertEqual(history(data)[:2],history(self.first))
        second = checked(data,evidence,2)
        self.assertEqual(len(set(self.accepted.values()) | set(second.values())),6)

    def crossed(self,target,source,reason):
        first = self.accepted.copy()
        data,evidence = panel(2,(target,source))
        self.assertEqual(data['packets'][0],self.first['packets'][0])
        if target!='receiver':
            # Correctly resealed wrong primary/outer predecessors pass receiver-only replay.
            self.assertEqual(len(history(data)),4)
        with self.assertRaisesRegex(ValueError,reason):
            self.accepted = checked(data,evidence,2)
        self.assertEqual(self.accepted,first)

    def test_primary_outer(self): self.crossed('primary','outer','primary identity')
    def test_primary_receiver(self): self.crossed('primary','receiver','primary identity')
    def test_outer_primary(self): self.crossed('outer','primary','claim')
    def test_outer_receiver(self): self.crossed('outer','receiver','claim')
    def test_receiver_primary(self): self.crossed('receiver','primary','precommit')
    def test_receiver_outer(self): self.crossed('receiver','outer','precommit')


    def test_reverify_previous_evidence(self):
        data, retained = panel(3)
        for key in ['terminal','outer_pin','claimed','load_bytes','supervisor']:
            damaged = dict(retained[0])
            damaged[key] = sha(b'bad') if type(damaged[key]) is str else b'bad'
            with self.assertRaises(ValueError):
                checked(data,(damaged,*retained[1:]),3)

    def test_producer_specific_framing(self):
        bare, retained = panel(21,framed=False)
        wrapped, current = panel(21)
        self.assertEqual(len(history(bare)),42)
        for i in range(21):
            self.assertFalse(bare['packets'][i][-1].endswith(b'\n'))
            self.assertEqual(bare['packets'][i][-1]+b'\n',wrapped['packets'][i][-1])
            k = f'{i:02}.frame'
            self.assertEqual(len(wrapped['files'][k]),1376)
            self.assertEqual(bare['files'][k][72:],wrapped['files'][k][72:])
        self.assertRaisesRegex(ValueError,'producer framing',checked,bare,retained,21)
        self.assertEqual(checked(wrapped,current,21)['receiver'],wrapped['receiver_tail'])

    def test_count(self):
        data, retained = panel(2)
        for n in (False,1,3,22):
            self.assertRaises(ValueError,checked,data,retained,n)
        self.assertRaises(ValueError,checked,data,retained[::-1],2)
        self.assertRaises(ValueError,checked,data,retained[:1],2)

    def test_new_roots(self):
        data, retained = panel(2)
        for k in START:
            with self.assertRaises(ValueError):
                S['audit'](data,count=2,retained=retained,prior=dict(START,**{k:sha(b'other')}),
                           marker_for=marker,trusted=L['ORIGIN'],build=L['BUILD'])


class Trial(T['Example']):
    """Exercise the existing journal with the alternative receipt shape."""
    def __init__(self, folder, n, crossing=None):
        super().__init__(folder)
        self.rows = [panel(i+1,crossing) for i in range(n)]

    def claim(self, i):
        self.calls.append(i)
        data, _ = self.rows[i]
        return data['packets'][i][1], data['files'][f'{i:02}.challenge']

    def measure(self, i, pin):
        data, _ = self.rows[i]
        need(pin == data['commitments'][i], 'precommit identity')
        return data['packets'][i][2:]

    def finish(self, i, inner):
        data, _ = self.rows[i]
        return data['packets'][i][0], data

    def primary(self, i, observed):
        expected, retained = self.rows[i]
        checked(observed, retained, i+1)
        need(observed == expected, 'synthetic primary')
        return True


class Journal(unittest.TestCase):
    def create(self, n, crossing=None):
        d = tempfile.TemporaryDirectory(dir=L['HERE'])
        self.addCleanup(d.cleanup)
        return Trial(Path(d.name), n, crossing)

    def test_full_journal(self):
        t = self.create(21)
        self.assertEqual(t.run(21), dict(observations=21, launch_allowed=False, credit=False))
        data, retained = t.rows[-1]
        last = checked(data,retained,21)
        records = history(data)
        self.assertEqual(len(records),42)
        self.assertEqual(t.calls, list(range(21)))
        with C['J']['Journal'](t.folder/'journal',L['ORIGIN'],records) as reader:
            self.assertEqual(reader.read(), records)
        L['custody'](t.folder,data,records)
        self.assertEqual(last['receiver'],sha(records[-1]))

    def test_keep_pending(self):
        for label in START:
            for other in set(START)-{label}:
                t = self.create(3,(label,other))
                with self.assertRaises(ValueError):
                    t.run(3)
                self.assertEqual(t.calls,[0,1])
                self.assertEqual([f.name for f in (t.folder/'tails').iterdir()],['0'])
                self.assertTrue((t.folder/'journal'/'02').is_file())
                self.assertFalse((t.folder/'journal'/'03').exists())

    def test_no_reentry_after_missing_confirmation(self):
        t = self.create(3)
        saved = t.write
        t.write = lambda i, anchor: anchor if i==1 else saved(i,anchor)
        with self.assertRaisesRegex(ValueError,'tail coverage'):
            t.run(3)
        self.assertEqual(t.calls,[0,1])
        self.assertTrue((t.folder/'journal'/'03').is_file())
        self.assertFalse((t.folder/'journal'/'04').exists())
        with self.assertRaises((FileExistsError, ValueError)):
            t.run(3)
        self.assertEqual(t.calls,[0,1])


if __name__=='__main__':
    unittest.main()
