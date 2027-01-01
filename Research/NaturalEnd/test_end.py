"""Synthetic source fragments and records only."""
from pathlib import Path
import json
import runpy
import struct
import unittest

HERE = Path(__file__).resolve().parent
O = runpy.run_path(str(HERE/'observer.py'))
V = runpy.run_path(str(HERE/'verify.py'))
sha,check = V['sha'],V['check']


def packet(n=28):
    ids = list(range(1,n))+[151645]
    cursor = 32704+n-1
    raw = dict(token_ids=ids,finish='eos',callback_ns=list(range(1,n+1)),
               native_active_rows=cursor,active_kv={'final':{'active_tokens':cursor}})
    stdout = json.dumps(raw).encode()
    marker = b'synthetic marker'
    binary = sha(b'synthetic executable identity')
    words = [n,n-1,n-1,cursor,1,1]
    events = []
    for i,t in enumerate(ids):
        words.extend([i,t,int(i<n-1),i,i])
        events.append({'id':t,'ordinal':i,'continue':i<n-1,'submitted':i,'completed':i})
    blob = struct.pack('<326I',*(words+[0]*(326-len(words))))
    record = dict(schema='fit-end-v1',binary=binary,attempt=sha(marker),stdout=sha(stdout),
                  events=events,submitted=n-1,completed=n-1,prefix_rows=cursor,
                  drained=True,termination='callback_eos')
    witness = json.dumps(record).encode()
    return dict(words=blob,witness=witness,words_sha=sha(blob),witness_sha=sha(witness),
                binary_sha=binary,marker=marker,stdout=stdout,forced_ids=ids+[9]*(64-n))


def mutate(p,i,value):
    words = list(struct.unpack('<326I',p['words']))
    words[i] = value
    p['words'] = struct.pack('<326I',*words)
    p['words_sha'] = sha(p['words'])


def fragments():
    src = {O['CLI']:O['DISABLED'].encode()+b'\n'}
    for key,old,_ in O['_changes']():
        src[key] = src.get(key,b'')+old.encode()+b'\n'
    return src


class Source(unittest.TestCase):
    def test_edits(self):
        files = fragments()
        before = O['inventory'](files)
        out = O['_apply'](files)
        self.assertEqual(before,O['inventory'](files))
        self.assertEqual(before,'47b7719156cb3da978e9f800b7ad96d6f645238a5ecc1434e1d768ec7c263cfb')
        self.assertEqual(O['inventory'](out),'51384471c486f92200e21bf31d842fbf1e8cb8ebf8df50e160a0cec95b4936fc')
        self.assertEqual(len(out),5)
        cpp = out[O['ENGINE']]
        self.assertEqual(cpp.count(b'm->fitEnd = {};'),4)
        self.assertEqual(cpp.count(b'emit(context,'),1)
        self.assertEqual(cpp.count(b'!observe('),2)
        self.assertLess(cpp.index(b'w[0] >= 64'),cpp.index(b'emit(context,'))
        self.assertLess(cpp.index(b'emit(context,'),cpp.index(b'ordinal * 5'))
        self.assertLess(cpp.index(b'gpu.finish();'),cpp.index(b'm->prefix.size()'))
        self.assertEqual(out[O['READER']].count(b'osc_fit_take_end('),1)
        self.assertIn(b'return (generated, reused, words)',out[O['SESSION']])
        cli = out[O['CLI']]
        self.assertIn(O['DISABLED'].encode(),cli)
        self.assertLess(cli.index(b'throw ActiveKV.Failure.history // FIT_END_TRANSPORT_DISABLED'),
                        cli.index(b'FileHandle.standardOutput'))

    def test_reject_drift(self):
        files = fragments()
        self.assertRaises(ValueError,O['overlay'],files)
        for key in files:
            for changed in (b'',files[key]*2):
                self.assertRaises(ValueError,O['_apply'],{**files,key:changed})
        key = O['CLI']
        self.assertRaises(ValueError,O['_apply'],{**files,key:files[key].replace(O['DISABLED'].encode(),b'')})


class Evidence(unittest.TestCase):
    def test_control(self):
        for n in (2,28,56,64):
            self.assertEqual(check(**packet(n)),dict(checked_events=n,credit=False,launch_allowed=False))

    def test_capped_cursor(self):
        p = packet()
        ids = json.loads(p['stdout'])['token_ids']
        def confirms(history):
            cap = min(len(ids)-1,len(history))
            return cap==len(ids)-1 and history[:cap]==ids[:cap]
        self.assertTrue(confirms(ids[:-1]))
        self.assertTrue(confirms(ids))
        self.assertTrue(confirms(ids[:-1]+[99]))
        self.assertFalse(confirms(ids[:-2]))
        mutate(p,3,32704+len(ids))
        self.assertRaisesRegex(ValueError,'native cursor',check,**p)

    def test_counts_and_drain(self):
        for i,value in [(0,65),(1,28),(2,26),(3,32730),(4,0),(5,2),(325,1)]:
            p = packet()
            mutate(p,i,value)
            self.assertRaises(ValueError,check,**p)

    def test_emissions(self):
        for i,value in [(6,1),(7,9),(8,0),(9,1),(10,1),(143,1)]:
            p = packet()
            mutate(p,i,value)
            self.assertRaisesRegex(ValueError,'emission',check,**p)

    def test_limit(self):
        p = packet(64)
        mutate(p,5,0)
        self.assertRaisesRegex(ValueError,'terminal',check,**p)
        p = packet(64)
        mutate(p,-3,1)
        self.assertRaisesRegex(ValueError,'emission',check,**p)

    def test_packet(self):
        for key in ('words_sha','witness_sha','binary_sha','marker','stdout','forced_ids'):
            p = packet()
            p[key] = [7]*64 if key=='forced_ids' else sha(b'other') if key.endswith('_sha') else p[key]+b' '
            self.assertRaises(ValueError,check,**p)

    def test_sidecar(self):
        for change in ('duplicate','type','order','stop'):
            p = packet()
            w = json.loads(p['witness'])
            if change=='type':
                w['events'][0]['continue'] = 1
            if change=='order':
                w['events'].reverse()
            if change=='stop':
                w['termination'] = 'limit'
            b = json.dumps(w).encode()
            p['witness'] = b'{"drained":false,'+b[1:] if change=='duplicate' else b
            p['witness_sha'] = sha(p['witness'])
            self.assertRaises(ValueError,check,**p)

    def test_wrong_stop(self):
        for i,t in ((-1,151643),(-1,33),(1,151645),(1,151643)):
            p = packet()
            raw = json.loads(p['stdout'])
            raw['token_ids'][i] = p['forced_ids'][i%28] = t
            p['stdout'] = json.dumps(raw).encode()
            self.assertRaisesRegex(ValueError,'first stop',check,**p)


if __name__ == '__main__':
    unittest.main()
