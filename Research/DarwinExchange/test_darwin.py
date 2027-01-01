"""Synthetic source, wire and event consistency checks."""
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as Box
import unittest

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'NaturalExchange'


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('source changed')
    return Box(**runpy.run_path(str(path)))


A = checked(HERE/'audit.py', 'e5571cd218570c7dd66a523a7c0836c44fc52753923e5c1d142442b53968cda2')
D = checked(REFERENCE/'audit.py', '2de162353c1568d51b31ba76675fd5e1fba947f1a018eb3fa064136f0a9b1148')
S = checked(HERE/'simulate.py', 'f49a4fb6ac3a8b1fad0860b38783523ede4fa49921f6fd2130ef15ea494f9506')
sha, enc = A.sha, A.enc
ticket, binary = sha(b'example'), sha(b'product')
actions = [[5+i, i] for i in range(5)]


def fixture(fault='separate'):
    times, side = S.replay(A, ticket, binary, actions, fault)
    # These are inert strings in the transcript schema. No compiler or file is accessed.
    commands = [
        dict(argv=['/tool/swiftc','-parse-as-library','-Onone','-j1','-sdk','/tool/sdk',
                   '-module-cache-path','/example/Modules','/example/src/Exchange.swift',
                   '-o','/example/out/exchange'],cwd='/example',products=['out/exchange'],limit=45),
        dict(argv=['/example/out/exchange'],cwd='/example',products=[],limit=5)]
    cmd = sha(enc(commands[1]))
    report = dict(schema='darwin-smoke-279',ticket=ticket,command=cmd,source=A.SWIFT,
                  receiver=A.RX,events=A.EVENTS,binary=binary,times=times,frame_ack=sha(A.FRAME+A.ACK),
                  stdout=sha(A.OUT),stderr=sha(b''),pid=99,generation=json.loads(side)['generation'],
                  session=99,group=99,actions=actions,flags=0x4400,direct=0,reaped=0,group_live=False,
                  cancelled=False,closed=True)

    def row(ns, kind, **data):
        return dict(kind=kind,data=data,ns=ns,utc=ns+123)

    rows = [row(10,'start',index=0,command=sha(enc(commands[0]))),
            row(20,'exit',index=0,status=0,log=sha(b''),products={'out/exchange':binary}),
            row(30,'start',index=1,command=cmd),
            row(times['closed']+1,'exit',index=1,status=0,log=sha(enc(report)),products={})]
    return dict(ticket=ticket,binary=binary,begin=1,trial='/example',swiftc='/tool/swiftc',
                sdk='/tool/sdk',commands=commands,retained=A.FRAME+A.ACK,stdout=A.OUT,stderr=b'',
                adoption=side,adoption_sha256=sha(side),log=b'',rows=rows,transcript=enc(report))


class Review(unittest.TestCase):
    def test_separate(self):
        self.assertFalse(A.check(**fixture())['credit'])

    def test_joint(self):
        self.assertFalse(A.check(**fixture('simultaneous'))['launch_allowed'])

    def test_sources(self):
        self.assertEqual(sha((HERE/'Exchange.swift').read_bytes()), A.SWIFT)
        self.assertEqual(D.vectors(), (A.FRAME+A.ACK,A.OUT,b''))
        reference = D.check_bytes(*D.vectors())
        self.assertEqual(reference['frame'], sha(A.FRAME))
        self.assertEqual(reference['ack'], sha(A.ACK))

    def test_cli(self):
        args = fixture()
        args['commands'][1]['argv'].append('arg')
        with self.assertRaises(ValueError):
            A.check(**args)

    def test_bad_adoption(self):
        args = fixture()
        args['adoption'] += b' '
        with self.assertRaises(ValueError):
            A.check(**args)

    def test_no_write(self):
        with self.assertRaisesRegex(ValueError,'notification'):
            fixture('no_write')

    def test_early(self):
        with self.assertRaisesRegex(ValueError,'early'):
            fixture('early')

    def test_group(self):
        with self.assertRaisesRegex(ValueError,'session'):
            fixture('group')


def veto(key, value):
    def test(self):
        args = fixture()
        doc = json.loads(args['transcript'])
        (doc['times'] if key in doc['times'] else doc)[key] = value
        args['transcript'] = enc(doc)
        args['rows'][-1]['data']['log'] = sha(args['transcript'])
        with self.assertRaises(ValueError):
            A.check(**args)
    return test


for key, value in dict(generation=sha(b'wrong'),session=90,actions=[[7,i] for i in range(5)],
                       direct=False,group_live=True,flags=0x4000,deadline=999,vnode=1,
                       exit_note=1,reaped=1).items():
    setattr(Review,'test_'+key,veto(key,value))

if __name__ == '__main__':
    unittest.main()
