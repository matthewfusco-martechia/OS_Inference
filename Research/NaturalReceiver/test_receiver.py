import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/'receiver.py'))
sha,enc,check = R['sha'],R['canonical'],R['prefix']
test = HERE.parent/'NaturalEnd/test_end.py'
R['need'](sha(test.read_bytes())=='3225915bde4909b48b6a56ed0de959c44afc97b13d41fcd4a3bf283752eacbaf','fixture')
sample = runpy.run_path(str(test))['packet']


def fixture(n=2, repeat=False, extra_row=False):
    files,packets,pins = {},[],[]
    source,binary,build = [sha(t) for t in (b'synthetic source',b'synthetic executable identity',b'receiver genesis')]
    previous = build
    for i in range(n):
        p = sample()
        marker = enc(dict(index=i,source=source,binary=binary,phase='natural'))
        challenge = bytes([1 if repeat else i+1])*32
        packet = (enc(['outer',i]),marker,enc(['receipt',i]),enc(['log',i]),p['stdout'])
        packets.append(packet)
        outer,_,receipt,log,stdout = packet
        pre = sha(enc(dict(schema='end-pre-v1',action=f'natural-{i:02}',previous=previous,
                           marker=sha(marker),challenge=challenge.hex())))
        pins.append(pre)
        w = json.loads(p['witness'])
        w['attempt'] = sha(marker)
        words = p['words']
        if extra_row:
            w['prefix_rows'] += 1
            words = words[:12]+w['prefix_rows'].to_bytes(4,'little')+words[16:]
        witness = enc(w)
        frame = b'FITEND01'+bytes.fromhex(pre)+bytes.fromhex(sha(stdout))+words
        delivery = enc(dict(schema='end-delivery-v1',precommit=pre,frame=sha(frame),
                            witness=sha(witness),outer=sha(outer),receipt=sha(receipt),
                            telemetry=sha(log),stdout=sha(stdout)))
        previous = sha(delivery)
        for k,b in [('challenge',challenge),('frame',frame),('witness',witness),('delivery',delivery)]:
            files[f'{i:02}.{k}'] = b
    return dict(files=files,packets=packets,refs=[sample()['forced_ids'] for _ in range(21)],
                build=build,source=source,binary=binary,commitments=pins,receiver_tail=previous)


class Test(unittest.TestCase):
    def test_replay(self):
        for n in (1,2,21):
            data = fixture(n)
            for _ in range(2):
                self.assertEqual(check(**data),dict(checked=n,launch_allowed=False,credit=False))

    def test_repeated_challenge(self):
        self.assertRaisesRegex(ValueError,'challenge reuse',check,**fixture(repeat=True))

    def test_prior_frame_even_with_same_stdout_and_words(self):
        data = fixture()
        files = data['files']
        self.assertEqual(files['00.frame'][40:],files['01.frame'][40:])
        files['01.frame'] = files['00.frame']
        self.assertRaisesRegex(ValueError,'frame binding',check,**data)

    def test_packet_replacement(self):
        for j in range(5):
            data = fixture()
            packet = list(data['packets'][1])
            packet[j] += b' '
            data['packets'][1] = tuple(packet)
            self.assertRaises(ValueError,check,**data)

    def test_partial_and_reordered(self):
        data = fixture()
        data['packets'].reverse()
        self.assertRaisesRegex(ValueError,'attempt identity',check,**data)
        for key in fixture()['files']:
            data = fixture()
            del data['files'][key]
            self.assertRaisesRegex(ValueError,'file coverage',check,**data)
        data = fixture()
        data['files']['02.frame'] = b'orphan'
        self.assertRaises(ValueError,check,**data)

    def test_seals(self):
        for key in ('receiver_tail','source','binary','build'):
            data = fixture()
            data[key] = sha(b'other')
            self.assertRaises(ValueError,check,**data)
        data = fixture()
        data['commitments'][0] = sha(b'foreign')
        self.assertRaises(ValueError,check,**data)

    def test_malformed_delivery(self):
        for key in ('01.delivery','01.frame','01.challenge','01.witness'):
            for change in (lambda b:b[:-1],lambda b:b+b):
                data = fixture()
                data['files'][key] = change(data['files'][key])
                self.assertRaises(ValueError,check,**data)

    def test_fully_linked_extra_row(self):
        self.assertRaisesRegex(ValueError,'native cursor',check,**fixture(extra_row=True))


if __name__=='__main__':
    unittest.main()
