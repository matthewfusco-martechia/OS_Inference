from pathlib import Path
import runpy,unittest,json,types
HERE=Path(__file__).resolve().parent
c=types.SimpleNamespace(**runpy.run_path(str(HERE/'check.py')))
v=runpy.run_path(str(HERE/'aggregate.py'))

ids=[c.sha(bytes([i])) for i in (0,1,2,3,3)]
vector=''.join(ids)
pin=c.sha(bytes.fromhex(vector))
pins=[c.sha(b'double host'),c.CANDIDATE,c.CONTROL,c.sha(b'double peer'),c.sha(b'double correction')]
wire=(b'R{"ok":true,"roles":7,"rows":2048,"columns_per_tap":96,"prefixes":591396864,'
      b'"coefficients":4620288,"full_words":106954752,"activation_words":71303168,'
      b'"peak_buffer_bytes":1140466688,"dispatches":66,"frozen_words":35651584,'
      b'"activation_ids_sha256":"'+pin.encode()+b'"}\n')
lines=[f'role={r} {label}\n'.encode() for r,mid,last in (
    ('query',1216,5088),('key',480,992),('value',704,992),('output',4768,5088),
    ('gate',5952,17376),('up',7136,17376),('down',3264,5088))
    for label in ('control','stripe=0',f'stripe={mid}',f'stripe={last}','full')]
err=b''.join(lines)

class Tests(unittest.TestCase):
    def test_observation(self):
        r=v['recorded']()
        self.assertEqual(r['guards']['peak_sampled_bytes'],1156121968)
        self.assertEqual(r['summary']['frozen_words'],35651584)
        data=wire.replace(pin.encode(),r['summary']['activation_ids_sha256'].encode())
        self.assertEqual(c.sha(data),r['stdout_sha256'])
        ok=v['replay'](data,err,observed_pins=v['PINS'])
        self.assertEqual(ok['schedule_sha256'],r['schedule_sha256'])
        self.assertFalse(ok['timing_eligible'])
        for x in (None,[],pins,v['PINS'][::-1]):
            with self.assertRaises(ValueError):v['replay'](data,err,observed_pins=x)

    def test_drift(self):
        r=v['recorded']()
        changes={'build':{'commands':2,'shader_rebuilds':1,'host_sha256':'a'*64,'cast_sha256':'f'*64},
                 'guards':{'process_bytes':[0]*8,'swapins_delta':4,'gpu_pct':[0,0,0,16],'sample_offset_s':[1.]*8},
                 'exits':{'child':1,'reap':False,'wrapper':1,'independent':None},
                 'summary':{'dispatches':65,'activation_ids_sha256':'0'*64,'frozen_words':1}}
        for key,fields in changes.items():
            for k,val in fields.items():
                with self.subTest(key=key,k=k),self.assertRaises(ValueError):
                    v['validate'](r|{key:r[key]|{k:val}})
        for k in ('service','attention','model','timing','full_mlx'):
            with self.assertRaises(ValueError):v['validate'](r|{k:True})

    def test_wire(self):
        out=c.score(wire,err,pin,pins,observed_pins=pins.copy())
        self.assertTrue(out['raw_wire'])
        self.assertFalse(out['custody_verified'])
        self.assertEqual(out['markers_sha256'],'52dff3ce49aef8add063e3475179dc7d21be42f54ed2715d1796fe421eb95fec')
        self.assertEqual(out['roles'][-1]['prefixes'],213909504)
        self.assertEqual(out['roles'][-1]['full_words'],10485760)
        self.assertEqual(out['roles'][-2]['guarded_bytes'],1084038144)
        self.assertFalse(c.score_record(json.loads(wire[1:]),err,pin,pins)['raw_wire'])
        self.assertEqual(c.verify_plane_ids(vector,pin),ids)

    def test_format(self):
        for bad in [wire[1:],wire[:-1],bytearray(wire),b'R'+wire,wire+b'\n',wire+b'E',
                    wire.replace(b'66,',b'65,'),wire.replace(b'35651584',b'0'),
                    wire.replace(b'true',b'1'),wire.replace(b'"roles":',b'"ok":true,"roles":'),
                    wire.replace(b'2048',b'2048.0')]:
            with self.assertRaises(ValueError):c.score(bad,err,pin,pins)
        for bad in [err+lines[0],b''.join(lines[::-1]),*[err.replace(x,b'') for x in lines]]:
            with self.assertRaises(ValueError):c.score(wire,bad,pin,pins)
        for k,v in json.loads(wire[1:]).items():
            with self.assertRaises(ValueError):
                c.score_record(json.loads(wire[1:])|{k:1 if type(v) is bool else True},err,pin,pins)

    def test_binding(self):
        for i in range(5):
            observed=pins.copy()
            observed[i]=c.sha(b'drift')
            with self.assertRaises(ValueError):c.score(wire,err,pin,pins,observed_pins=observed)
            changed=ids.copy()
            changed[i]=c.sha(b'different')
            with self.assertRaises(ValueError):c.verify_plane_ids(''.join(changed),pin)
        for bad in [pins[:4],pins[::-1],pins[:4]+[pins[3]],pins[:4]+[False],pins[:4]+['0'*64]]:
            with self.assertRaises(ValueError):c.score(wire,err,pin,bad)
        old=vector[:-64]+c.sha(b'failed')
        with self.assertRaises(ValueError):c.verify_plane_ids(old,c.sha(bytes.fromhex(old)))
        with self.assertRaises(ValueError):c.score(wire,err,c.sha(vector.encode()),pins)

if __name__=='__main__':unittest.main()
