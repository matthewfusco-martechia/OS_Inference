import runpy,struct,unittest
from hashlib import sha256
from pathlib import Path
r=runpy.run_path(str(Path(__file__).with_name('review.py')))
s=r['S'];arena=r['ARENA']
def sample(late=70,extra=0,pipeline=20):
    h=[257,10,2048,5120,17408,arena,6,10,10,30,50,50+pipeline,5000,0,32768,0,20,30,
       32,1024,18432,32,512,0,arena,arena]+[0]*6
    buf=bytearray(2304)
    prev=5000
    for i,arm in enumerate(r['ORDER']):
        duration=100 if not arm else late if i in (4,8) else 70
        g=1+i/1000
        row=[i,arm,(128,32)[arm],prev+2,prev+4,prev+10,prev+16,prev+duration,prev+duration+4,
             prev+duration+10,0,0,arena,arena+extra*arm,arena,arena]
        prev=row[9]
        struct.pack_into('<16Q',buf,256+128*i,*row)
        struct.pack_into('<dd',buf,256+128*i+80,g,g+(duration-20)*1e-9)
    h[13]=prev+25
    struct.pack_into('<32Q',buf,0,*h)
    ids=[sha256(bytes([i])).digest() for i in range(24)]
    ids[12]=bytes.fromhex(r['UNIT']);ids[4]=ids[3];ids[13]=ids[2];ids[14:]=[ids[11]]*10
    buf[1536:]=b''.join(ids)
    return bytes(buf),sha256(buf[1536:1696]).hexdigest()

class Test(unittest.TestCase):
    def test_source(self):
        b=s['material']()
        self.assertEqual(len(b),14898)
        self.assertEqual(arena,761077504)
        self.assertIn(b'argc!=8',b)
        self.assertIn(b'argv[6],"'+s['CORRECTED'].encode(),b)
        for q in [b'@"frozen"',b'@"service_local"',b'@"cooperative_down"',b'@"reference"',b'@"activate"']:
            self.assertEqual(b.count(q),1)
        self.assertEqual(b.count(b'setup(frozen,'),2)
        self.assertIn(b'0,1, 0,1, 1,0, 0,1, 1,0',b)
        self.assertEqual([s['STAGED'],s['CAST'],s['CONTROL'],'d'*64,s['FROZEN']],list(s['libraries']('d'*64)))
        with self.assertRaises(ValueError):s['libraries'](s['DOWN_SOURCE'])
        loop=b[b.index(b'constexpr U order[]='):b.index(b'h[25]=')]
        keys=[b'poison257(out)',b't[4]=now257()',b'[queue commandBuffer]',b't[5]=now257()',
              b'[enc setComputePipelineState:',b'[cmd commit]',b't[6]=now257()',b'[cmd waitUntilCompleted]',
              b't[7]=now257()',b'cmd.GPUStartTime',b't[8]=now257()',b'same(out.data(),y.data()',b'audit();',b't[9]=now257()']
        self.assertEqual([loop.index(k) for k in keys],sorted(loop.index(k) for k in keys))
    def test_account(self):
        wire,pin=sample()
        with self.assertRaises(ValueError):r['review'](wire)
        z=r['_check'](wire,pin)
        self.assertEqual(z['orders']['BA']['delta_sum_ns'],-60)
        self.assertEqual(z['measured_sum_delta_ns'],-120)
        self.assertEqual(z['all_ten_with_both_setups_delta_ns'],-150)
        self.assertEqual(z['disposition'],'hold_for_independent_review')
        self.assertFalse(z['speed_credit'] or z['eligible'])
        for t in z['samples']:self.assertEqual(sum(t['phase_ns'].values()),t['elapsed_ns'])
    def test_losses(self):
        for kw in (dict(late=110),dict(late=100),dict(extra=1),dict(pipeline=100)):
            result=r['_check'](*sample(**kw))
            self.assertEqual(result['disposition'],'stop')
            self.assertFalse(result['speed_credit'])
    def test_conflict(self):
        wire,pin=sample()
        for data in (wire[:-1],wire+b' ',bytearray(wire)):
            with self.assertRaises(ValueError):r['_check'](data,pin)
        for offset in [1536+i*32 for i in range(24) if i<5 or i>=11]:
            x=bytearray(wire);x[offset]^=1
            with self.assertRaises(ValueError):r['_check'](bytes(x),pin)
        for index,value in ((0,258),(5,100),(7,9),(20,0),(23,16),(26,1),(32+1,1),(32+2,32),
                 (32+5,0),(32+10,0),(32+13,0),(32+11,0x7ff0000000000000),(32+16+3,2)):
            x=bytearray(wire);struct.pack_into('<Q',x,8*index,value)
            with self.assertRaises(ValueError):r['_check'](bytes(x),pin)
if __name__=='__main__':unittest.main()
