from pathlib import Path
import runpy,unittest
from hashlib import sha256
from struct import pack

here=Path(__file__).resolve().parent
x=runpy.run_path(str(here/'explain.py'))
public=here.parent/'CausalPV/oracle.py'
assert sha256(public.read_bytes()).hexdigest()=='0b99cfe50f79dc2f2eaf25ee82ea5aedfe0a3acb21a812195f702c252767705e'
oracle=runpy.run_path(str(public))

def planes(c,role):
    # Independent by construction. All ordinary groups have scale 1 and bias -8.
    codes,scales,biases=(bytearray(8*9728*n) for n in (64,4,4))
    end=(c+1)*2048
    for h in range(8):
        head=h*9728
        row=bytearray([0x88]*64)
        row[0]=row[32]=0xf0
        if role=='V':row[33]+=h
        codes[head*64:(head+end)*64]=row*end
        scales[head*4:(head+end)*4]=pack('<HH',0x3f80,0x3f80)*end
        biases[head*4:(head+end)*4]=pack('<HH',0xc100,0xc100)*end
        if role=='K':
            i=head+2047
            codes[i*64+32:i*64+64]=bytes([0xf0,0xb9])+b'\xbb'*30
            scales[i*4+2:i*4+4]=pack('<H',0x3e8c)
            biases[i*4+2:i*4+4]=pack('<H',0xc040)
            if c:
                for j in (1,2):
                    b=(i+j)*64
                    codes[b+1:b+3]=bytes([0x88+16*j,0x88+17*j])
        else:
            codes[(head+2046)*64+1]=0x8a
            if c:codes[(head+2049)*64+1]=0x8c
    for name,plane in zip('CSB',(codes,scales,biases)):
        yield c,role+name,bytes(plane)

def fixture():
    stream=oracle['blocks']()
    for c in (0,1):
        q,k,v=next(stream),next(stream),next(stream)
        yield c,'Q',q
        yield c,'liveK',k[-x['LIVE']:]
        yield c,'liveV',v[-x['LIVE']:]
        yield c,'denseK',k
        yield c,'denseV',v
        yield c,'context',b''.join(oracle['context'](i) for i in range(c*2048,(c+1)*2048))
        for side in ('K','V'):yield from planes(c,side)

def early(i,g,c,t):
    if (c,t)!=(1,'denseK'):return g
    row=bytearray(g[x['LIVE']-2048:x['LIVE']])
    for h in range(8):
        row[h*256+130:(h+1)*256]=pack('<HH',0x3f8c,0xbf08)+bytes(122)
    return g[:x['LIVE']-2048]+row+g[x['LIVE']:]

class Test(unittest.TestCase):
    def test_wire(self):
        out=x['_scan'](fixture(),lambda i,g,c,t:g)
        self.assertTrue(out['exact'])
        self.assertEqual(out['history_K']['counts']['after_bias'],504)
        self.assertEqual(out['contexts_exact'],[True,True])
    def test_early(self):
        out=x['_scan'](fixture(),early)
        self.assertEqual(out['different'],[[1,'denseK']])
        self.assertEqual(out['history_K']['counts']['before_bias'],504)
        self.assertTrue(out['history_K']['change_in_zero_query_channels_only'])
        self.assertEqual(out['active_exact'],[True,True])
        self.assertEqual(out['contexts_exact'],[True,True])
        self.assertEqual(out['stock_sha'],'6659d3d63c8e6abbc06aa918621e45a62ebda8837322cd7cce76509244a21c48')
        self.assertEqual(out['input_sha'],'a2f7be90a4728f79f0784ba0c17db4fdfcfc1a6e468733881f86cceca2ff16e5')
        self.assertEqual(out['context_relation'][1],'zero_weight_key_change')
    def test_mixed(self):
        def mixed(i,g,c,t):
            if t=='context': return g[:-1]+bytes([g[-1]^1])
            if (c,t)==(1,'denseK'):
                j=x['LIVE']-2048+130
                return g[:j]+pack('<H',0x3f8c)+g[j+2:]
            return g
        out=x['_scan'](fixture(),mixed)
        self.assertEqual(out['history_K']['pattern'],'mixed')
        self.assertEqual(out['history_K']['counts']['before_bias'],1)
        self.assertEqual(out['context_relation'],['context_drift_same_operands',
                                                   'context_drift_despite_zero_weight_change'])
    def test_damage(self):
        def damage(i,g,c,t):
            if not c:return g
            if t in ('denseK','denseV','context','KC','Q','liveK'):return bytes([g[0]^1])+g[1:]
            if t=='VB':return g[:-1]+b'\x01'
            return g
        out=x['_scan'](fixture(),damage)
        self.assertEqual(out['history_K']['pattern'],'unknown')
        self.assertFalse(out['planes'][6]['prior_unchanged'])
        self.assertFalse(out['planes'][-1]['padding_exact'])
        self.assertTrue(out['planes'][-1]['active_exact'])
        self.assertEqual(out['contexts_exact'],[True,False])
        self.assertEqual(out['active_exact'],[True,False])
        self.assertFalse(out['dense'][2]['live_bound'])
    def test_refuse(self):
        with self.assertRaises(ValueError):x['explain'](b'',stock_sha='bad',expected=[])
        with self.assertRaises(ValueError):x['_scan']([],None)

if __name__=='__main__':unittest.main()
