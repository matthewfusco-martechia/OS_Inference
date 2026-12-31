"""Source and synthetic arithmetic only. No compiler, socket, subprocess or device."""
from pathlib import Path
import sys,struct,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference as r

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host,cls.metal=[s.decode() for s in r.sources(Path.cwd())]
        cls.tile,cls.ideal=r.fixture(16,Path.cwd())
        cls.second,cls.wide=r.fixture(5120,Path.cwd())

    def test_pins(self):
        self.assertEqual(r.sha(self.host.encode()),r.HOST)
        self.assertEqual(r.sha(self.metal.encode()),r.CONTROL)
        self.assertIn('kernel void reference(',self.metal)
        self.assertNotIn('relay_',self.host+self.metal)
        self.assertNotIn('newLibraryWithSource',self.host)
        self.assertEqual(self.host.count('dispatch(queue,'),1)
        self.assertIn('dispatch(queue,ref,1,1,32,{{x},{w},{fp},{y},{prefix}},shape);',self.host)
        self.assertIn('newLibraryWithURL:',self.host)
        self.assertIn('load(d,lib,@"reference",32)',self.host)
        self.assertIn('const U shape[]={rows,S,k,1}',self.host)
        self.assertIn('length:16 atIndex:binds.size()==5?5:6',self.host)
        self.assertNotIn('@TILE_SHA@',self.host)
        self.assertNotIn('#pragma once',self.host)
        for pin in (r.INPUT,r.X,r.W):
            self.assertIn(','.join(map(str,bytes.fromhex(pin))),self.host)
        self.assertIn('x.digest()==xSHA && w.digest()==wSHA',self.host)
        self.assertIn('fwrite(prefix.data<U>(),1,prefix.n,stdout)==prefix.n',self.host)
        self.assertIn('prefix(d,panels*bytes)',self.host)

    def test_protocol(self):
        checks=['fread(','hash==expected',"barrier(fd,'R','G')",'MTLCreateSystemDefaultDevice()',
                'verify(true);','dispatch(queue,','verify(false);','fwrite(','!fflush(stdout)',
                'finite(prefix.data<U>()','"last carry"','casts(fp.data<U>()',"barrier(fd,'D','E')",
                'verify(false);']
        offset=0
        for text in checks:offset=self.host.index(text,offset)+len(text)
        self.assertEqual(self.host.count('fwrite('),1)
        for text in ('SO_NOSIGPIPE','MSG_DONTWAIT','poll(&event,1,1500)','event.revents==POLLIN',
                     'fd>2','SOCK_STREAM','OS_QUERY_TILE_FD','strcmp(argv[2],"--barrier")',
                     'strcmp(argv[1],"16") && strcmp(argv[1],"5120")','z->verify()',
                     'same(dst,original+r*D,k*sizeof(H)','same(dst,packed+r*16,16*sizeof(H)',
                     'offset:guard+arg.offset','(z->b.gpuAddress+guard)%guard==0'):
            self.assertIn(text,self.host)
        self.assertNotIn('printf("{',self.host)

    def test_shape(self):
        self.assertEqual(len(self.tile),1536)
        for k,expected in ((16,9216),(5120,1152512)):
            sizes=[16*k*2,32*k*2,2048,1024,(k//16)*2048]
            self.assertEqual(sum(sizes)+5*512,expected)
            self.assertTrue(all(size%256==0 for size in sizes))
            for stride,rows,start in ((k,16,0),(k,32,256)):
                # Repack the known tile into the selected row pitch, then gather the exact first panel.
                wide=bytearray(stride*rows*2)
                for i in range(rows):
                    src=start*2+i*32
                    wide[i*stride*2:i*stride*2+32]=self.tile[src:src+32]
                packed=b''.join(wide[i*stride*2:i*stride*2+32] for i in range(rows))
                self.assertEqual(packed,self.tile[start*2:start*2+32*rows])

    def test_suffix_and_first_panel(self):
        self.assertEqual(self.tile,self.second)
        self.assertEqual(self.ideal,self.wide[:2048])
        self.assertEqual(self.ideal[:4],bytes.fromhex('a023873d'))
        for k,gold,size in ((16,self.ideal,2048),(5120,self.wide,655360)):
            self.assertEqual(len(gold),size)
            result=r.arithmetic(k,gold,gold)
            self.assertEqual(result['words'],size//4)
            self.assertTrue(result['exact'] and result['finite'])
            self.assertIsNone(result['first'])
            bad=bytearray(gold)
            bad[-1]^=128
            result=r.arithmetic(k,bytes(bad),gold)
            self.assertFalse(result['exact'])
            self.assertEqual(result['different_words'],1)
            self.assertEqual(result['first'],dict(panel=k//16-1,k_start=k-16,row=15,column=31,
                 captured=bad[-4:][::-1].hex(),expected=gold[-4:][::-1].hex()))

    def test_panel_order(self):
        changed=self.wide[:2048]+self.wide[4096:6144]+self.wide[2048:4096]+self.wide[6144:]
        result=r.arithmetic(5120,changed,self.wide)
        self.assertEqual(result['first']['panel'],1)
        self.assertEqual(result['first']['k_start'],16)
        self.assertGreater(result['different_words'],1)

    def test_full_signed_mismatch(self):
        raw=bytearray(self.wide)
        raw[0]=0x80
        raw[-4:]=struct.pack('<I',0x7fc00000)
        result=r.arithmetic(5120,bytes(raw),self.wide)
        self.assertEqual(result['first'],dict(panel=0,k_start=0,row=0,column=0,
                                               captured='3d872380',expected='3d8723a0'))
        self.assertEqual(result['different_words'],2)
        self.assertEqual(result['nonfinite_words'],1)
        self.assertFalse(result['finite'] or result['exact'])

    def test_bad_blocks(self):
        for k,gold in ((16,self.ideal),(5120,self.wide)):
            for raw in (self.tile,gold[1:],gold+b'x',bytearray(gold)):
                with self.assertRaises(ValueError):r.arithmetic(k,raw,gold)
            with self.assertRaises(ValueError):r.arithmetic(k,gold,bytes(len(gold)))
        for k in (16.0,True,32,0):
            with self.assertRaises(ValueError):r.arithmetic(k,self.ideal,self.ideal)
        with self.assertRaises(ValueError):r.arithmetic(5120,self.ideal,self.ideal)
        with self.assertRaises(ValueError):r.arithmetic(16,self.wide,self.wide)

    def test_drift(self):
        with patch.object(r,'HOST','0'*64),self.assertRaises(ValueError):r.sources(Path.cwd())
        with patch.object(r,'CONTROL','0'*64),self.assertRaises(ValueError):r.sources(Path.cwd())
        with patch.object(r,'ORACLE_SOURCE','0'*64),self.assertRaises(ValueError):r.fixture(5120,Path.cwd())
        with patch.dict(r.PINS,{'RelayRoles/fixture.hpp':'0'*64}),self.assertRaises(ValueError):
            r.fixture(16,Path.cwd())

    def test_no_progress_after_failure(self):
        r.require_previous(16,None,None)
        r.require_previous(5120,self.ideal,r.sha(self.ideal))
        bad=bytes(2048)
        for k,prior,pin in [(16,self.ideal,r.IDEAL),(5120,None,None),(5120,self.ideal,None),
                            (5120,self.ideal,True),(5120,bad,r.IDEAL),(5120,bad,r.sha(bad)),
                            (5120,self.wide,r.WIDE)]:
            with self.assertRaises(ValueError):r.require_previous(k,prior,pin)

if __name__=='__main__':unittest.main()
