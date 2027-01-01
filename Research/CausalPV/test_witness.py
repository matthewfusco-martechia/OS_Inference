from pathlib import Path
from struct import unpack_from,iter_unpack
import unittest,runpy
from hashlib import sha256
m=runpy.run_path(str(Path(__file__).with_name('witness.py')))
oracle=m['source'](m['HERE']/'oracle.py',m['ORACLE'])

def count_writers(final):
    slots=[bytearray(768) for _ in range(16)]
    for lane in range(32):
        sn=4*((lane&1)+((lane>>2)&2))
        sm=((lane>>1)&3)+((lane>>2)&4)
        if sn==0:
            for row in (sm,sm+8):
                for i in [*range(14),15]:slots[row][i]+=1
        for p in (0,1):
            for i in range(8):
                for start in (16,48,80):
                    slots[sm+8*(i>>2)][start+sn+p*16+i%4]+=1
        for strip in range(4):
            for i in range(16):
                x=sn//2+i%2+8*((i>>1)&3)
                y=sm+8*(i>>3)
                for start in (112,240,368,496):
                    slots[y][start+32*strip+x]+=1
                if final:
                    if strip==x==0:slots[y][14]+=1
                    slots[y][624+32*strip+x]+=1
    return slots

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h,cls.s=(a.decode() for a in m['material']())

    def test_public_identities(self):
        for data,size,pin in (
            (m['plain'](),58723,'9360403e5e4b64d3561dd0702db1cda4796dd42e9a93bf7deabfe97c8598267b'),
            (self.h.encode(),7372,'ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac'),
            (self.s.encode(),86796,'2fd9aeb528c9bab8771579a724c1a90884f87ae72d2b3f89ec86099f20dc2e33')):
            self.assertEqual((len(data),sha256(data).hexdigest()),(size,pin))

    def test_plain(self):
        plain=m['plain']().decode()
        self.assertTrue(self.s.startswith(plain))
        tail=self.s[len(plain):]
        for keyword in ('threadgroup_barrier(', 'simdgroup_barrier(', 'simd_shuffle(', 'simd_all(',
                        'pv.run(', 'fast::exp2(', 'Stile.template row_reduce<SumOp>'):
            self.assertEqual(tail.count(keyword),plain.split("METAL_FUNC void oscilla_q_resident(")[1].count(keyword),keyword)
        for token in ('uint(slot62)*768u + 368u + 128u*ik','rec62[12]','rec62[5]','rec62[15]',
                      'uint(slot62)*768u + 48u','uint(slot62)*768u + 80u','uint(slot62)*768u + 240u'):
            self.assertEqual(tail.count(token),2,token)
        self.assertEqual(tail.count('[[buffer(6)]]'),1)
        with self.assertRaises(ValueError):m['instrument'](b'!'+plain.encode())

    def test_host(self):
        h=self.h
        for anchor in ('fgetc(stdin)==EOF','verifyInput();',"barrier(fd,'R','G');",'MTLCreateSystemDefaultDevice()',
                       '@"witness62.metallib"','@"service_attention",128','@"witness62",128',
                       'inputs(true);','poison(dst)','setBuffer:in[3*chunk+i]->b','MTLSizeMake(32,40,1)',
                       'waitUntilCompleted','!cmd.error','guards();','inputs(false);','run62(0,false);',
                       'run62(1,false);','run62(0,true);','run62(1,true);','fwrite(','fflush(stdout)',
                       "barrier(fd,'D','E');",'guards();','inputs(false);','verifyInput();','output drift'):
            self.assertIn(anchor,h)
            h=h.split(anchor,1)[1]
        for anchor in ('guard=256, limit=160438272','p[j]==0xff && p[guard+n+j]==0xff',
                       'memset(b.contents,0xff,b.length)','p.threadExecutionWidth==32','OS_QUERY_TILE_FD',
                       'argc!=3 || strcmp(argv[1],"witness62") || strcmp(argv[2],"--barrier")'):
            self.assertIn(anchor,self.h)
        self.assertEqual((m['N'],m['SIZE'],m['PEAK']),(67108864,93323264,160438272))
        self.assertLess(m['SIZE'],256<<20)

    def test_stimulus(self):
        raw=m['fixture']()
        self.assertEqual(len(raw),2*(2048*5120*2)+6*2048*1024*2)
        self.assertIn('pin={'+','.join(map(str,bytes.fromhex(m['INPUT'])))+'}',self.h)

    def test_records(self):
        shapes=[count_writers(False),count_writers(True)]
        for final,rows in enumerate(shapes):
            for row in rows:
                self.assertEqual(max(row),1)
                self.assertEqual(sum(row),752 if final else 623)
        total=live=holes=0
        for (ch,t,h,q,slot),raw in oracle['records']():
            y=q%64
            addr=ch*m['TRACE']+(((4*(t==31)+(0,4,5,39).index(h))*64+y)*3+slot)*3072
            self.assertEqual(addr,total)
            total+=len(raw)
            visible=ch*64+2*t
            kb=visible+slot-1
            if kb<0:
                self.assertEqual(raw,b'\xff'*3072)
                holes+=1
                continue
            self.assertEqual(unpack_from('<8I',raw),(0x61363257,ch,q,h,kb*32,int(kb>=visible),slot,h//5))
            mask=bytes(x!=0xffffffff for x, in iter_unpack('<I',raw))
            self.assertEqual(mask,shapes[int(slot==2)][y%16])
            live+=1
        self.assertEqual((total,live,holes),(9437184,2816,256))

if __name__=='__main__':unittest.main()
