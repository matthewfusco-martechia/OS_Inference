from pathlib import Path
import runpy
import unittest

R=runpy.run_path(str(Path(__file__).with_name('route.py').resolve()))
M=R['capture']()
validate,legacy,bc,shuffle=map(R.get,('validate','legacy','bc','shuffle'))


class PV(unittest.TestCase):
    def test_slots(self):
        self.assertEqual(validate(M),(192,448,448))

    def test_actual_offsets(self):
        root=R['ROOT']
        sha=R['sha256']
        src=root/'NativePV/pv.metal.in'
        self.assertEqual(sha(src.read_bytes()).hexdigest(),'4cb0a6332d88935564f734ee06579b92d200dda24e21fc817cb7898179eef5e0')
        stock=root.parent/'Review/Research/RegisteredSources/M5AttentionNextSource.swift'
        self.assertEqual(sha(stock.read_bytes()).hexdigest(),'7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040')
        header=root/'AttentionFragments/probe.metal.in'
        self.assertEqual(sha(header.read_bytes()).hexdigest(),'247e051ca7033f3c7ff89071eb83a72ca6d635d3c81692ba45d1cdf1a001295e')
        traces,stores=set(),set()
        for j,h in enumerate([0,4,5,39]):
            for tm in range(0,64,16):
                for ik in range(2):
                    for (d,i),(k,r) in M[3].items():
                        x0,y0=legacy(d,0)
                        x=x0//2+(i&1)+8*((i>>1)&1)
                        y=y0+8*(i>>2)
                        self.assertEqual((j*64+tm+y)*32+x+16*ik,
                                         (64*j+tm+r)*32+16*ik+k)
                    for id_ in range(0,8,2):
                        for (d,i),(col,r) in M[5].items():
                            x0,y0=legacy(d,0)
                            x=x0//2+(i&1)+8*((i>>1)&3)
                            y=y0+8*(i>>3)
                            bx,bk=M[4][d,i]
                            self.assertEqual(h//5*128+(ik*16+y)*1024+id_*16+x,
                                             (ik*16+bk)*1024+(h//5)*128+id_*16+bx)
                            index=j*32768+16384+ik*8192+(tm+y)*128+id_*16+x
                            self.assertEqual(index,32768*j+16384+8192*ik+(tm+r)*128+id_*16+col)
                            traces.add(index)
                            if ik:
                                offset=h*128+tm*5120+y*5120+id_*16+x
                                self.assertEqual(offset,(tm+r)*5120+h*128+id_*16+col)
                                stores.add(offset)
        self.assertEqual(len(traces),65536)
        self.assertEqual(len(stores),32768)

    def test_legacy_carry_is_wrong(self):
        wrong=sum(legacy(l,j&7)[1]!=y for (l,j),(x,y) in M[5].items())
        self.assertEqual(wrong,256)
        for key,(x,y) in M[5].items():
            self.assertEqual(legacy(key[0],4*(key[1]>>3))[1],y)

    def test_raw_bits(self):
        for start in (0,0x80000000,0x7fc00000,0xff800000,0x7f800000):
            original={key:start+16*y+x for key,(x,y) in M[0].items()}
            moved=shuffle(original)
            self.assertEqual(moved,{key:start+16*y+x for key,(x,y) in M[3].items()})

    def test_dense_and_masked(self):
        for keys,rows in [(32,16),(17,1),(31,13)]:
            self.assertEqual(R['scalar'](M,keys,rows),128*rows)

    def test_wrong_slots_and_scale(self):
        for bad in [dict(a=lambda d,j:(d,j)),dict(row=lambda d,j:(j>>2)&1),
                    dict(b=lambda d,j:legacy(d,j)),dict(c=lambda d,j:legacy(d,j))]:
            self.assertRaises(ValueError,validate,M,**bad)

    def test_matching_k_permutation(self):
        order=[0,2,1]+list(range(3,16))
        reverse={xy:key for key,xy in M[0].items()}
        def a(l,j):
            x,y=M[3][l,j]
            return reverse[order[x],y]
        def b(l,j):
            x,y=bc(l,j)
            return x,order[y]
        self.assertRaisesRegex(ValueError,'strict A',validate,M,a=a,b=b)
        self.assertRaisesRegex(ValueError,'strict B',validate,M,b=b)
        self.assertEqual(R['sensitive'](range(16)),0)
        self.assertEqual(R['sensitive'](order),2**-24)

    def test_bad_capture(self):
        self.assertRaises(ValueError,R['decode'],bytes(299520))


if __name__=='__main__':
    unittest.main()
