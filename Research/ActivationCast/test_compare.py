from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/'compare.py'))
check=C['validate']

class ActivationCast(unittest.TestCase):
    def test_source(self):
        body,metal=C['source']()
        self.assertEqual(body.count(C['NEW']),1)
        self.assertNotIn(C['OLD'],body)
        for fragment in (b'bfloat(metal::precise::exp',b'bfloat(1.0f + float(ex))',
                         b'bfloat(1.0f / float(den))',b'bfloat(float(a) * float(up[i]))'):
            self.assertEqual(metal.count(fragment),1)

    def test_first_failure(self):
        old=C['originals']()['recorded']()['comparison']['first_difference']
        q=runpy.run_path(str(C['PREVIOUS']/'rounding.py'))
        g,u=old['gate'],old['up']
        self.assertEqual(q['stages'](g,u,'FFF')[2],old['product'])
        self.assertEqual(q['stages'](g,u,'BBB'),(0x3f0c,0x3de1,old['frozen']))
        self.assertNotEqual(old['product'],old['frozen'])

    def test_all_finite_inputs(self):
        q=runpy.run_path(str(C['PREVIOUS']/'rounding.py'))
        helper=C['originals']()
        bf,word=helper['bf'],helper['value']
        import math
        for gate in range(65536):
            if not helper['finite'](gate):
                continue
            g=word(gate)
            ex=word(bf(math.exp(abs(g)))) if abs(g)<89 else math.inf
            den=word(bf(1+ex))
            e=word(bf(1/den))
            s=bf(e if g<0 else 1-e)
            y=bf(word(s)*g)
            self.assertEqual((s,y,y),q['stages'](gate,0x3f80,'BBB'))

    def test_old_result_stands(self):
        new=C['recorded']()
        old=C['originals']()['recorded']()
        self.assertEqual(new['result']['products_different_from_frozen'],0)
        self.assertEqual(old['comparison']['frozen_product_differences'],10868729)
        self.assertEqual(new['guards']['peak_sampled_bytes'],794952856)
        self.assertEqual(old['decision'],'reject_timing')
        self.assertFalse(new['timing'])

    def test_controls(self):
        for key in C['NAMES']:
            x=C['recorded']()
            x['result']['plane_sha256'][key]='0'*64
            with self.subTest(key=key),self.assertRaises(ValueError):
                check(x)
        with self.assertRaises(ValueError):C['replay'](bytes(524576),bytes(524576))

    def test_qualification(self):
        for k in ('model','timing','full_mlx','service'):
            with self.subTest(k=k),self.assertRaises(ValueError):
                check(dict(C['recorded'](),**{k:True}))
        for name in C['recorded']()['exits']:
            x=C['recorded']()
            x['exits'][name]=False
            with self.subTest(name=name),self.assertRaises(ValueError):
                check(x)

    def test_mismatches(self):
        for key in ('products_different_from_frozen','product_cast_errors','nonfinite_positions',
                    'bf16_intermediate_bad_positions','unstable_silu_positions'):
            x=C['recorded']()
            x['result'][key]=1
            with self.subTest(k=key),self.assertRaises(ValueError):check(x)

    def test_wrong_program(self):
        for k in ('original_control_sha256','frozen_library_sha256','input_sha256',
                  'host_source_sha256','cast_source_sha256'):
            x=C['recorded']()
            x['build'][k]='a'*64
            with self.subTest(k=k),self.assertRaises(ValueError):check(x)

    def test_resource_holds(self):
        for k,v in [('idle_pct',[[95,64]]*4),('build_gpu_pct',[0,0,0,16]),('swapins_delta',1),
                    ('external_power',False),('sample_offset_s',[1.6]*5),('process_bytes',[12<<30]*5)]:
            x=C['recorded']()
            x['guards'][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):check(x)

if __name__=='__main__':unittest.main()
