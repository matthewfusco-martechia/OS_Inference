"""CPU source checks only. These do not execute the C++ mock."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE / 'overlay.py'))
digest, transform = a['digest'], a['transform']
BASE = a['original']()
OUT = transform(BASE)

class Source(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(transform(OUT, True), BASE)
        self.assertEqual(set(k for k in BASE if BASE[k] != OUT[k]), {'Engine.cpp', 'Backend.hpp'})
        self.assertEqual({k:digest(v) for k,v in a['render']().items()}, {
            'Engine.cpp':'7d2694a5b32ed87cc235666ebd4f49ecc45e1283fc484c2b8b2155cc93065f19',
            'Backend.hpp':'3c5233d9addb7b753a65572f0143c3d46ab4c4681560e059e6f35c6d902a06cd',
            'ProjectPrefix.cpp':a['PINS']['ProjectPrefix.cpp']})
        a['checked'](HERE/'FactoryTests.cpp', '6ba37d71fe5eab6e860113e4196fbf2e46842192b2f7ebe7738df16e5bca1a97')

    def test_bounds(self):
        engine = OUT['Engine.cpp']
        wrapper = a['OPEN'] + b'    return oscilla::openWithFactory(directory, kernels, &oscilla::makeMetal);\n}\n'
        self.assertEqual(engine.count(wrapper), 1)
        self.assertEqual(engine.count(b'makeMetal'), 1)
        self.assertEqual(engine.count(b'factory('), 1)
        order = [engine.index(x) for x in (
            b'require(directory && kernels', b'readCheckpoint(directory)', b'require(factory != nullptr',
            b'factory(m->weights, kernels)', b'require(m->gpu != nullptr', b'return m.release()')]
        self.assertEqual(order, sorted(order))
        before = BASE['Engine.cpp']
        self.assertEqual(engine.split(wrapper)[0], before.split(a['OPEN'])[0])
        self.assertEqual(engine.split(b'return m.release();')[1], before.split(b'return m.release();')[1])

    def test_base_drift(self):
        for key, value in BASE.items():
            with self.subTest(file=key), self.assertRaises(ValueError):
                transform({**BASE, key: value + b' '})
        with self.assertRaises(ValueError):
            transform({**BASE, 'Engine.cpp': BASE['Engine.cpp'] + a['OPEN']})

    def test_reject_overlay_mutations(self):
        for orig, bad in ((b'&oscilla::makeMetal', b'nullptr'),
                          (b'm->gpu != nullptr', b'true'), (b'gpu.finish();', b''),
                          (b'catch (const std::exception& e)', b'catch (...)')):
            with self.subTest(anchor=orig), self.assertRaises(ValueError):
                transform({**OUT,'Engine.cpp':OUT['Engine.cpp'].replace(orig,bad)},True)
        with self.assertRaises(ValueError):
            transform(OUT)
        with self.assertRaises(ValueError):
            transform(BASE,True)
        with self.assertRaises(ValueError):
            transform({k:v for k,v in OUT.items() if k!='Backend.hpp'},True)

if __name__ == '__main__':
    unittest.main()
