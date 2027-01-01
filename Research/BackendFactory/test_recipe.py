"""Inspect the exact inputs and the CPU-only recipe. No compilation during test discovery."""
from pathlib import Path
import runpy
import unittest

r = runpy.run_path(str(Path(__file__).resolve().with_name('replay.py')))


class Recipe(unittest.TestCase):
    def test_identity(self):
        inputs = r['material']()
        digest = r['overlay']['digest']
        self.assertEqual({k: digest(b) for k,b in inputs.items()}, EXPECTED)

    def test_recipe(self):
        parts = r['material']()
        steps = list(r['commands'](Path('src'), Path('out')))
        self.assertEqual(len(steps), 6)
        for i, (name, source, message) in enumerate(r['CHECKS']):
            build, secs, diagnostics = steps[2*i]
            run, cap, output = steps[2*i + 1]
            self.assertEqual((secs, cap, diagnostics), (25, 5, b''))
            self.assertEqual(build[:2], ['clang++', '-std=c++17'])
            self.assertNotIn('-framework', build)
            self.assertNotIn('-DNDEBUG', build)
            self.assertEqual(build[-3:], ['src/' + source, '-o', 'out/' + name])
            self.assertEqual('src/ProjectPrefix.cpp' in build, i != 0)
            self.assertEqual('-DOS_PROJECT_COMBINED' in build, i == 2)
            self.assertEqual(run, [build[-1]] + ([] if i else ['src/FactoryTests.cpp']))
            self.assertEqual(output, (message + '\n').encode())
            self.assertIn(output.strip(), parts[source])


EXPECTED = {
    'ArchiveIO.h': '68f2556b835ff485dd1ac32af7ecd7b9eabbe9ef575ae35ed3214d1565a929a2',
    'Backend.hpp': '3c5233d9addb7b753a65572f0143c3d46ab4c4681560e059e6f35c6d902a06cd',
    'CombinedResumeTests.cpp': 'daf0285ffab9d3aa1b1f4032569473b6f2d3dbffa98be507531165311789b768',
    'Engine.cpp': '7d2694a5b32ed87cc235666ebd4f49ecc45e1283fc484c2b8b2155cc93065f19',
    'FactoryTests.cpp': '6ba37d71fe5eab6e860113e4196fbf2e46842192b2f7ebe7738df16e5bca1a97',
    'OscillaEngine.h': '87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17',
    'OscillaProjectBudget.h': 'd3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98',
    'ProjectPrefix.cpp': '915c9cbfadf26b3796e2eb12cbc0172e5b3239007b43a2e4a5428d2ff80ca536',
    'ProjectPrefixTests.cpp': '361af78d651ab86a4f0c71c91f3b3106687ab73f6c3ed1ef6ac59ec146641146',
}
