"""Synthetic crash boundary before the second marker. No launch or replay authority."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


HERE = Path(__file__).resolve().parent
binding = runpy.run_path(str(HERE / 'binding.py'))
retention = runpy.run_path(str(HERE / 'retention.py'))
records = runpy.run_path(str(HERE.parent / 'NaturalReceiver' / 'records.py'))


class Interruption(unittest.TestCase):
    def test_local_rollback_before_external_spend(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp).resolve()
            local, witness, outer = (root / s for s in ('local', 'witness', 'outer'))
            for directory in local, witness, outer:
                directory.mkdir(mode=0o700)
            key = ('forced-00', binding['pin']('cut'), binding['pin']('previous'), '12345')
            start = records['canonical'](dict(action=key[0], previous=key[2]))
            projected = []

            def projection(*actual):
                self.assertEqual(actual, key)
                projected.append(actual)
                subject = dict(cutover=key[1])
                return dict(subject=subject), [dict(action='identity', subject=subject),
                                               dict(action='build'), dict(action='register')]

            def inner_state():
                return {p.relative_to(root): p.read_bytes()
                        for d in (local, witness) for p in d.iterdir()}

            def interrupt(fd, name, raw):
                if name == 'consumed':
                    self.assertEqual((local / 'spent').read_bytes(),
                                     records['canonical'](dict(version=1, key=key)))
                    self.assertFalse((witness / 'consumed').exists())
                    raise InterruptedError('before external spend')
                records['_append'](fd, name, raw)

            retain, consume = retention['simulated_pair'](
                local, witness, dict(records, _append=interrupt), binding['commitment'], projection)
            retain(*key)
            before = inner_state()
            self.assertEqual(set(before), {Path('local/claim-12345'), Path('witness/retained-12345')})

            # Model only the existing exclusive outer marker, retained separately.
            with retention['directory'](outer) as fd:
                records['_append'](fd, 'forced-00.start', start)
            with self.assertRaisesRegex(InterruptedError, 'before external spend'):
                consume(*key)

            (local / 'spent').unlink()  # Roll back only the synthetic first marker.
            self.assertEqual(inner_state(), before)
            # The two inner directories now look exactly as they did before consumption.
            # Reopen the original outer record. A repeated claim must fail before any
            # second consume call. Do not attempt a handoff, even on unexpected success.
            with retention['directory'](outer) as fd:
                self.assertEqual(records['_read'](fd, 'forced-00.start'), start)
                with self.assertRaises(FileExistsError):
                    records['_append'](fd, 'forced-00.start', start)
                self.assertEqual(records['_read'](fd, 'forced-00.start'), start)
            self.assertEqual(inner_state(), before)
            self.assertEqual(projected, [key])  # Retention only, no inner projection or delivery.


if __name__ == '__main__':
    unittest.main()
