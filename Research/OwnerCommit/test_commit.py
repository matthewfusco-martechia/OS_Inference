"""All operations and changes occur in memory. No live owner or interpreter bridge."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Barrier
import runpy
import unittest
from unittest.mock import patch

m = runpy.run_path(str(Path(__file__).with_name("commit.py")))
Rehearsal, sample, Decoder = (m[k] for k in ("Rehearsal","synthetic","DummyDecoder"))


def restore(owner):
    owner.change("other")
    owner.change("original")


class Commit(unittest.TestCase):
    def test_only_one_local_commit(self):
        o = Rehearsal()
        self.assertTrue(o.score(sample()))
        self.assertTrue(o.close(sample()))
        self.assertFalse(o.close(sample()))
        o.withdraw()
        self.assertEqual(o.summary(), dict(local_commit=True,withdrawn=True,
                         authorized=False,launch=False,published=False,qualified=False))

    def test_identity_reverts_and_withdrawal(self):
        decode = Decoder.decode
        for action in (restore, Rehearsal.withdraw):
            for stage in ("before","during","pending"):
                with self.subTest(action=action,stage=stage):
                    o = Rehearsal()
                    observed = []
                    def interleave(decoder, ids, *, skip_special_tokens):
                        if stage=="during" and not observed:
                            observed.append(True)
                            action(o)
                        return decode(decoder, ids, skip_special_tokens=skip_special_tokens)
                    if stage=="before":
                        action(o)
                    with patch.object(Decoder,"decode",interleave):
                        self.assertIs(o.score(sample()),stage=="pending")
                    self.assertEqual(bool(observed),stage=="during")
                    if stage=="pending":
                        action(o)
                    self.assertFalse(o.close(sample()))
                    self.assertFalse(o.score(sample()))
                    self.assertFalse(o.summary()["local_commit"])

    def test_unchanged_candidate_bad_decode(self):
        for visible,full in (("123456","123456 987654"),("111111","111111"),("","")):
            o=Rehearsal()
            with patch.object(Decoder,"decode",side_effect=[visible,full]):
                self.assertFalse(o.score(sample()))
            self.assertFalse(o.close(sample()))

    def test_reentrant_close_and_scorer_error(self):
        o=Rehearsal()
        def premature(*args,**kwargs):
            self.assertFalse(o.close(sample()))
            return "123456"
        with patch.object(Decoder,"decode",side_effect=premature):
            self.assertFalse(o.score(sample()))
        self.assertFalse(o.close(sample()))
        o=Rehearsal()
        with patch.object(Decoder,"decode",side_effect=RuntimeError):
            self.assertRaises(RuntimeError,o.score,sample())
        self.assertFalse(o.score(sample()))
        self.assertFalse(o.close(sample()))

    def test_packet_binding(self):
        for key,value in sample().items():
            changed = sample()
            changed[key] = (value+"x" if type(value) is str else value[:-1] if type(value) is list
                            else 0 if type(value) is bool else value+1)
            o=Rehearsal()
            if type(value) is bool:
                self.assertRaises(ValueError, o.score, changed)
            else:
                self.assertFalse(o.score(changed),key)
            o=Rehearsal()
            self.assertTrue(o.score(sample()))
            if type(value) is bool:
                self.assertRaises(ValueError, o.close, changed)
            else:
                self.assertFalse(o.close(changed),key)
            self.assertFalse(o.close(sample()),key)

    def test_change_from_another_thread(self):
        original = Decoder.decode
        for change in (Rehearsal.withdraw, restore):
            owner = Rehearsal()
            entered, resume = Event(), Event()

            def pause(decoder, ids, *, skip_special_tokens):
                entered.set()
                if not resume.wait(timeout=5):
                    raise RuntimeError("timed out waiting for withdrawal")
                return original(decoder, ids, skip_special_tokens=skip_special_tokens)

            with patch.object(Decoder, "decode", pause), ThreadPoolExecutor(max_workers=2) as pool:
                pending = pool.submit(owner.score, sample())
                try:
                    self.assertTrue(entered.wait(timeout=5))
                    pool.submit(change, owner).result(timeout=5)
                finally:
                    resume.set()
                self.assertFalse(pending.result(timeout=5))
            self.assertFalse(owner.close(sample()))
            self.assertFalse(owner.summary()['local_commit'])

    def test_competing_finalizers(self):
        owner = Rehearsal()
        self.assertTrue(owner.score(sample()))
        together = Barrier(2, timeout=5)

        def finish():
            together.wait()
            return owner.close(sample())

        with ThreadPoolExecutor(max_workers=2) as pool:
            work = [pool.submit(finish) for _ in range(2)]
            self.assertEqual(sorted(f.result(timeout=5) for f in work), [False, True])
        self.assertTrue(owner.summary()['local_commit'])
        self.assertFalse(owner.summary()['published'])

    def test_capture_refusals(self):
        for change in (lambda x: x["ids"].__setitem__(0, True),
                       lambda x: x.update(reused=False),
                       lambda x: x.update(unknown=x.pop("role"))):
            candidate = sample()
            change(candidate)
            for pending in (False, True):
                owner = Rehearsal()
                if pending:
                    self.assertTrue(owner.score(sample()))
                with self.assertRaisesRegex(ValueError, "synthetic owner refused"):
                    (owner.close if pending else owner.score)(candidate)
                self.assertFalse(owner.close(sample()))
                self.assertFalse(owner.summary()["local_commit"])

    def test_revision_during_final_serialization(self):
        for change in (Rehearsal.withdraw, restore):
            owner = Rehearsal()
            self.assertTrue(owner.score(sample()))
            original = m["wire"]
            def changed(candidate):
                data = original(candidate)
                change(owner)
                return data
            with patch.dict(Rehearsal.close.__globals__, wire=changed):
                self.assertFalse(owner.close(sample()))
            self.assertFalse(owner.close(sample()))
            self.assertFalse(owner.summary()["local_commit"])

    def test_mutable_input(self):
        o=Rehearsal()
        x=sample()
        self.assertTrue(o.score(x))
        x["ids"][0]+=1
        self.assertFalse(o.close(x))
        self.assertFalse(o.close(sample()))


if __name__=="__main__":
    unittest.main()
