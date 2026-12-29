"""CPU tests with real temporary files and pipes. No reader or model."""
from pathlib import Path
from threading import Thread, Event
import os
import runpy
import tempfile
import unittest


F=runpy.run_path(str(Path(__file__).with_name("fence.py")))


class Barrier(unittest.TestCase):
    def setUp(self):
        self.out=tempfile.TemporaryFile()
        self.addCleanup(self.out.close)
        self.r,self.w=os.pipe()
        self.addCleanup(os.close,self.w)
        self.addCleanup(os.close,self.r)
        self.fd=self.out.fileno()
        self.subject=F["ExitBarrier"](self.fd,self.w)

    def write(self,b=b'{"done":true}\n'):
        self.assertEqual(os.write(self.fd,b),len(b))

    def warm(self):
        for _ in range(2):
            self.assertFalse(self.subject.advance(lambda: None))

    def test_exact_transition_while_last_sample_runs(self):
        self.warm()
        sampled=Event()
        waiting=Event()
        received=[]
        def final_output():
            if not sampled.wait(timeout=2):
                return
            self.write()
            waiting.set()
            import select
            if select.select([self.r],[],[],2)[0]:
                received.append(os.read(self.r,1))
        child=Thread(target=final_output)
        child.start()
        def last_sample():
            sampled.set()
            self.assertTrue(waiting.wait(timeout=2))
            self.assertTrue(child.is_alive())
            self.assertFalse(received)
        self.assertTrue(self.subject.advance(last_sample))
        child.join(timeout=3)
        self.assertFalse(child.is_alive())
        self.assertEqual(received,[b"+"])
        self.assertEqual(self.subject.samples,3)
        self.subject.confirm(0)
        self.assertEqual(self.subject.phase,"closed")
        with self.assertRaises(ValueError):
            self.subject.advance()

    def test_finished_before_poll_does_not_start_new_sample(self):
        self.warm()
        self.write()
        self.assertTrue(self.subject.advance(self.fail))
        self.assertEqual(self.subject.samples,2)
        self.assertEqual(os.read(self.r,1),b"+")
        with self.assertRaises(ValueError):
            self.subject.advance()
        self.subject.confirm(0)

    def test_no_release_on_incomplete_write(self):
        self.warm()
        self.write(b'{"a":"\\n"}')
        self.assertFalse(self.subject.advance())
        self.write(b"\n")
        self.assertTrue(self.subject.advance())
        self.assertEqual(os.lseek(self.fd,0,os.SEEK_CUR),11)
        self.subject.confirm(0)

    def test_failed_sample_stays_failed(self):
        self.warm()
        def bad():
            self.write()
            raise ProcessLookupError()
        with self.assertRaises(ProcessLookupError):
            self.subject.advance(bad)
        with self.assertRaises(ValueError):
            self.subject.advance()
        self.assertEqual(self.subject.phase,"failed")
        os.set_blocking(self.r,False)
        with self.assertRaises(BlockingIOError):
            os.read(self.r,1)

    def test_no_success_before_wait_or_on_early_output(self):
        self.write()
        with self.assertRaises(ValueError):
            self.subject.confirm(0)
        with self.assertRaisesRegex(ValueError,"too few"):
            self.subject.advance()

    def test_failed_exit_cannot_be_rechecked_as_success(self):
        self.warm()
        self.write()
        self.assertTrue(self.subject.advance())
        for status in (2,0):
            with self.assertRaises(ValueError):
                self.subject.confirm(status)

    def test_message_drift(self):
        self.warm()
        self.write(b"{}\n")
        self.assertTrue(self.subject.advance())
        os.pwrite(self.fd,b"x",1)
        with self.assertRaises(ValueError):
            self.subject.confirm(0)

    def test_stale_and_duplicate(self):
        self.write(b"{}\n{}\n")
        with self.assertRaisesRegex(ValueError,"stale"):
            F["ExitBarrier"](self.fd,self.w)
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            self.subject.advance()

    def test_overflow(self):
        os.ftruncate(self.fd,F["LIMIT"]+1)
        with self.assertRaises(ValueError):
            self.subject.advance()

    def test_reject_regular_ack_file_and_drift(self):
        with self.assertRaisesRegex(ValueError,"ack pipe"):
            F["ExitBarrier"](self.fd,self.fd)
        with self.assertRaisesRegex(ValueError,"wrong reader"):
            F["splice"](F["TAIL"])


if __name__=="__main__":
    unittest.main()
