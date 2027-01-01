"""Transport only. Anonymous local pairs, synthetic clocks and public fixed vectors."""
from hashlib import sha256
from pathlib import Path
import runpy
import socket
import unittest

SOURCE = Path(__file__).with_name("link.py")
if sha256(SOURCE.read_bytes()).hexdigest() != "5fa6c38c375acc01e256207911df077012b62eda12c4eb756e6ca1aeedc342a5":
    raise ValueError("source drift")
L = runpy.run_path(str(SOURCE))
Link, H = L["Link"], L["HEADER"]
STDOUT = b"{}\n"
PIN = bytes([90])*32
PRE = b"FITPRE01" + PIN
FRAME = b"FITEND01" + PIN + sha256(STDOUT).digest() + bytes(1304)
ACK = b"FITACK01" + bytes.fromhex("734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c")


def pull(link, tag):
    for _ in range(64):
        data = link.pull(tag)
        if data is not None:
            return data
    raise AssertionError("unresolved synthetic read")


class Transport(unittest.TestCase):
    def setUp(self):
        self.clock, self.stop, self.obs = 1, False, {}
        a,b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        args = dict(deadline=90_000_000_000,clock=lambda:self.clock,cancelled=lambda:self.stop,
                    observations=lambda:self.obs.copy())
        self.a, self.b = Link(a,owner=True,**args), Link(b,owner=False,**args)

    def begin(self):
        self.assertTrue(self.a.push(b"MARK",b"synthetic"))
        self.assertEqual(pull(self.b,b"MARK"),b"synthetic")
        self.assertEqual(self.b.send(PRE),40)
        self.assertEqual(pull(self.a,b"PRE1"),PRE)
        self.clock += 30_000_000_000

    def frame(self):
        self.begin()
        self.obs["first"] = self.clock
        self.clock += 3
        self.obs["frame_eof"] = self.clock
        self.assertTrue(self.a.push(b"END1",FRAME))
        self.assertEqual(pull(self.b,b"END1"),FRAME)

    def release(self):
        self.frame()
        self.assertEqual(self.b.send(ACK),40)
        self.assertTrue(self.b.close_reply())
        self.assertEqual(pull(self.a,b"ACK1"),ACK)
        self.obs["ack_closed"] = self.clock
        self.clock += 5
        self.obs.update(complete=self.clock,exit=self.clock)

    def test_complete_no_sixth_message(self):
        self.assertEqual(ACK[8:],sha256(FRAME).digest())
        self.release()
        self.assertTrue(self.a.push(b"OUT1",STDOUT))
        self.assertEqual(pull(self.b,b"OUT1"),STDOUT)
        self.assertRaisesRegex(ValueError,"order",self.a.push,b"MARK",b"again")
        self.assertRaisesRegex(ValueError,"order",self.b.pull,b"MARK")

    def test_early_or_unknown(self):
        self.assertRaisesRegex(ValueError,"order",self.a.push,b"END1",FRAME)
        self.assertTrue(self.a.dead)
        self.assertRaisesRegex(ValueError,"order",self.b.pull,b"EXEC")

    def test_repeated_marker(self):
        self.begin()
        self.assertRaisesRegex(ValueError,"order",self.a.push,b"MARK",b"again")

    def test_wrong_binding(self):
        self.begin()
        self.obs.update(first=self.clock,frame_eof=self.clock)
        self.assertRaisesRegex(ValueError,"frame binding",self.a.push,b"END1",FRAME[:8]+bytes(32)+FRAME[40:])

    def test_partial_peer_exit(self):
        self.begin()
        self.a.sock.send(H.pack(b"END1",1376)+FRAME[:11])
        self.a.sock.shutdown(socket.SHUT_WR)
        self.assertRaisesRegex(ValueError,"partial EOF",pull,self.b,b"END1")

    def test_expired_before_forward(self):
        self.begin()
        self.obs["first"] = self.clock
        self.clock += 2_000_000_000
        self.obs["frame_eof"] = self.clock
        self.assertRaisesRegex(ValueError,"deadline",self.a.push,b"END1",FRAME)

    def test_late_after_forward(self):
        self.frame()
        self.clock = self.obs["first"]+2_000_000_000
        self.assertRaisesRegex(ValueError,"deadline",self.b.send,ACK)

    def test_missing_eof(self):
        self.begin()
        self.obs["first"] = self.clock
        self.assertRaisesRegex(ValueError,"missing frame observations",self.a.push,b"END1",FRAME)

    def test_revised_observation(self):
        self.frame()
        self.obs["first"] += 1
        self.assertRaisesRegex(ValueError,"observation drift",self.b.send,ACK)

    def test_late_exit(self):
        self.release()
        self.clock += 250_000_000
        self.assertRaisesRegex(ValueError,"deadline",self.a.push,b"OUT1",STDOUT)

    def test_no_completion_byte(self):
        self.frame()
        self.b.send(ACK)
        self.b.close()
        self.assertRaisesRegex(ValueError,"partial EOF",pull,self.a,b"ACK1")

    def test_missing_ack_eof(self):
        self.frame()
        self.b.send(ACK)
        self.b.sock.send(b"C")
        for _ in range(6):
            self.assertIsNone(self.a.pull(b"ACK1"))
        self.clock += 2_000_000_000
        self.assertRaisesRegex(ValueError,"deadline",self.a.pull,b"ACK1")

    def test_ack_trailing(self):
        self.frame()
        self.b.send(ACK)
        self.b.sock.send(b"C!")
        self.assertRaisesRegex(ValueError,"trailing",pull,self.a,b"ACK1")

    def test_changed_ack(self):
        self.frame()
        self.b.send(ACK[:-1]+b"!")
        self.b.close_reply()
        self.assertRaisesRegex(ValueError,"ack",pull,self.a,b"ACK1")

    def test_cancel(self):
        self.frame()
        self.stop = True
        self.assertRaisesRegex(ValueError,"cancelled",self.b.send,ACK)
        self.assertTrue(self.b.dead)

    def test_reserved_marker_length(self):
        self.a.sock.send(H.pack(b"MARK",65537))
        self.assertRaisesRegex(ValueError,"length",self.b.pull,b"MARK")

    def test_extra_after_stdout(self):
        self.release()
        self.a.sock.send(H.pack(b"OUT1",len(STDOUT))+STDOUT+b"!")
        self.assertRaisesRegex(ValueError,"trailing",pull,self.b,b"OUT1")

    def test_partial_before_completion(self):
        self.frame()
        self.b.send(ACK)
        self.b.sock.send(b"C")
        self.clock = self.obs["first"] + 2_000_000_000
        self.assertRaisesRegex(ValueError,"deadline",self.a.pull,b"ACK1")

    def test_reversed_control_ownership(self):
        self.assertRaisesRegex(ValueError,"coordinator only",self.a.send,PRE)

    def test_pressure(self):
        # Arbitrary payload for transport only. It cannot pass the separate stdout digest check.
        self.release()
        self.a.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,4096)
        payload = b"x"*524287+b"\n"
        self.assertFalse(self.a.push(b"OUT1",payload))
        for _ in range(1024):
            previous = len(self.a.tx)
            self.assertFalse(self.a.push(b"OUT1"))
            if len(self.a.tx)==previous:break
        else:self.fail("no backpressure")
        for _ in range(2048):
            out = self.b.pull(b"OUT1")
            if self.a.tx is not None:self.a.push(b"OUT1")
            if out is not None:
                self.assertEqual(out,payload)
                return
        self.fail("incomplete transfer")


if __name__=="__main__":
    unittest.main()
