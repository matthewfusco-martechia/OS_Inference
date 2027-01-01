import runpy,unittest
from pathlib import Path
m=runpy.run_path(str(Path(__file__).resolve().with_name('handshake.py')))
Owner,scenario=m['Owner'],m['scenario']

class Test(unittest.TestCase):
    def test_precommit_blind(self):
        notices=[]
        for bit in (0,1):
            o=Owner()
            o.prepare(bit)
            notices.append((o.ready,o.lane.queued,o.lane.buffer))
            o.request(0)
            o.invalidate()
            o.acknowledge()
            self.assertTrue(o.acknowledged)
            o.pull()
            self.assertEqual(o.emitted,0)
        self.assertEqual(notices,[(b'R',b'',b'')]*2)

    def test_epoch_change_or_pending(self):
        for i in (0,1):
            o=Owner()
            o.prepare(1)
            o.epochs[i]+=1
            o.pull()
            self.assertEqual(o.emitted,0)
            self.assertEqual(scenario('pending',i)['emitted'],0)

    def test_racing(self):
        for i in (0,1):
            t=scenario('racing',i)
            self.assertEqual(t['events'][2:],['checked_both','requested','committed','effective',
                                               'dequeued','discarded','acknowledged'])
            self.assertEqual(t['visible_after_effect'],1)
            self.assertEqual(t['used'],0)

    def test_drain(self):
        for name in ('racing','buffered','queued','used'):
            t=scenario(name,0)
            self.assertTrue(t['acknowledged'])
            self.assertEqual(t['visible_after_ack'],0)
            self.assertEqual(t['used']+t['discarded'],t['emitted'])
            self.assertEqual(t['used'],int(name=='used'))
            self.assertEqual(t['queued']+t['receiver_buffer'],0)

    def test_early_ack(self):
        for read in (True,False):
            o=Owner()
            o.prepare(0)
            o.pull()
            if read:o.receive()
            o.request(1)
            o.invalidate()
            o.acknowledge()
            self.assertFalse(o.acknowledged)
            self.assertTrue(o.hold)
            if not read:o.receive()
            o.retire()
            o.acknowledge()
            self.assertFalse(o.acknowledged)

    def test_accounting_mismatch(self):
        o=Owner()
        o.prepare(0)
        o.pull()
        o.request(0)
        o.invalidate()
        o.lane.queued=b''
        o.acknowledge()
        self.assertFalse(o.acknowledged)
        self.assertTrue(o.hold)

    def test_unverified(self):
        for name in ('false_receipt','stalled','lost_observer','untrusted','restart'):
            t=scenario(name,1)
            self.assertIsNotNone(t['hold'])
            self.assertFalse(t['acknowledged'])
        self.assertEqual(scenario('untrusted',0)['emitted'],0)

    def test_copy_breaks_assumption(self):
        t=scenario('copy',1)
        self.assertTrue(t['acknowledged'])
        self.assertEqual(t['untracked_copy_visible_after_ack'],1)

    def test_cancel_distinct(self):
        t=scenario('cancel',0)
        self.assertEqual(t['discarded'],1)
        self.assertFalse(t['acknowledged'])
        self.assertNotIn('effective',t['events'])
        o=Owner()
        o.prepare(0)
        o.cancel()
        o.pull()
        self.assertEqual(o.emitted,0)

    def test_replay(self):
        for o in (Owner(),m['restart']()):
            o.prepare(1)
            o.pull()
            before=o.emitted
            o.prepare(0)
            o.pull()
            self.assertEqual(o.emitted,before)
            self.assertTrue(o.hold)
        self.assertEqual(before,0)

    def test_ack_is_terminal_for_data(self):
        for i in (0,1):
            for bit in (0,1):
                o=Owner()
                o.prepare(bit)
                o.pull()
                o.request(i)
                o.invalidate()
                o.receive()
                o.retire()
                o.acknowledge()
                self.assertTrue(o.acknowledged)
                self.assertRaises(ValueError,o.receive)
                o.pull()
                self.assertEqual(o.emitted,1)
                self.assertRaises(ValueError,o.receive)

    def test_full_table(self):
        rows=m['evidence']()['schedules']
        self.assertEqual(rows['control']['used'],1)
        self.assertEqual(len(rows),14)
        self.assertRaises(ValueError,scenario,'unknown',0)

if __name__=='__main__':unittest.main()
