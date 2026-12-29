"""Standard library only. Synthetic pilot rows are created in memory and never written."""
import copy
from pathlib import Path
import runpy
import unittest
from types import SimpleNamespace

B = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('budget.py'))))
MiB = 1 << 20
PIN, SHA = '1'*64, '2'*64


def pilot(n):
    _, (edit, save, stock, full) = B.read_v9(n,B.EVIDENCE)
    rows = [copy.deepcopy(x) for x in (edit,save,stock,stock,full,full)]
    for i,r in enumerate(rows):
        r['run'] = f'{n}-fit-{i:02d}-0'
        if i in (3,5):
            scan = 180 if n==8192 else (540 if i==3 else 900)
            r.update(fit_read_bytes=scan, fit_rows=r['shared_tokens'], fit_s=0.0001)
            r['archive_read_bytes'] += scan
            r['allocated_bytes'] = 401080320 if n==8192 else 1533542400
    return dict(size=n,status='complete',pin=PIN,evidence=SHA,rows=rows)


class Budget(unittest.TestCase):
    def test_pinned_midpoint(self):
        for n,old,new,span,cost,delta,polls in [
            (8192,495452160,401080320,190,188746152,-1407493458,0),
            (32704,2194145280,1533542400,730,753509712,13892707542,1)]:
            r = B.project(n)
            self.assertEqual(r['v9']['stock_allocated_bytes'],old)
            self.assertEqual(r['fit']['retained_bytes'],new)
            self.assertEqual(r['stock']['import_page_span_bytes'],span*MiB)
            self.assertEqual(r['fit']['import_page_span_bytes'],(span-10)*MiB)
            self.assertEqual(r['edit_read']['stock_bytes'],cost)
            self.assertEqual(r['v9']['clocks']['slack_after_larger_charge_ns'][1],delta)
            self.assertEqual(r['v9']['baseline_fresh_missed_polls'],polls)
        self.assertEqual(r['v9']['study_inexact'],['agent_a','chat'])
        self.assertGreater(r['v9']['study_sampled_peak_bytes'],12<<30)

    def test_admission_edges(self):
        for n,first,second,miss in [(8192,[495,585],[810,900],[990,1080]),
                                    (32704,[1575,2205],[2430,3060],[3127.5,3757.5])]:
            intervals=B.project(n)['fit_only_intervals_bytes']
            for k,expected in [('turn_or_max_interruption',first),('next_match_max',second),
                               ('next_miss_max',miss)]:
                self.assertEqual(intervals[k],[int(v*MiB) for v in expected])
                for fit,threshold in zip((True,False),intervals[k]):
                    self.assertTrue(B.ledger(n,fit,threshold)['admitted'][k])
                    self.assertFalse(B.ledger(n,fit,threshold-1)['admitted'][k])

    def test_preserve_prior_slot_and_chat(self):
        old,new=[B.ledger(32704,fit) for fit in (False,True)]
        self.assertIsNone(old['min_next_matching_rows']['none'])
        self.assertEqual(new['min_next_matching_rows'],dict(max=14308,short=12264,none=12264))
        self.assertEqual(new['private_pitch'],16896)
        # At six chunks the seven-chunk decision must change when chat stays.
        self.assertEqual(new['retained_bytes']+2*B.RESERVE+20992*B.ROW,2610*MiB)
        self.assertFalse(new['admitted']['next_miss_none'])
        self.assertTrue(new['admitted']['next_match_max'])
        self.assertEqual(B.ledger(8192,False)['min_next_matching_rows']['max'],0)

    def test_invalid(self):
        for fn,args in [(B.ledger,(32768,True)),(B.ledger,(32704,1)),(B.ledger,(8192,False,0)),
                        (B.destination_span,(16352,16352)),(B.destination_span,(4096,4097)),
                        (B.read,(Path(__file__),'0'*64))]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_secondary_consistency(self):
        for n,saved,extra in [(8192,90,180),(32704,630,540)]:
            result=B.compare(pilot(n),PIN,SHA)['cross_check']
            self.assertEqual(result['edit_at']['charged_bytes_removed'],saved*MiB)
            self.assertEqual(result['edit_at']['extra_read_bytes'],extra)
            self.assertEqual(result['baseline']['charged_bytes_removed'],0)

    def test_reject_changed_pilot(self):
        base=pilot(32704)
        for idx,key,value in [(0,'sequence',False),(0,'ids',[0]*64),(1,'archive_write_bytes',123),
                              (2,'cache_sha256','xyz'),(2,'fit_s',1),(3,'fit_rows',16384),
                              (3,'archive_read_bytes',753509712),(3,'fit_read_bytes',480),
                              (3,'allocated_bytes',2194145280),(3,'fit_s',10),
                              (4,'route','fallback'),(5,'fit_read_bytes',540),(5,'prompt_sha256',SHA)]:
            p=copy.deepcopy(base)
            p['rows'][idx][key]=value
            with self.subTest(idx=idx,key=key),self.assertRaises(ValueError):
                B.compare(p,PIN,SHA)
        for k,v in [('evidence',PIN),('status','failed'),('pin',''),('rows',base['rows'][:-1])]:
            with self.assertRaises(ValueError):
                B.compare(dict(base,**{k:v}),PIN,SHA)


if __name__=='__main__':
    unittest.main()
