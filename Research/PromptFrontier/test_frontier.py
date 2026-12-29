"""Offline checks on synthetic job calendars and pinned public aggregates."""
import itertools
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

f=runpy.run_path(str(Path(__file__).resolve().with_name("frontier.py")))


def enumerate_cost(width,price,solo):
    """Direct enumeration with no dynamic programming or bit mask availability code."""
    def walk(done):
        if min(done)==width:
            yield 0
            return
        available=[i for i in range(4) if done[i]<width and (i==0 or done[i]<done[i-1])]
        for n in range(1,len(available)+1):
            for selected in itertools.combinations(available,n):
                if solo and n>1 and any(i>0 and done[i]+1==width for i in selected):
                    continue
                step=price[done,sum(2**i for i in selected)]
                new=tuple(done[i]+int(i in selected) for i in range(4))
                for cost in walk(new):
                    yield step+cost
    return list(walk((0,0,0,0)))


def makespan(A,P):
    # Earliest service of identical downstream jobs at each independent station.
    finish=[0]*(len(P)+1)
    for a in A:
        finish[0]+=a
        for j,d in enumerate(P,1):
            finish[j]=max(finish[j-1],finish[j])+d
    return finish[-1]


class Calendars(unittest.TestCase):
    def test_dependencies_and_count(self):
        net=f["network"]()
        self.assertEqual((len(net),sum(map(len,net.values()))),(70,251))
        self.assertEqual(f["count"](net),732963)
        self.assertEqual(f["count"](f["network"](True)),309500)
        for plan in (f["READER"],f["DIAGONAL"]):
            covered=[(i,s[i]) for s,k in f["route"](plan) for i in range(4) if k>>i&1]
            self.assertEqual(sorted(covered),list(itertools.product(range(4),repeat=2)))
        # O0 cannot read a buffer written by A0 in that same dispatch.
        for wrong in ((3,*f["DIAGONAL"][1:]),(1,4),(1,1,1,1,1),f["READER"][:-1],
                      (True,*f["DIAGONAL"][1:]),(0,),(*f["DIAGONAL"],8)):
            with self.assertRaises(ValueError): f["route"](wrong)
        f["route"](f["READER"],True)
        with self.assertRaises(ValueError): f["route"](f["DIAGONAL"],True)

    def test_independent_exhaustion(self):
        for width in range(1,4):
            for solo in (False,True):
                graph=f["network"](solo,width)
                price={(s,k):1+(13*k+5*s[0]+7*s[2])%23 for s,steps in graph.items() for k,_ in steps}
                times=enumerate_cost(width,price,solo)
                self.assertEqual(min(times),f["best"](graph,price)[0])
                self.assertEqual(len(times),f["count"](graph))

    def test_unfenced_closed_form(self):
        for A in ((1,2,3,4),(1,1,1,5),(3,5,7,7),(1,)):
            for P in ((2,1,3),(12,2,3),(1,1,1)):
                for shared in (True,False):
                    best=min(makespan(order,(sum(P),) if shared else P)
                             for order in itertools.permutations(A))
                    self.assertEqual(best,f["freeflow"](A,P,shared))
        with self.assertRaises(ValueError): f["freeflow"]((4,1,2),(1,2,3),False)

    def test_seams(self):
        for n,width in f["WIDTH"].items():
            for c in range(1,n//width):
                parts,panels,useful=f["panels"](n,c)
                start=c*width
                rows=width-int(c==(n//width-1))
                self.assertEqual(parts,(512,512,512,rows-1536))
                self.assertEqual(sum(useful),sum(range(start+1,start+rows+1)))
                self.assertEqual(panels[-1],(start+rows+31)//32)
                self.assertEqual(sorted(panels),list(panels))
        for wrong in ((8192,0),(8192,4),(32704,16),(32704,True),(32768,1)):
            with self.assertRaises(ValueError): f["panels"](*wrong)

    def test_live_capacity(self):
        h,d=f["H"],f["F"]
        for n in (8192,32704):
            p=f["pressure"](n,1,f["DIAGONAL"])
            tail=0 if n==8192 else 4
            # Fourth dispatch holds four older and six new H-width payloads.
            expected=2*(512*(10*h+(4 if n==8192 else 2)*d)-tail*h)
            self.assertEqual(p["compact"],expected)
            self.assertEqual(p["with_wave_taps"]-expected,4*512*(2*h+2*d))
            last=f["pressure"](n,n//f["WIDTH"][n]-1,f["DIAGONAL"])
            self.assertEqual(last["compact"],expected-2*h)

    def test_overlap_witness_and_counterexample(self):
        # Even with unlimited independent attention progress, no gain is
        # available beyond ReaderWave if gate/up covers all later attention.
        prices={(s,k):(1,1,1) for s,v in f["network"]().items() for k,_ in v}
        for att,can_improve in ((32,False),(256,True)):
            table=f["wave_cost"]([att,32,128,64],(1,)*32,prices)["projections_shared"]
            old=sum(table[x] for x in f["route"](f["READER"]))
            best=f["best"](f["network"](),table)[0]
            self.assertEqual(best<old,can_improve)
            if not can_improve: self.assertEqual(best,att//4+32+128+64)


class Evidence(unittest.TestCase):
    def test_source_refusal(self):
        with patch.dict(f["PINS"],{f["PLAN"]:"0"*64}),self.assertRaises(ValueError):
            f["public"]()

    def test_original_denominators(self):
        r=f["report"]()
        self.assertFalse(r["measured_candidate"] or r["authorized"] or r["dispatch"])
        for n,blocks,covered,improve,rate in (
                ("8192",117,117,0,38.52187),("32704",585,234,351,39.596396)):
            x=r["lengths"][n]
            self.assertEqual(x["blocks"],blocks)
            self.assertEqual(x["all_later_attention_fits_under_gate"],covered)
            self.assertEqual(x["blocks_where_shared_projection_can_improve"],improve)
            self.assertEqual(x["thresholds"]["original30"]["min_mixed_issued_tops"],rate)
            self.assertIsNone(x["thresholds"]["original60"]["min_mixed_issued_tops"])
            self.assertGreater(x["unclosed_60_s_even_all_chunks"],0)
            self.assertLess(x["history_ops"]["useful"],x["history_ops"]["issued"])
            self.assertLess(x["scenarios"]["hot"]["best_increment_vs_prior_pct_current"],1.2)
            self.assertLess(x["scenarios"]["dual_shared"]["offline_best_saving_s"][1],
                            x["thresholds"]["additional3"]["saved_s_needed"])
        short=r["lengths"]["8192"]
        self.assertLess(short["stress"]["margin_after_200GBps_join_and_50us_per_extra_node_s"],0)
        self.assertLess(short["optimistic_saving_s"]["all_chunks_no_joins"],
                        short["thresholds"]["original60"]["saved_s_needed"])
        # Removing every join changes what can be excluded for long inputs.
        long=r["lengths"]["32704"]
        self.assertGreater(long["optimistic_saving_s"]["all_chunks_no_joins"],
                           long["thresholds"]["original60"]["saved_s_needed"])


if __name__=="__main__": unittest.main()
