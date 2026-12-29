"""Check synthetic and published inputs in disposable CPU tests."""
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from types import SimpleNamespace
import runpy
import unittest

r=SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().with_name('review.py'))))


def panel(op):
    grade=runpy.run_path(str(r.R/'ProjectPrecisionCrossover/review.py'))
    jobs,rows,verified,triplets=[],[],[],[]
    group=r.GROUPS
    budget=dict(multirow_groups=group,extra_dispatches_separate=640,
        extra_logical_transfer_bytes=group*88,one_chunk_coefficient_bytes=2044*8*4*4,
        all_coefficient_bytes=4*group,all_source_bytes=group*64,cache_bytes=1643642880,
        with_chat_reserve=1768161280,sampled_ceiling_exclusive=12<<30,actual_peak=None,
        extra_persistent_bytes=0)
    flags=dict(supplied_history=False,timing_eligible=False,release_qualified=False,
               assisted=False,eligible_for_unseen=False,operand=op,stage=r.STAGE)
    plan=dict(**flags,study='fit-trial',runner=r.PINS['ProjectFitTrial/study.py'],
              review=r.PINS['ProjectFitTrial/review.py'],stager=r.PINS['ProjectFitRead/stage.py'],
              swift=r.PINS['ProjectFitRead/Fit.swift.in'],k32_stage=r.BASE,checkpoint=r.CHECKPOINT,
              control_64_ids_and_all_planes=True,halt_on_first_failure=True,
              registered_cli={'k32':r.digest('toy binary')},budget=budget,jobs=jobs)
    doc=dict(**flags,complete=True,verdict='complete',first_failure=None,pending=[],failures=[],
             original_gate_unchanged=True,plan_sha256=r.TRIAL[1],evidence_sha256=r.TRIAL[2],
             questions_planned=4,documents_planned=2,cases=rows,triplets=triplets,
             strict_gate=dict(status='complete',verified=verified,first_failure=None,pending=[]))
    for a,name in enumerate(r.NAMES):
        vals=grade['target']('held_out_dictionary' if a==1 else 'archive_logbook',{})
        order=[grade['STATIONS'].index(x) for x in vals]
        for b,mode in enumerate(r.MODES):
            i=3*a+b
            fitted=b==2
            codes=list(vals.values())
            if not fitted and a in (0,2):
                codes=codes[:-1]
                if a==0:
                    codes[6]=codes[0] # deliberate known distractor at position seven
            ids=[220 if c==' ' else int(c)+15 for c in ' '.join(codes)]+[151645]
            ids += [15]*(64-len(ids))
            if fitted and a==3:
                ids[60]=16  # same visible response, different forced tail
            if b==0:
                original=ids
            g=grade['grade'](ids,vals)
            differences=[k for k in range(64) if original[k]!=ids[k]]
            first=differences[0] if differences else None
            slots={k:dict(raw_slot=ok,official=ok,anywhere=vals[k] in codes)
                   for k,ok in g['fields'].items()}
            count=7 if b else 0
            s=dict(prompt_rows=32704,final_rows=32767,active_bytes=1593786880,
                   checked_prefill=5120,checked_decode=5120,order=r.ORDER,guards=4480 if b else 0,
                   witness_bytes=32768,stop_id=151645,stop_index=g['visible_ids'],
                   predictions_sha256=r.digest(ids),prior_ids_sha256=r.digest(original),
                   first_difference=first,differences_vs_anchor=differences,
                   proposals=count,selected=count if fitted else 0,
                   outcomes=[0,count,group-count if b else 0,0,0,0],
                   changed_history=int(fitted),changed_decode=int(fitted),
                   prefill_sha256=r.digest(['pre',a,fitted]),final_sha256=r.digest(['final',a,fitted]),
                   metal_high=7<<20 if b else 0,mlx_peak_bytes=8<<30)
            jobs.append(dict(index=i,n=32704,group='k32',name=name,mode=mode,allocated=1643642880,
                order=order,anchor_sha256=r.digest(original),prompt_file_sha256=r.PROMPTS[a],
                command=['probe',name+'.ids.json','--kv-bits','4','--max-tokens','64']))
            rows.append(dict(index=i,name=name,mode=mode,token_ids=ids,slots=slots,
                power='AC Power',swapouts=0,state=s,failures=[],predictions_sha256=r.digest(ids),
                stop=151645,correct_positions=g['correct_positions'],visible_ids=g['visible_ids'],
                exact=g['exact'],peak_bytes=9<<30,resident_bytes=10<<30,phys_footprint_peak_bytes=10<<30,
                format_ok=g['exact'],first_difference_through_stop=first if first and first<56 else None,
                comparison=dict(state_holds=[],same_64_ids=ids==original,
                      prefill=dict(different_planes=int(fitted)),final=dict(different_planes=int(fitted))),
                quality=dict(changes=dict(fields=dict(lost=[])))))
            verified.append(dict(index=i,name=name,mode=mode,fields=g['correct_positions'],
                                 exact_stop=g['exact'],stop_index=g['visible_ids']))
        triplets.append(dict(name=name,indices=[i-2,i-1,i],accepted=True,controls_match=True))
    return doc,plan


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel=r.source()
        cls.op=r.prerequisite()
        cls.doc,cls.plan=panel(cls.op)

    def test_original_budget_pin(self):
        self.assertEqual(sha256(self.kernel).hexdigest(),
                         'fe0736d4becc397eaa6ad3015197029963ffc8136e5e502b7c48a431825fa490')
        self.assertIn(b'40 * 8 * (64 + 8 + 8 + 64 + 4 + 4)',self.kernel)
        with self.assertRaises(ValueError):
            r.checked(r.R/'ProjectFitRead/Fit.swift.in','1'*64)

    def test_geometry_and_one_byte(self):
        q=r.ledger()
        self.assertEqual(q['row'],2*40*8*64+40*8*2*(8+4))
        self.assertEqual(q['delta'],49807360)
        self.assertEqual(q['actual']-q['final'],1025*q['row'])
        self.assertEqual(q['final']-q['prefill'],63*q['row'])
        self.assertEqual(q['cap']-q['headroom'],1768161280)
        self.assertLess(q['project_required'],q['required']-1)
        for held in (0,q['headroom'],q['headroom']+1,q['actual']):
            self.assertEqual(held+q['required']<=q['cap'],held<=q['headroom'])
        self.assertFalse(q['dispatch'])

    def test_drain_vs_overlap(self):
        q=r.ledger()
        self.assertEqual(q['overlap']-q['serial_max'],q['actual'])
        self.assertEqual(q['overlap']-q['cap'],727449600)
        self.assertEqual(q['overlap'],q['serial_allocations']+q['reserve'])
        self.assertEqual(q['shared_if_simultaneous']-q['shared_only_with_turnover'],2048*48640)
        self.assertEqual(q['scratch_components']['fit'],187433984)
        self.assertEqual(q['logical_fit_traffic'],3683665920)
        self.assertEqual(q['metal_payload_and_guards'],6021120)
        self.assertGreater(q['logical_fit_traffic'],q['cap'])

    def test_fixture_roots(self):
        f=r.fixture()
        pins=r.header(f,self.op,True)
        self.assertEqual(sha256(pins).hexdigest(),
                         '91d75011010fc8ef34498ee3da7bc079431ace36fe72da5e170d9688360ccfc9')
        self.assertEqual(pins.count(b'Roots{'),12)
        self.assertEqual(f['roots'][0][:3],f['roots'][1][:3])
        self.assertEqual(f['roots'][3][2],f['roots'][5][2])
        self.assertNotEqual(f['roots'][3][0],f['roots'][5][0])
        f['roots'][0]=(*f['roots'][0][:3],True,0,0)
        with self.assertRaises(ValueError):
            r.header(f,self.op,True)

    def test_writer_identity(self):
        p=r.fixture()['binary']
        forms={r.profile(p,m,self.op,f) for m in r.MODES for f in (True,False)}
        self.assertEqual(len(forms),6)
        self.assertNotIn(r.profile(r.digest('altered executable'),'fit',self.op,True),forms)
        self.assertNotIn(r.profile(p,'fit',dict(self.op,accepted_groups=30),True),forms)
        for m,op in [('other',self.op),('fit',dict(self.op,prefill_order='prefill_split_round'))]:
            with self.assertRaises(ValueError):
                r.profile(p,m,op,True)

    def test_report_grammar(self):
        s=r.summary(self.doc,self.plan,self.op)
        self.assertEqual(s['correct'],[2,2,4])
        self.assertEqual(s['fields'],[29,29,32])
        self.assertEqual(s['first_difference'],[42,None,48,60])
        self.assertEqual(s['different_both'],4)
        self.assertEqual(len(s['roots']),12)

    def test_abort_unsafe_mutations(self):
        for path,v in [
            (('cases',2,'state','prefill_sha256'),self.doc['cases'][0]['state']['prefill_sha256']),
            (('cases',5,'state','final_sha256'),self.doc['cases'][3]['state']['final_sha256']),
            (('cases',1,'state','selected'),7),(('cases',2,'state','selected'),0),
            (('cases',2,'state','order'),'prefill_split_round'),
            (('cases',2,'state','guards'),4479),(('cases',2,'state','checked_decode'),5119),
            (('cases',8,'state','active_bytes'),1643642880),(('cases',2,'state','changed_decode'),0),
            (('cases',1,'state','outcomes',3),True),(('cases',0,'stop'),151643),
            (('cases',11,'token_ids',60),15),(('cases',9,'peak_bytes'),12<<30),
            (('cases',11,'first_difference_through_stop'),60),(('cases',5,'exact'),False),
            (('cases',2,'comparison','prefill','different_planes'),0),
            (('cases',3,'mode'),'shadow'),(('cases',1,'swapouts'),1),
            (('strict_gate','verified',1,'fields'),8),(('release_qualified',),True),
            (('jobs',3,'allocated'),32768*48640),(('jobs',1,'group'),'g64'),
            (('jobs',5,'command',5),'1'),(('budget','with_chat_reserve'),1643642880),
            (('operand','accepted_groups'),32),(('stage',),'a'*64),
        ]:
            with self.subTest(path=path):
                d,p=deepcopy(self.doc),deepcopy(self.plan)
                obj=p if path[0] in ('jobs','budget','stage') else d
                for key in path[:-1]:
                    obj=obj[key]
                obj[path[-1]]=v
                with self.assertRaises(ValueError):
                    r.summary(d,p,self.op)

    def test_exact_external_chain(self):
        name,pin,evidence,index=r.OPERAND
        for t in ((name,pin,evidence,'1'*64),(name,pin,'2'*64,index),(name,'3'*64,evidence,index)):
            with self.assertRaises(ValueError):
                r.package(t,'fit-operand')
        with self.assertRaises((ValueError,FileNotFoundError)):
            r.package(('nonexistent-test',pin,evidence,index),'fit-trial')

    def test_native_reservations_and_writer_ownership(self):
        import subprocess
        import tempfile
        actual=r.summary(*r.package(r.TRIAL,'fit-trial',True),self.op)
        source=Path(__file__).resolve().parent
        for synthetic,result in ((True,r.fixture()),(False,actual)):
            with self.subTest(synthetic=synthetic), tempfile.TemporaryDirectory() as tmp:
                dst=Path(tmp)
                (dst/'FitPins.inc').write_bytes(r.header(result,self.op,synthetic))
                (dst/'K32.cpp').write_bytes(self.kernel)
                abi=r.R/'ProjectAdmissionMetrics'
                memory=r.R/'ProjectMemoryEnvelope'
                exe=dst/'guard'
                subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-pedantic',
                                '-I',dst,'-I',r.ENGINE/'include','-I',memory,'-I',abi,
                                dst/'K32.cpp',memory/'MemoryEnvelope.cpp',abi/'AdmissionMetrics.cpp',
                                source/'test.cpp','-o',exe],check=True,timeout=90)
                text=subprocess.check_output([exe],timeout=20,text=True)
                self.assertIn('PASS CPU-only',text)

    def test_published(self):
        result=r.summary(*r.package(r.TRIAL,'fit-trial',True),self.op)
        self.assertEqual(result['correct'],[2,2,4])
        self.assertEqual(result['different_both'],4)


if __name__=='__main__':
    unittest.main()
