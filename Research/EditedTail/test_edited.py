"""Source checks plus independent synthetic pointer/charge canaries. No MLX or compiler."""
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).resolve().with_name("audit.py")))
r = m["r"]
peak, extent, page, bank = (m[x] for x in ("peak","extents","PAGE","bank"))
S, C = 16896, 16448


def owners(slot,pitch,spare):
    address=(slot+1)<<32
    records=[]
    for i in range(240):
        step,logical,rounded,maximum=extent(pitch,i)
        physical=maximum if spare else rounded
        records.append(dict(base=address,object=(slot,i),control=(slot,i),step=step,offset=0,
                            logical=logical,wrap=rounded,allocated=physical,slot=slot,owned=True))
        address+=physical
    return records


def inspect(*banks):
    """Synthetic independent disjointness oracle over whole owner ranges."""
    used,ids,blocks=[(0,760<<20)],set(),set()
    roles=set()
    for slot,pitch,records in banks:
        if slot not in (0,1,2) or slot in roles or len(records)!=240:
            return False
        roles.add(slot)
        if pitch not in ((2560,) if slot==2 else (S,C)):
            return False
        for i,item in enumerate(records):
            w=(64,8,8,64,4,4)[i%6]
            size=pitch*w*8
            wrapped=(size+16383)&~16383
            actual=item['allocated']
            lo=item['base']
            if (item['slot']!=slot or item['step']!=w*pitch or item['offset'] or
                item['logical']!=size or item['wrap']!=wrapped or actual not in (wrapped,wrapped+16384)
                or item['owned'] is not True or lo<=0 or lo%16384 or lo+actual>=1<<64
                or item['object'] in ids or item['control'] in blocks):
                return False
            used.append((lo,lo+actual))
            ids.add(item['object'])
            blocks.add(item['control'])
    used.sort()
    return all(prev[1]<=new[0] for prev,new in zip(used,used[1:]))


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=r['render'](candidate=True)
        cls.reader=cls.files[r['READER']]

    def ordered(self,src,*parts):
        i=0
        for p in parts:
            i=src.index(p,i)+len(p)

    def test_original_and_candidate(self):
        old=r['render']()
        self.assertEqual({k:r['digest'](t) for k,t in old.items()},r['PINS'])
        self.assertEqual(r['inventory'](self.files),'16a38fca03e2a76dc13fb8dc8da8f6c65c07a20ed11b41c9278ec245d2e9749e')
        for arg in (1,'true',None):
            with self.assertRaises(ValueError): r['render'](candidate=arg)
        before=dict(old)
        r['k32'](old)
        for key in ('ATTN','KERNEL','ENGINE'):
            self.assertEqual(self.files[r[key]],old[r[key]])
        self.assertNotIn("EditedLease",before[r["READER"]])
        self.assertNotIn("EditedK32Archive",before[r["READER"]])

    def test_anchor_drift(self):
        changed=self.reader.replace("spec.authorized == 30660","spec.authorized == 16352")
        self.assertNotEqual(r['inventory'](self.files),r['inventory'](dict(self.files,**{r['READER']:changed})))
        with self.assertRaises(ValueError): r['once']("aaa","a","b")
        with self.assertRaises(ValueError): r['pins'](r["ROOT"],{r["API"]:"f"*64})

    def test_no_credential_or_archive_compatibility(self):
        self.assertNotIn("osc_project_export", self.reader)
        self.ordered(self.reader,"authorization as? any EditedLease","trusted.eligibleExecution == editedExecution",
                     "try trusted.requireCurrent()",
                     "let native = try NativeHandle")
        self.ordered(self.reader,"func restorePrefix","try authorization.authorize(records",
                     "records as? any EditedK32Archive","disk.authenticatedExecution == editedExecution",
                     "disk.authenticatedLayerBytes == layerBytes","layerBytes == 1216","edited.requireRestore",
                     "try disk.fittedRows","guard rows == 16352","candidate: rows",
                     "try records.read","complete < rows","prompt.prefix(rows)","osc_project_import",
                     "try disk.confirmFit","candidate?.capacity == 16384","p.seal","try authorization.authorize",
                     "try edited.requireCurrent()","try Task.checkCancellation()","project = p")
        evidence=m["report"]()
        self.assertEqual(evidence["fresh"]["rk-32704-02"]["pending"],["fresh-edited-b","fresh-chat"])
        self.assertEqual(evidence["fresh"]["rk-32704-02"]["forced_ids"],192)
        self.assertFalse(evidence["live"] or evidence["archive_qualified"])
        self.assertIsNone(evidence["scratch_upper_bound"])

    def test_real_call_and_commit_order(self):
        self.ordered(self.reader,"let matched = reuse","osc_project_match","edited.requireTurn",
                     "matched == 16352","try verifyPeers()","let reserved = try admit","guard !replacement",
                     "let tail = try ProjectTail","fitted: Int(pitch)","let tensors = try tail.evaluated",
                     "let roots = try ChatOwners","try verifyPeers()","try checkpoint()",
                     "withExtendedLifetime((mapping, tensors, sink, roots, ledger, previousA, ticket))",
                     "osc_generate_project","UInt32(tail.capacity)","guard ok","if let stopped",
                     "try checkpoint()","try roots.verify(tensors)","try verifyPeers()",
                     "let branch = ProjectBranch","try branch.digest","try checkpoint()","branches[agent] = branch")
        self.ordered(self.reader,"func boundary","osc_project_admit_chat","MLX.Stream.gpu.synchronize()",
                     "autoreleasepool","completed == 18396","borrower.evaluated","slot: 0",
                     "return try generateLocked(chat.prompt","reuse: false","pausedA: PausedA",
                     "chat.completion(.success")
        self.assertIn("h * capacity * stride",self.reader)
        self.assertIn("h * mapping.capacity * stride",self.reader)
        self.assertNotIn("let buffers = try tail.buffers(tensors)", self.reader)
        self.assertIn("serviceChat == nil, pitch == 2560",self.reader)

    def test_native_guards(self):
        prefix=self.files[r["PREFIX"]]
        for guard in ("a.offset() == 0","a.data_shared_ptr()", "data->is_owned()",
                      "buffer->allocatedSize() == actual","data.owner_before(r.allocation)",
                      "r.object != s.object","ledger->overlaps(base,r.bytes)","begin+r.bytes <= old",
                      "a && !a->consumed && !a->drained","!writer->consumed","!writer->drained"):
            self.assertIn(guard,prefix)
        self.ordered(prefix,"bool osc_generate_project(","checkEditedBanks(","p->match(scope",
                     "writer->aligned.data()","writer->consumed = true","writer->drained = projectDecode")
        backend=self.files[r["BACKEND"]]
        self.ordered(backend,"project->verified","extent.logical","plane.bytes == extent.wrap",
                     "plane.data == kv[i].data","wrap(plane.data, plane.bytes)",
                     "MTLHazardTrackingModeUntracked","defaults.capacity = capacity")
        self.assertIn("p->privatePosition = position - p->prefix",backend)
        self.assertIn("capacity + (t - prefix)",self.files[r["ATTN"]])
        bill=self.files[r["BUDGET"]]
        self.ordered(bill,"r.held_prefix_bytes != bank(mapping,false)","bank(r.edited_pitch,true)",
                     "const auto reserve = r.chat_reserve_bytes","r.in_flight_bytes, next.held_bytes",
                     "r.other_kv, next.held_bytes","next.peak_bytes, reserve","next.required_bytes <=")

    def test_whole_backing_and_identity(self):
        a,c,b=owners(0,C,True),owners(2,2560,False),owners(1,C,False)
        def ok():
            return inspect((0,C,a),(2,2560,c),(1,C,b))
        self.assertTrue(ok())
        self.assertFalse(inspect((0,C,a),(0,C,a)))
        self.assertFalse(inspect((1,C,b[:-1])))
        self.assertTrue(inspect((1,S,owners(1,S,True)),(2,2560,c),(0,C,a))) # geometry only
        self.assertFalse(inspect((0,S,a)))
        target=b[0]
        for key,value in [('owned',False),('allocated',target['wrap']+2*page),('offset',page),
                          ('base',0),('base',page),('base',c[0]['base']),('base',2**64-page),
                          ('base',a[-1]['base']+a[-1]['wrap']), # spare page only
                          ('base',b[1]['base']),('control',a[31]['control']),('object',c[1]['object']),
                          ('slot',0)]:
            with self.subTest(key=key):
                saved=target[key]; target[key]=value
                self.assertFalse(ok())
                target[key]=saved
        for j in (1,2,4,5):
            x=b[j]
            for key,value in [('step',x['wrap']//8),('allocated',x['logical']),
                              ('wrap',x['logical']),('logical',x['wrap']),('wrap',x['wrap']+page)]:
                saved=x[key]; x[key]=value
                self.assertFalse(ok())
                x[key]=saved
        self.assertTrue(ok())

    def test_head_boundaries(self):
        # Sparse sentinels for each head, the live/decoder split and last unwritten row.
        for pitch,start,count in ((C,16352,63),(S,16352,63),(2560,2048,255)):
            for i in range(240):
                step,raw,wrap,maxbytes=extent(pitch,i)
                w=(64,8,8,64,4,4)[i%6]
                self.assertEqual(step,pitch*w)
                self.assertEqual(raw,8*step)
                self.assertTrue(wrap%page==0 and raw<=wrap and wrap+page==maxbytes)
                marks={}
                for h in range(8):
                    for row in (0,start-1,*range(start,start+count),start+count,pitch-1):
                        for edge in (0,w-1):
                            pos=(h*pitch+row)*w+edge
                            self.assertNotIn(pos,marks)
                            marks[pos]=(h,row,edge)
                            self.assertLess(pos,raw)
                for pos,(h,row,edge) in marks.items():
                    self.assertEqual(h*step+row*w+edge,pos)
                if pitch==C and i%3:
                    self.assertEqual(wrap//8-step,1536 if i%6 in (1,2) else 1792)
                    self.assertNotEqual(marks.get(wrap//8),(1,0,0))
                    self.assertGreater(7*(wrap//8)+(start+count)*w,raw)

    def test_no_replacement_or_new_authority(self):
        self.ordered(self.reader,"guard !replacement", "let tail = try ProjectTail", "let buffers = roots.buffers")
        self.ordered(self.reader,"slots == [0,1,2]", "slots == [0,2]", "try verifyPeers()", "let reserved = try admit")
        self.assertNotIn("ProcessInfo.processInfo",self.reader)
        self.assertIn("try self.edited.requireCurrent()", self.reader)
        self.assertIn("if Task.isCancelled || cancelled() { throw CancellationError() }", self.reader)
        self.assertNotIn("class ProjectArchive: EditedK32Archive", self.reader)
        self.assertIn("input.other_kv = try edited.otherOutstandingKV()",self.reader)
        self.assertIn("if budget.required_bytes > 0 { throw ProjectAccessError.deferForMemory }",self.reader)

    def test_one_byte_boundary_and_overlap(self):
        compact=peak(C,C)
        self.assertEqual(compact['room'],18350080)
        self.assertEqual(compact['nested'],bank(16384)+bank(C)+2*bank(2560))
        self.assertEqual(compact['b'],compact['nested']+bank(C))
        self.assertTrue(peak(C,C,compact['room'])['within_kv_only'])
        self.assertFalse(peak(C,C,compact['room']+1)['within_kv_only'])
        self.assertEqual(peak(S,C)['room'],peak(C,S)['room'])
        self.assertEqual(peak(S,C)['room'],-1310720)
        self.assertEqual(peak(S,S)['room'],-20971520)
        self.assertEqual(peak(C,C,bank(C))['b'],3472097280)
        self.assertEqual(peak(C,C,sum(extent(C,j)[2] for j in range(6)))['room'],-1703936)
        for x in (-1,True,None,2**64-1):
            with self.assertRaises(ValueError): peak(C,C,x)
        for pitch in (16416,16449,16384,2560,513):
            with self.assertRaises(ValueError): peak(C,pitch)


if __name__ == "__main__":
    unittest.main()
