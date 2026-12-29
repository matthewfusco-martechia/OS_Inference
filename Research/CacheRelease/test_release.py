"""Pure CPU checks of generated source, addressing and non-credit rules."""
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/'overlay.py'))
E = runpy.run_path(str(HERE/'opportunity.py'))
S = M['sources']()
BR, HD, BEN = (M[k] for k in ('BRIDGE','HEADER','BENCH'))
OP = {k: v.decode() for k, v in M['operator']().items()}
HOST = {k: v.decode() for k, v in M['patch_host'](S, S[M['TIMED']]).items()}
SHAPES = [(2044*i, 2044-int(i == 15)) for i in range(8, 16)]
CAP = 33792
TARGET = 250 << 20


def destination(part, lane, y, end):
    # Direct integer indexing of the generated expansion, units of BF16.
    row = 2*y + (lane >> 4)
    if row >= end:
        return None
    x = (part & 3)*16 + (lane & 15)
    h, seg = x >> 3, x & 7
    src = ((h * CAP + row)*8 + seg)*2
    dst = (row * 16 + (x & 15))*16
    return row, h, seg, src, dst


class Source(unittest.TestCase):
    def test_public_pins_and_operator(self):
        self.assertEqual(sha256(M['enc'](M['render']())).hexdigest(),
                         '239898052c6067d971b185876f294b8b8d4232c40321ec46f389ee87b82ff74f')
        self.assertEqual(OP[HD], HOST[HD])
        self.assertEqual(OP[BR].split('// Research-only.')[1],
                         HOST[BR].split('// Research-only.')[1].split('// This observer')[0].rstrip()+'\n')
        self.assertIn('try differences(actual, original) == 0', OP[BEN])
        self.assertIn('try differences(part[i], expected) == 0', OP[BEN])
        self.assertIn('let reference = try output("mlx")', OP[BEN])
        self.assertIn('try differences(original, reference) == 0', OP[BEN])

    def test_all_original_math_recovered(self):
        text = OP[HD]
        marker = '#line 1 "M5AttentionNext.metal"'
        _, whole, band = text.split(marker)
        whole = whole.split('"""###')[0]
        band = band.split('"""###')[0]
        recovered = band.replace('256','1024').replace('int(1280)','int(5120)')
        recovered = recovered.replace('tid.x * BQ * 10 + tid.y','tid.x * BQ * 40 + tid.y')
        self.assertEqual(recovered, whole)
        self.assertEqual(whole.count('::mma('),4)
        self.assertEqual(whole.count('threadgroup_barrier('),3)
        body = OP[BR].split('METAL_FUNC void oscilla_expand16(')
        self.assertEqual(len(body),3)
        self.assertEqual(body[1].split('"""')[0],body[2].split('"""')[0].replace(
            'row * 16u + (x & 15u)', 'row * 64u + x'))

    def test_chain_and_fallback(self):
        old = S[M['REG']+BR]
        self.assertTrue(HOST[BR].replace(M['CALL'],'').startswith(old))
        new = OP[BR][len(old):]
        for name in ('thread_position_in_grid.y * 2u + (lane >> 4u)',
                     'if (row >= uint(bounds[1])) return;', '(uint(sliceTicket[0]) & 3u) * 16u',
                     'part * 10u * q_strides[1]', 'nextTicket[0] = int(part + 1u)',
                     'ticket = outputs[1]', 'concatenated(parts, axis: 2)', 'capacity == 33792',
                     'start >= 8 * 2044', 'start <= 15 * 2044', 'm == (start == 15 * 2044 ? 2043 : 2044)'):
            self.assertEqual(new.count(name),1)
        self.assertNotIn('eval(', new)
        self.assertNotIn('synchronize(', new)
        self.assertNotIn('clearCache(', new)
        self.assertIn('CacheRelease.shared.record(y != nil)', HOST[BR])
        self.assertIn('calls == 585', HOST[BR])
        self.assertIn('c >= 9', HOST[BR])
        a = HOST['TimedState.swift']
        self.assertEqual(''.join(x for x in a.splitlines(keepends=True) if 'CacheRelease.shared' not in x),
                         S[M['TIMED']])

    def test_bad_parent_anchor_or_alias(self):
        with self.assertRaises(ValueError):
            M['extend']({M['SOURCE_ROOT']+BR: S[M['REG']+BR].encode()})
        with self.assertRaises(ValueError):
            M['striped_header'](S[M['REG']+HD].replace('kb * BK * 1024', 'kb * BK * 512',1))
        with self.assertRaises(ValueError):
            M['patch_host'](S,S[M['TIMED']].replace('self.ids = input','self.ids = other'))
        with self.assertRaises(ValueError):
            M['read'](HERE/'Probe.swift.in',M['LOCAL']['Arm.swift.in'])

    def test_complete_wire_only(self):
        wire = ''.join(f'CACHE_RELEASE_OPERATOR {s} {m} 33792 {s+32731} {(s+m)*2048} {m*5120}\n'
                       for s,m in SHAPES).encode()
        M['check_operator'](wire)
        for other in (b'', wire[:-1], wire+b'\n', wire.replace(b'33792',b'32768'), wire+wire):
            with self.assertRaises(ValueError):
                M['check_operator'](other)
        pre, suffix = b'M5...\n', b'TIMED_STATE ...\nLAUNCH_FOOTPRINT ...\n'
        raw = pre+b'CACHE_RELEASE stripe 585 312 1248\n'+suffix
        self.assertEqual(M['strip_witness'](raw,'stripe'),pre+suffix)
        for other,mode in ((raw,'whole'),(raw+raw,'stripe'),(raw.replace(b'312',b'311'),'stripe'),
                           (pre+suffix,'whole'),(raw.replace(b'\n',b' '),'stripe')):
            with self.assertRaises(ValueError):
                M['strip_witness'](other,mode)


class Geometry(unittest.TestCase):
    def test_row_partition_and_odd_last(self):
        for s,m in SHAPES:
            end = s+m
            rows = []
            for y in range((end+1)//2):
                for lane in (0,16):
                    addr = destination(0,lane,y,end)
                    if addr is not None:
                        rows.append(addr[0])
            self.assertEqual(rows,list(range(end)))
            self.assertEqual((len(rows) & 1), int(m == 2043))
            if m == 2043:
                self.assertTrue(all(destination(3,i,end//2,end) is None for i in range(16,32)))

    def test_canaries_and_no_cross_head_alias(self):
        for start,m in SHAPES:
            end = start+m
            # Inspect every head/channel, both source layouts and all seams.
            for row in {0,31,32,start-1,start,start+1,end-2,end-1}:
                actual = [None]*(8*128)
                seen = set()
                for group in range(4):
                    for seglane in range(16):
                        r,h,seg,src,dst = destination(group,seglane+16*(row%2),row//2,end)
                        self.assertEqual(r,row)
                        for j in range(16):
                            c = seg*16+j
                            local = dst+j
                            self.assertLess(local,end*256)
                            self.assertNotIn((group,local),seen)
                            seen.add((group,local))
                            full = group*256 + local-row*256
                            if row < start:
                                # Physical uint32 word, low-to-high nibble and
                                # affine parameter offset. Distinct K/V tags.
                                word = src+j//8
                                got = (word,j%8,src>>3)
                                expected = ((h*CAP+row)*16+c//8,c%8,(h*CAP+row)*2+c//64)
                                self.assertEqual(got,expected)
                                self.assertNotEqual((word//16)%CAP,start)
                            else:
                                # Current BF16 K and V use their own strides.
                                got = tuple(h*a + (row-start)*b + seg*16*d+j*d
                                            for a,b,d in [(128,1024,1),(m*256,256,2)])
                                self.assertEqual(got,(((row-start)*8+h)*128+c,
                                                      ((h*m+row-start)*128+c)*2))
                            actual[full] = (h,c)
                self.assertEqual(actual,[(h,c) for h in range(8) for c in range(128)])

    def test_gqa_causal_coverage_and_output_reassembly(self):
        for start,m in SHAPES:
            for row in (0,31,32,63,64,1983,1984,m-2,m-1):
                seen = []
                for group in range(4):
                    for qlocal in range(10):
                        q = group*10+qlocal
                        # Q pointers add a token-major or head-major base.
                        for hs,rs in ((128,5120),(128*m,128)):
                            self.assertEqual(group*10*hs+qlocal*hs+row*rs,q*hs+row*rs)
                        self.assertEqual(2*group+qlocal//5,q//5)
                        dest = ((row//64)*64*10+qlocal)*128+(row%64)*1280
                        self.assertEqual(dest,(row*10+qlocal)*128)
                        self.assertEqual((dest//1280)*5120+group*1280+dest%1280,
                                         (row*40+q)*128)
                        seen.append(q)
                self.assertEqual(seen,list(range(40)))
                self.assertEqual((start+m)-m+row,start+row)
            self.assertEqual((m+63)//64*40,1280)

    def test_replay_deferrals_and_counterexample(self):
        doc = E['public']()
        self.assertEqual(doc['stops'],['busy','swap'])
        self.assertFalse(any(r['exact'] for r in doc['rows']))
        self.assertEqual([r['positions'] for r in doc['rows']],[0,0,4,4,0,0])
        for row in doc['rows']:
            if row['cadence'] == 0:
                self.assertGreater(row['rise_above_chunk8_bytes'],TARGET)
                for key,count in [('mlx_active',2),('mlx_cache',3),('footprint',5)]:
                    slope = row['mean_delta_12_to_15_bytes'][key]
                    self.assertAlmostEqual(slope/doc['shape_delta_per_expansion_bytes'],count,delta=.01)
            else:
                self.assertEqual(row['rise_above_chunk8_bytes'],0)
        geo = doc['geometry']
        self.assertEqual(geo['pair_bytes'],4*geo['stripe_bytes'])
        self.assertIsNone(geo['memory_certificate'])
        self.assertGreater(geo['all_live_final_layer_16k_rounded_extra'],0)
        a = geo['example_last_chunk_bytes']
        self.assertLess(a[2]['nominal_difference'],TARGET)
        self.assertGreater(a[3]['nominal_difference'],TARGET)
        self.assertEqual(geo['charged_reserve_in_fresh_process'],0)
        self.assertEqual(geo['future_chat_projection'],117964800)


if __name__ == '__main__':
    unittest.main()
