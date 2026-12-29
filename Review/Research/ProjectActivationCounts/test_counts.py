"""Synthetic rows in memory only. --pbench optionally checks generation without staging."""
import argparse
import copy
import json
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/'stage.py'))
V=runpy.run_path(str(HERE/'verify.py'))
PBENCH=None


def probe(n,one=False):
    row=V['reference'](n)[0]
    row['binary_sha256']='a'*64
    counts=[]
    for chunk in range(4 if n==8192 else 16):
        m=(2048 if n==8192 else 2044)-int(chunk==(3 if n==8192 else 15))
        for layer in range(39):
            for stage in (1,5,7,9):
                d=1 if one or (layer==0 and stage==1) else 1921
                counts.append([chunk,layer,stage,m,d])
    return row,counts


def stderr(row,counts):
    n=row['n']
    payload=f"ACTIVATION_COUNTS {json.dumps([n,counts],separators=(',',':'))}"
    state=f"state {n} {n*46080} {row['cache_sha256']}"
    return (' '.join(row['marker'])+'\n'+state+'\n'+payload+'\n').encode()


class Counts(unittest.TestCase):
    def test_control_geometry_and_elision(self):
        for n,expected,pct in [(8192,624,2.9333519978343063),(32704,2496,2.2041874052920565)]:
            row,counts=probe(n)
            parsed=V['parse'](stderr(row,counts),n)
            r=V['verify'](n,row,parsed)
            self.assertEqual(r['rows'],expected)
            self.assertEqual(r['sites']['7']['live_rows'],39*(n-1))
            self.assertAlmostEqual(r['upper_pct']['64'],pct)
            self.assertTrue(r['below_three_pct'])
            self.assertFalse(r['reuse_authorized'])
            self.assertEqual(row['correct_positions'],8 if n==8192 else 0)
            maybe=V['verify'](n,*probe(n,True))
            self.assertFalse(maybe['below_three_pct'])
            self.assertFalse(maybe['reuse_authorized'])

    def test_reject_extra_output_or_changed_state(self):
        r,c=probe(8192)
        good=stderr(r,c)
        for bad in [good+b'\n',good+b'raw\n',good[:-1],good.replace(b' M5',b' X')+b'x',
                    good.replace(b'M5MORE',b'M5UNIFIED'),good.replace(b'state 8192',b'state 8193'),
                    good.replace(r['cache_sha256'].encode(),b'0'*64),
                    good.replace(b'COUNTS [',b'COUNTS  ['),good.replace(b'[8192,',b'[32704,')]:
            with self.assertRaises(ValueError):
                V['parse'](bad,8192)

    def test_fail_closed_census(self):
        r,c=probe(32704)
        for bad in [c[:-1],c[1:]+c[:1],c[:-1]+c[:1],c+[c[-1]]]:
            with self.assertRaises(ValueError):
                V['parse'](stderr(r,bad),32704)
        for i,j,x in [(0,0,False),(0,1,1),(0,2,2),(0,3,2048),(-1,3,2044),
                      (-1,4,0),(-1,4,True),(-1,4,2044),(-1,4,3.0)]:
            bad=copy.deepcopy(c)
            bad[i][j]=x
            with self.assertRaises(ValueError):
                V['verify'](32704,r,bad)

    def test_reject_wrong_control(self):
        r,c=probe(8192)
        for k,v in [('token_ids',r['token_ids'][:-1]+[r['token_ids'][-1]^1]),
                    ('tokens_sha256','b'*64),('prompt_sha256','c'*64),('reused_tokens',1),
                    ('cache_sha256','0'*64),('active_bytes',r['active_bytes']+1),
                    ('correct_positions',7),('settings',{}),('marker',r['marker'][:-1]),
                    ('completed',1),('binary_sha256',V['reference'](8192)[1]['binary_sha256'])]:
            with self.assertRaises(ValueError):
                V['verify'](8192,dict(r,**{k:v}),c)

    def test_stage_conditions(self):
        record=dict(schema=1,manifest=S['MANIFEST'],inputs=S['INPUTS'],
                    binaries={'8192':'a'*64,'32704':'b'*64})
        self.assertEqual(S['validate'](record),record)
        for k,v in [('schema',True),('inputs','0'*64),('manifest','1'*64),
                    ('binaries',dict.fromkeys(record['binaries'],'c'*64))]:
            with self.assertRaises(ValueError):
                S['validate'](dict(record,**{k:v}))
        for n in S['NAMES']:
            body=S['helper'](n).decode()
            row=V['reference'](n)[0]
            self.assertIn(row['prompt_sha256'],body)
            self.assertIn(row['cache_sha256'],body)
            self.assertIn('x.view(dtype: .uint16).take(indices, axis: 2, stream: .gpu)',body)
            self.assertIn('Int32(1 + $0 * (channels / 8))',body)
            self.assertIn('let fields: [Any] = [n, records]',body)
            self.assertEqual(body.count('asArray('),1)
            self.assertNotIn('@',body)
            with self.assertRaises(ValueError):
                S['transform'](n,'PromptReader.swift','missing anchors')

    def test_optional_sources(self):
        if PBENCH is None:
            self.skipTest('optional private source comparison')
        copied,generated,manifest=S['material'](PBENCH)
        self.assertEqual(len(copied),84)
        self.assertEqual(len(generated),23)
        self.assertEqual(S['digest'](manifest),S['MANIFEST'])
        for n,alias in S['NAMES'].items():
            path=PBENCH/('source'+S['PARENTS'][n])
            changed=[]
            for p in path.glob('*.swift'):
                result=generated['source'+alias+'/'+p.name]
                if result!=p.read_bytes():
                    changed.append(p.name)
                    with self.assertRaises(ValueError):
                        S['transform'](n,p.name,p.read_text()*2)
            self.assertEqual(sorted(changed),(['M5Unified.swift'] if n==32704 else [])+['PromptReader.swift'])
            reader=generated['source'+alias+'/PromptReader.swift'].decode()
            self.assertLess(reader.index('ActivationCounts.only.completed'),reader.index('model.nextTokenLogits'))
            self.assertLess(reader.index('osc_generate('),reader.index('ActivationCounts.only.emit'))
            self.assertIn('cp -R resources/*.bundle',generated['build'+alias+'.sh'].decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--pbench',type=Path)
    args,left=parser.parse_known_args()
    PBENCH=args.pbench
    unittest.main(argv=[__file__]+left)
