"""Test fixed anonymous-pipe schedules and durable reservation refusal."""
from pathlib import Path
import runpy,sys,os,unittest,tempfile,subprocess,time
ROOT=Path(__file__).resolve().parent
m=runpy.run_path(str(ROOT/'owner.py'))
Authority=m['Authority']
TOKEN=b'fixed-test-id-01'+m['EPOCHS']

def restarted():
    folder=Path.cwd()
    m['audit'](folder,TOKEN)
    for token in (TOKEN,b'different-id-002'+m['EPOCHS']):
        try:Authority(token).take(folder,b'Q'+token)
        except FileExistsError:continue
        raise ValueError('replay')

class Owner(unittest.TestCase):
    def folder(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_schedules(self):
        seen=[]
        for row in m['demo']():
            p=row['schedule']
            seen.append((p,row['scope']))
            self.assertEqual(row['committed_after_effect'],0)
            self.assertEqual(row['committed_after_request'],int(p=='during_commit'))
            self.assertEqual(row['accepted'],int(p=='control'))
            self.assertEqual(row['result_bytes_committed'],int(p!='before_commit'))
            for k in ('visible_after_ack','queued_at_ack','queued_at_effect'):
                self.assertEqual(row[k],int(p in ('queued','during_commit')))
            if p!='control':
                e=row['events']
                self.assertLess(e.index('requested'),e.index('effective'))
                self.assertLess(e.index('effective'),e.index('acknowledged'))
                self.assertLess(e.index('acknowledged'),e.index('read_enabled'))
        self.assertEqual(len(set(seen)),7)

    def test_channel_inventory(self):
        orig=m['send']
        from unittest.mock import patch
        for p in m['POSITIONS']:
            writes=[]
            def log(fd,frame,deadline):
                writes.append(frame)
                orig(fd,frame,deadline)
            with patch.dict(m['run'].__globals__,send=log):
                report=m['run'](self.folder(),p)
            self.assertEqual(len(writes[0]),18) # random handle plus public epoch labels
            self.assertEqual(writes[-2:],[b'L' if p=='control' else b'X',b'R'])
            results=writes[1:-2]
            self.assertEqual(len(results),report['result_bytes_committed'])
            self.assertTrue(all(v in (b'0',b'1') for v in results))

    def test_restart(self):
        folder=self.folder()
        auth=Authority(TOKEN)
        auth.take(folder,b'Q'+TOKEN)
        self.assertRaises(ValueError,auth.take,folder,b'Q'+TOKEN)
        self.assertRaises(ValueError,m['audit'],folder,b'X'*18)
        subprocess.run([sys.executable,'-I','-B','-S',str(ROOT/'test_owner.py'),'restart'],
                       cwd=folder,env={},stdin=subprocess.DEVNULL,timeout=3,check=True)
        self.assertTrue(m['audit'](folder,TOKEN))

    def test_partial_record(self):
        folder=self.folder()
        (folder/'spent').write_bytes(b'?')
        self.assertRaises(ValueError,m['audit'],folder,TOKEN)
        self.assertRaises(FileExistsError,Authority(TOKEN).take,folder,b'Q'+TOKEN)

    def test_mismatched_request(self):
        for token in (b'P'+TOKEN,b'Q'+TOKEN[:-1]+b'X',b'Q'+b'?'*18):
            self.assertRaises(ValueError,Authority(TOKEN).take,self.folder(),token)
        for i in range(2):
            a=Authority(TOKEN)
            a.epochs[i]+=1
            self.assertRaises(ValueError,a.take,self.folder(),b'Q'+TOKEN)

    def test_epoch_at_commit(self):
        for i in range(2):
            a=Authority(TOKEN)
            a.take(self.folder(),b'Q'+TOKEN)
            a.epochs[i]+=1 # staleness alone, without pending flag
            a.commit(-1,b'1','control',i,time.monotonic()+1)
            self.assertEqual(a.events[-1],'denied')
            self.assertRaises(ValueError,a.commit,-1,b'1','control',i,time.monotonic()+1)

    def test_timeout(self):
        r,w=os.pipe()
        try:self.assertRaises(TimeoutError,m['receive'],r,1,time.monotonic()+.01)
        finally:
            os.close(r)
            os.close(w)

if __name__=='__main__':
    if sys.argv[1:]==['restart']:restarted()
    else:unittest.main()
