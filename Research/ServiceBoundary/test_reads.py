from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import os,tempfile,runpy,tracemalloc
m=runpy.run_path(str(Path(__file__).with_name('compare.py')))
class Test(TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'mock'
        self.block=bytes(range(255))*9001
        self.path.write_bytes(self.block)
        os.chmod(self.path,0o600)
    def test_all_bytes(self):
        with self.path.open('rb') as file:
            file.seek(257)
            self.assertTrue(m['bytes_equal'](file,self.path,self.block))
            self.assertEqual(file.tell(),257)
        self.assertTrue(m['independent'](self.path,self.block))
    def bad(self,data):
        with self.path.open('rb') as f:
            self.assertRaises((ValueError,OSError),m['bytes_equal'],f,self.path,data)
            self.assertRaises((ValueError,OSError),m['independent'],self.path,data)
    def test_changed_edges(self):
        for i in (0,2**20-1,2**20,2**21,len(self.block)-1):
            self.bad(self.block[:i]+bytes([self.block[i]^1])+self.block[i+1:])
    def test_extent(self):
        for b in (self.block[:-1],self.block+b'x',bytearray(self.block)):self.bad(b)
    def test_link(self):
        os.link(self.path,self.path.with_suffix('.link'))
        self.bad(self.block)
    def test_permission(self):
        self.path.chmod(0o640)
        self.bad(self.block)
    def test_mutated_scan(self):
        old=os.pread
        def change(fd,size,start):
            data=old(fd,size,start)
            if start==0:
                newer=self.path.with_suffix('.new')
                newer.write_bytes(self.block)
                newer.replace(self.path)
            return data
        with self.path.open('rb') as f,patch('os.pread',change):
            self.assertRaises(ValueError,m['bytes_equal'],f,self.path,self.block)
    def test_short(self):
        with self.path.open('rb') as f,patch('os.pread',return_value=b''):
            self.assertRaises(ValueError,m['bytes_equal'],f,self.path,self.block)
    def test_allocation(self):
        # Compare the extra copy only. Keep the first full reference alive in both cases.
        def memory(fn):
            tracemalloc.start()
            try:
                self.assertTrue(fn())
                return tracemalloc.get_traced_memory()[1]
            finally:tracemalloc.stop()
        with self.path.open('rb') as f:
            old=memory(lambda:os.pread(f.fileno(),len(self.block)+1,0)==self.block)
            a=memory(lambda:m['bytes_equal'](f,self.path,self.block))
            b=memory(lambda:m['independent'](self.path,self.block))
        self.assertGreaterEqual(old,len(self.block))
        self.assertLess(max(a,b),m['STRIPE']+65536)
        self.assertLess(max(a,b),old)
