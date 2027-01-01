from hashlib import sha256
from pathlib import Path
import re,runpy,unittest
HERE=Path(__file__).resolve().parent
h=runpy.run_path(str(HERE/'host.py'))

class Scope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host,metal=h['material']()
        cls.src=host.decode()
        cls.metal=metal.decode()

    def test_wire(self):
        src=self.src
        raw=h['fixture']()
        self.assertIn('argc!=3 || strcmp(argv[1],"layout53") || strcmp(argv[2],"--barrier")',src)
        self.assertIn('fread(raw.data(),1,total,stdin)==total && fgetc(stdin)==EOF && !ferror(stdin)',src)
        pin=bytes(map(int,re.search(r'pin=\{([0-9,]+)\}',src)[1].split(',')))
        self.assertEqual(sha256(raw).digest(),pin)
        self.assertEqual(len(raw),223)
        self.assertIn('total=223,',src)
        self.assertTrue(raw.endswith(sha256(self.metal.encode()).hexdigest().encode()+b'\n'))
        for bad in (raw[:-1],raw+b' ',b'',b'?'+raw[1:]):
            self.assertNotEqual(sha256(bad).digest(),pin)
        with self.assertRaises(ValueError): h['_render'](src.encode())

    def test_protocol(self):
        tail=self.src
        for step in ('fgetc(stdin)','verifyInput();',"barrier(fd,'R','G');",'MTLCreateSystemDefaultDevice',
                     '@"layout53.metallib"','@"layout53",32','    verify();','initial poison','setBuffer:',
                     'dispatchThreadgroups:','waitUntilCompleted','!cmd.error','    verify();','out.digest();',
                     'fwrite(','!fflush(stdout)',"barrier(fd,'D','E');",'    verify();','hash==out.digest()'):
            self.assertIn(step,tail)
            tail=tail.split(step,1)[1]
        for term in ('fwrite(','dispatchThreadgroups:', 'newBufferWithLength:', 'setBuffer:', 'OS_QUERY_TILE_FD',
                     'poll(&event,1,1500)','SO_NOSIGPIPE','p.threadExecutionWidth==32'):
            self.assertEqual(self.src.count(term),1)
        self.assertEqual(self.src.count('barrier(fd,'),2)

    def test_scope(self):
        for term in ('attention40','setBytes:', 'weights(', 'jobs[','Role ', 'dispatchThreads:', 'setTexture:'):
            self.assertNotIn(term,self.src)
        self.assertEqual(self.metal.count('[[buffer('),1)
        self.assertIn('kernel void layout53(device uint4* out [[buffer(0)]]',self.metal)
        self.assertNotIn('.run(',self.metal)
        self.assertIn('setBuffer:out.b offset:guard atIndex:0',self.src)
        self.assertIn('MTLSizeMake(3,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)',self.src)

    def test_guards(self):
        for term in ('guard=256, limit=300032','p[j]==0xa5 && p[guard+n+j]==0xa5',
                     'memset(b.contents,0xa5,b.length)','out.data()[i]==0xa5',
                     '(out.b.gpuAddress+guard)%guard==0','reinterpret_cast<uintptr_t>(out.data())%guard==0'):
            self.assertIn(term,self.src)
        self.assertEqual(h['SIZE'],9*32*65*16)
        layout=runpy.run_path(str(HERE/'layout.py'))
        for size in (h['SIZE'],300032):
            with self.assertRaises(ValueError): layout['inspect'](b'\xa5'*size)

if __name__=='__main__': unittest.main()
