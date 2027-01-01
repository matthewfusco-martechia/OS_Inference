from pathlib import Path
import runpy,unittest,hashlib
from unittest.mock import patch
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here/'boundary.py'))
g=a['compare'].__globals__
sha=lambda b:hashlib.sha256(b).hexdigest()
def data(label,n):
    return hashlib.shake_128(label.encode()).digest(n)

def make():
    # Independent layout, time-major native writes and six separately accumulated stock planes.
    m,h,cap=3,2,9
    labels=[sha(data('x'+str(c),32)) for c in range(2)]
    labels.extend(sha(str(i).encode()) for i in range(84))
    service=bytearray()
    stocks=[]
    inputs=[]
    for layer in (0,1):
        stock=bytearray()
        planes=[bytearray(h*cap*w) for w in (64,4,4)*2]
        inputs.append([])
        for c in (0,1):
            j=2*layer+c
            token=lambda tag,n:data(str(j)+tag,n)
            n=m*h*256
            q,k,v=token('q',5*n),token('k',n),token('v',n)
            inputs[layer]+=[q,k,v]
            regular=[q,k,v,token('pastk',c*n)+k,token('pastv',c*n)+v,token('context',5*n)]
            packed=[bytearray() for _ in range(3)]
            for side in (0,1):
                for row in range(m):
                    for head in range(h):
                        for i,w in enumerate((64,4,4)):
                            value=token(str((side,row,head,i)),w)
                            packed[i]+=value
                            ix=3*side+i
                            offset=w*(cap*head+c*m+row)
                            planes[ix][offset:offset+w]=value
            stock+=b''.join(regular+planes)
            for ordinal,buf in zip([4,5,3,9,10,11,6,7,8],regular+packed):
                labels[2+j*21+ordinal]=sha(buf)
                service+=buf
        stocks.append(bytes(stock))
    ledger=''.join(labels).encode()
    service=(sha(b'fixed')+sha(ledger)).encode()+ledger+service
    return service,stocks,inputs

class Test(unittest.TestCase):
    def test_contract(self):
        dims=list(a['layout']())
        self.assertEqual(len(dims),24)
        self.assertEqual(dims[12][2],69926912)
        self.assertEqual(dims[15][4],(4096,8,128))
        self.assertEqual(dims[18][4],(8,9728,16))
        self.assertEqual(dims[23][4],(8,9728,2))
        self.assertEqual(sum(row[3] for row in dims),148242432)
        self.assertEqual(sum(dims[i][3] for i in (0,1,2,12,13,14)),58720256)
        self.assertEqual(a['SERVICE_SIZE'],249*2**20+5632)
        self.assertEqual(len(set(a[k] for k in ('SERVICE_HOST','READER','PROBE'))),3)
        self.assertEqual(sha((here/'boundary.py').read_bytes()),'2136706bb5ef03a0d9dacbd953d6e7cf50e529c8ce68d25f2b3c4df5b7ad556a')

class Small(unittest.TestCase):
    def setUp(self):
        self.raw,self.stocks,self.parts=make()
        p=patch.dict(g,M=3,HEADS=2,CAP=9,SERVICE_SIZE=len(self.raw),STOCK_SIZE=len(self.stocks[0]),
                     INPUT_SIZE=sum(map(len,self.parts[0])))
        p.start()
        self.addCleanup(p.stop)
    def args(self,i):
        parts=self.parts[i]
        m=dict(layer=i,service=sha(self.raw),input_sha=sha(b''.join(parts)),blocks=list(map(sha,parts)),
               length=g['INPUT_SIZE'],output_bytes=g['STOCK_SIZE'],reader=a['READER'],probe=a['PROBE'])
        return dict(layer=i,manifest=m,service_sha=m['service'],stock_sha=sha(self.stocks[i]),
                    input_sha=m['input_sha'],service_host_sha=a['SERVICE_HOST'])
    def test_exact(self):
        for i in (0,1):
            r=a['compare'](self.raw,self.stocks[i],**self.args(i))
            self.assertEqual((r['matched'],r['blocks'],r['hidden_verified'],r['model'],r['timing']),
                             (True,24,False,False,False))
    def test_every_block(self):
        for c,field,offset,size,_,_ in a['layout']():
            for index in (offset,offset+size-1):
              with self.subTest(chunk=c,field=field,index=index):
                b=bytearray(self.stocks[1])
                b[index]^=1
                with self.assertRaises(a['Mismatch']) as fault:
                    a['compare'](self.raw,bytes(b),**dict(self.args(1),stock_sha=sha(b)))
                x=fault.exception.report
                self.assertEqual((x['chunk'],x['field'],x['wire_byte']),(c,field,index))
                self.assertEqual(set(x),set('matched layer chunk field region byte row head component wire_byte hidden_verified model timing'.split()))
    def test_regions(self):
        dims=list(a['layout']())
        for index,rel,region in [(6,3*64,'padding'),(18,9*64+63,'retained'),(21,4*64,'append'),
                                 (23,8*4,'padding'),(15,0,'history'),(16,3*2*256,'current')]:
            b=bytearray(self.stocks[0])
            absolute=dims[index][2]+rel
            b[absolute]^=128
            with self.assertRaises(a['Mismatch']) as fault:
                a['compare'](self.raw,bytes(b),**dict(self.args(0),stock_sha=sha(b)))
            self.assertEqual(fault.exception.report['region'],region)
            self.assertEqual(fault.exception.report['wire_byte'],absolute)
    def test_binding(self):
        opts=self.args(0)
        for change in [dict(layer=True),dict(layer=1),dict(input_sha='a'*64),dict(stock_sha='0'*64),
                       dict(service_host_sha='b'*64),dict(service_sha='c'*64)]:
            with self.assertRaises(ValueError):a['compare'](self.raw,self.stocks[0],**dict(opts,**change))
        for key in ('reader','probe','blocks','output_bytes','length','layer'):
            with self.assertRaises(ValueError):a['compare'](self.raw,self.stocks[0],**dict(opts,manifest=dict(opts['manifest'],**{key:False})))
        for raw in (self.raw[:-1],self.raw[:-1]+bytes([self.raw[-1]^1])):
            with self.assertRaises(ValueError):a['compare'](raw,self.stocks[0],**self.args(0))
        with self.assertRaises(a['Mismatch']):
            a['compare'](self.raw,self.stocks[1],**dict(opts,stock_sha=sha(self.stocks[1])))

if __name__=='__main__':unittest.main()
