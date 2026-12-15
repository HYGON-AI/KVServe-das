"""One-to-one enumeration of the BF16 minimum and BF16 scale of an E5M2 group.
The ID replaces metadata only. Never round a quantized value a second time.
"""
import math,struct,hashlib,functools,sys
from array import array
U16=struct.Struct('<H')
F32=struct.Struct('<f')
U32=struct.Struct('<I')
P16=struct.Struct('<e')
def bf(a):
    bits=U32.unpack(F32.pack(a))[0]
    return ((bits+32767+((bits>>16)&1))>>16)&65535
def fv(b):return F32.unpack(U32.pack(b<<16))[0]
def val(b):return P16.unpack(U16.pack(b<<8))[0]
def pairs():
    tiny=fv(bf(1e-5))
    for lo in map(val,range(256)):
        if math.isnan(lo):continue
        for hi in map(val,range(256)):
            if math.isnan(hi) or hi<lo:continue
            # HIP fmaxf returns the non-NaN argument, including inf-inf here.
            diff=max(tiny,fv(bf(hi-lo)))
            for precision in (2,3):
                yield bf(lo),bf(diff/(precision-1))
    for lo in (float('inf'),-float('inf'),fv(0x7f7f)):
        for n in (1,2):yield bf(lo),bf(tiny/n)
def index(s):
    if s==0x7f80:return 4608
    assert 0x3600<=s<0x4800,hex(s)
    return s-0x3600
@functools.lru_cache(maxsize=1)
def table():
    assert sys.byteorder=='little'
    values=sorted(set(pairs()))
    lows={k:i for i,k in enumerate(sorted({p[0] for p in values}))}
    assert len(values)<65536 and len(lows)<256
    lo=bytearray([255])*65536
    enc=array('H',[65535])*(256*4609)
    dec=array('I',[0x7fc07fc0])*65536
    for code,(a,b) in enumerate(values):
        i=lows[a]
        slot=i*4609+index(b)
        assert enc[slot]==65535
        lo[a]=i
        enc[slot]=code
        dec[code]=a|(b<<16)
    return bytes(lo),enc.tobytes(),dec.tobytes()
def signature():
    return hashlib.sha256(b''.join(table())).hexdigest()
if __name__=='__main__':
    a,b,c=table()
    v=memoryview(b).cast('H');d=memoryview(c).cast('I')
    seen=set()
    cases=0
    for lo,sc in pairs():
        m=v[a[lo]*4609+index(sc)]
        assert m!=65535 and d[m]==(lo|sc<<16)
        seen.add(m)
        cases+=1
    print('PASS',cases,'min/max + level combinations =>',len(seen),'distinct pairs. table hash',signature())
