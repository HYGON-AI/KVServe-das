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
    first=[23398, 23583, 23372, 23557, 23582, 23773, 23400, 23545, 23384, 23734, 23569, 24134, 23960, 23581, 23584, 23746, 23573, 23775, 23585, 23958, 23920, 23772, 23388, 23961, 24132, 23221, 23360, 23758, 23730, 23776, 23924, 23959, 23390, 23587, 23957, 23401, 23936, 23577, 24314, 23918, 24136, 24130, 23764, 24131, 23396, 24092, 23222, 24096, 24094, 23589, 23778, 24129, 23948, 23403, 24311, 23770, 23541, 24137, 23393, 24313, 23956, 23395, 23962, 23208, 24128, 23579, 24312, 24315, 24500, 24316, 24310, 24271, 24309, 23212, 24273, 24091, 23767, 24272, 23405, 24108, 23728, 24498, 23220, 23591, 23580, 24139, 24681, 24496, 23769, 23963, 23952, 23216, 24676, 23407, 24456, 24495, 23214, 24497, 23780, 24455, 24454, 23418, 24677, 24680, 23965, 24494, 24501, 24849, 24141, 23916, 23954, 24639, 24277, 24504, 24503, 23409, 24120, 23225, 23196, 24270, 24317, 23592, 23232, 23218, 23771, 24453, 24808, 23223, 23224, 23358, 23784, 23782, 24682, 24640, 24090, 23416, 23593, 23590, 24321, 23032, 24144, 25026, 24678, 24679, 24143, 24852, 23397, 24683, 24848, 23034, 23228, 23236, 23781, 23783, 23410, 24127, 23412, 24685, 25386, 23402, 24308, 24124, 24638, 24644, 23602, 23414, 23406, 24142, 23399, 24844, 24319, 24506, 25209, 24289, 24301, 24809, 24810, 23025, 23420, 23234, 23966, 24140, 23955, 23394, 23964, 24637, 24846, 23226, 24850, 24462, 24305, 24684, 24126, 24474, 24642, 24458, 24486, 24660, 24648, 24851, 24811, 24812, 24672, 24814, 24492, 24816, 23785, 24854, 23774, 23594, 24828, 25027, 24847, 25028, 24986, 24508, 24686, 24987, 23787, 24840, 22836, 23777, 24807, 23596, 25029, 23586, 22838, 25023, 25025, 22854, 22660, 22846, 24806, 23230, 24845, 24988, 23041, 22662, 23219, 24985, 23043, 23047, 24269, 24984, 24125, 25024, 23578, 23953, 22666, 24089, 22852, 23227, 23045, 24266, 25022, 23036]
    chosen=set(first)
    values=[values[i] for i in first]+[v for i,v in enumerate(values) if i not in chosen]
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
