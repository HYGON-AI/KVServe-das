"""Deterministic queue replay for HBM KVServe idle batching. Does not need SGLang."""
import unittest
from check_ingress100 import Socket
from lc_ingress_cap import collect

def take(events, initial=(0,), active=False, cap=12, limit=-1, wait=220):
    q=Socket(events)
    rows,time=collect(list(initial),active=active,is_generate=lambda x:isinstance(x,int),
        poll=q.poll,receive=q.receive,wait_ms=wait,limit=limit,clock=q.clock,target=cap)
    return rows,time,q

class Qualification(unittest.TestCase):
    def test_bursts(self):
        # Vary inter-arrival distance for the leading batch. Simulate 9..12
        # arriving inside the original 100ms and check the 4 waiting requests.
        for gap in (0.012,0.011,0.010,0.008):
            for extra in range(31):
                events=[(i*gap+(extra%3)*0.000035,i)for i in range(1,16)]
                got,t,q=take(events)
                self.assertEqual(got,list(range(12)))
                self.assertEqual([x[1]for x in q.arrivals],[12,13,14,15])
                self.assertLessEqual(t,134)
                self.assertGreater(t,87)
    def test_low_load_and_deadline(self):
        for n in range(1,12):
            got,ms,_=take([],range(n))
            self.assertEqual(got,list(range(n)))
            self.assertGreaterEqual(ms,99)
            self.assertLessEqual(ms,101 if n<6 else 221)
            if n>=6:self.assertGreaterEqual(ms,219)
    def test_control_and_active(self):
        for n in range(1,13):
            for val in (False,True):
                got,t,q=take([(0.001,'control')],range(n),active=val)
                if val or n==12:
                    self.assertEqual(got,list(range(n)))
                    self.assertEqual(t,0)
                else:
                    self.assertEqual(got,list(range(n))+['control'])
                    self.assertLess(t,2)
            self.assertEqual(take([],['control'])[1],0)
    def test_order(self):
        for n in range(1,17):
            for gap in (0.0,0.003,0.009,0.013,0.018,0.025):
                for cap in (1,2,4,6,8,12,15,16):
                    for limit in (1,8,12,16,32,-1):
                        arrivals=[(gap*i,i)for i in range(n,24)]
                        got,ms,q=take(arrivals,range(n),cap=cap,limit=limit)
                        self.assertEqual(got+[x[1]for x in q.arrivals],list(range(24)))
                        self.assertLessEqual(ms,221.01)
                        if limit>=0:self.assertLessEqual(len(got),max(n,limit))
    def test_no_busy_wait_on_rollback(self):
        got,ms,q=take([(0.00001,1)],wait=0)
        self.assertEqual((got,ms,q.polls),([0],0,0))
        got,ms,_=take([(0.120,1)],wait=100)
        self.assertEqual(got,[0])
        self.assertLessEqual(ms,101)
if __name__=='__main__':unittest.main()
