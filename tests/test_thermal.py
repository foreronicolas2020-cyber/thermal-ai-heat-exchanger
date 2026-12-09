import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from thermal_ai import *
class ThermalTests(unittest.TestCase):
    def test_conservation_and_lmtd(self):
        q,th,tc,eps=exchanger(8,10,90,24,700)
        self.assertAlmostEqual(float(q),8*CP*(90-th),places=6)
        self.assertAlmostEqual(float(q),10*CP*(tc-24),places=6)
        self.assertAlmostEqual(float(q),700*AREA*lmtd(90-tc,th-24),places=6)
        self.assertTrue(0<eps<1 and th>24 and tc<90)
    def test_equal_capacity(self):
        q,th,tc,eps=exchanger(8,8,90,24,700)
        self.assertAlmostEqual(float(eps),700*AREA/(8*CP+700*AREA))
        self.assertAlmostEqual(float(lmtd(20,20)),20)
    def test_fouling_monotonic(self):
        q=exchanger(8,10,90,24,1/(1/700+np.array([0,.001,.002])))[0]
        self.assertTrue(np.all(np.diff(q)<0))
    def test_invalid(self):
        with self.assertRaises(ValueError): exchanger(0,10,90,24,700)
        self.assertTrue(np.isnan(lmtd(-2,3)))
    def test_no_cost_no_clean(self):
        plan=cleaning_plan(.001,1e-5,tariff=0)
        self.assertEqual(int(plan.loc[plan.cost_cop.idxmin(),'clean_day']),90)
    def test_generation_and_reproducibility(self):
        a=generate(2,30); b=generate(2,30)
        self.assertTrue(a.equals(b))
        self.assertTrue((a.groupby('campaign').rf_true.diff().dropna()>=0).all())
    def test_fault_filter(self):
        x=generate(1,40); x.loc[10,'th_out']+=20
        self.assertFalse(bool(diagnose(x).loc[10,'valid']))
    def test_cleaning_considers_no_action(self):
        p=cleaning_plan(.001,1e-5)
        self.assertEqual(len(p),91)
        self.assertLessEqual(p.cost_cop.min(),p.iloc[-1].cost_cop)
if __name__=='__main__': unittest.main()
