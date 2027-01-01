import unittest
import numpy as np
import pandas as pd
from run import metrics_reg, bootstrap_mae
class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m=metrics_reg([1,2,3],[1,2,3])
        self.assertEqual(m["mae"],0)
        self.assertEqual(m["r2"],1)
    def test_bootstrap_is_reproducible(self):
        a=bootstrap_mae([1,2,3],[1,1,1],n=20)
        self.assertEqual(a,bootstrap_mae([1,2,3],[1,1,1],n=20))
        self.assertLessEqual(a[0],a[1])
    def test_asymmetric_cost(self):
        from run import decision_metrics
        m=decision_metrics([0,1],[.8,.2],.5)
        self.assertEqual(m["cost_per_record"],3)
        self.assertEqual(m["fn"],1)
if __name__=="__main__":
    unittest.main()
