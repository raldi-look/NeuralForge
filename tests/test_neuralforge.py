import unittest
from neuralforge import train,synthetic,drift,COLS
class Tests(unittest.TestCase):
    def test_workflow(self):
        model,metrics,ref=train(400)
        self.assertEqual(metrics["holdout_rows"],100)
        self.assertTrue(0<=metrics["roc_auc"]<=1)
        x,_=synthetic(10)
        self.assertEqual(model.predict_proba(x).shape,(10,2))
        self.assertEqual(set(drift(ref,x)),set(COLS))
