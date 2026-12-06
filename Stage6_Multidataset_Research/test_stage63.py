import unittest
import numpy as np
from stage63_domain import numeric_features, features_view, reserve_calibrations,metrics,tune_threshold,training_split

class Tests(unittest.TestCase):
    def test_numeric_sensible(self):
        f=numeric_features(np.sin(np.arange(3840)/10),np.linspace(1,2,240),
                           np.linspace(33,34,240),np.tile([0.,0.,1.],(1920,1)))
        self.assertEqual(f.shape,(23,));self.assertTrue(np.isfinite(f).all())
    def test_calibration_reserved(self):
        feats=np.array([[1,2],[2,3],[4,5],[9,9],[6,7]],dtype=np.float32)
        y=np.array([0,1,0,1,1]);s=np.array(['s1','s1','s2','s2','s3'])
        base,valid,idx,absent=reserve_calibrations(feats,y,s)
        self.assertEqual(idx,{'s1':0,'s2':2});self.assertEqual(absent,['s3'])
        self.assertEqual(valid.tolist(),[False,True,False,True,False])
        self.assertTrue(np.allclose(features_view(feats,base,'delta')[1],[1,1]))
    def test_subject_disjoint(self):
        subjects=np.array([f'S{i}' for i in range(20) for _ in range(2)])
        y=np.tile([0,1],20);idx=np.arange(len(y))
        a,b=training_split(idx,y,subjects,42)
        self.assertFalse(set(subjects[a]) & set(subjects[b]))
    def test_metrics(self):
        res=metrics([0,0,1,1],[.1,.7,.4,.8],.5)
        self.assertEqual((res['tn'],res['fp'],res['fn'],res['tp']),(1,1,1,1))
        c,m=tune_threshold([0,0,1,1],[.1,.2,.8,.9])
        self.assertTrue(.2<c<=.8)

if __name__=='__main__':unittest.main()
