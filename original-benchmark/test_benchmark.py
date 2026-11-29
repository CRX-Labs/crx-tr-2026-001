import unittest
import numpy as np
from benchmark import PAT, P, SHIFT, labels, prior, oracle, generate, observe, article_data

class TestBenchmark(unittest.TestCase):
    def test_truth_table(self):
        np.testing.assert_array_equal(labels(PAT), [0,2,0,2,0,0,1,1])
    def test_prior(self):
        for p in [P,SHIFT]:
            for rho in [0,.7,1]:
                q=prior(p,rho)
                self.assertTrue((q>=0).all()); self.assertAlmostEqual(q.sum(),1)
                np.testing.assert_allclose(q@PAT,p)
    def test_oracle_clean(self):
        np.testing.assert_allclose(oracle(PAT,P,0,0),np.eye(3)[labels(PAT)])
    def test_oracle_noise(self):
        for rho in [0,.7]:
            for f in [.05,.15,.3,.5]:
                q=oracle(PAT,P,rho,f)
                self.assertTrue((q>=0).all()); np.testing.assert_allclose(q.sum(1),1)
                if f==.5:
                    np.testing.assert_allclose(q,np.tile(prior(P,rho)@np.eye(3)[labels(PAT)],(8,1)))
    def test_oracle_independent_enumeration(self):
        for p in [P,SHIFT]:
            for rho in [0,.7]:
                for f in [.05,.15,.3]:
                    ans=[]
                    for obs in PAT:
                        weights=np.zeros(3)
                        for i,x in enumerate(PAT):
                            likelihood=np.prod([1-f if a==b else f for a,b in zip(x,obs)])
                            weights[labels(x[None,:])[0]]+=prior(p,rho)[i]*likelihood
                        ans.append(weights/weights.sum())
                    np.testing.assert_allclose(oracle(PAT,p,rho,f),ans)
    def test_generator(self):
        rng=np.random.default_rng(2026); x=generate(rng,100000,SHIFT,.7)
        np.testing.assert_allclose(x.mean(0),SHIFT,atol=.008)
        obs=observe(rng,x,.15); self.assertAlmostEqual((obs!=x).mean(),.15,delta=.004)
    def test_article_reproducibility(self):
        x,y=article_data(42); x2,y2=article_data(42)
        np.testing.assert_array_equal(x,x2); np.testing.assert_array_equal(y,y2)
        self.assertEqual(len(np.unique(x,axis=0)),8)
        np.testing.assert_array_equal(np.bincount(y),[336,84,180])
if __name__=='__main__': unittest.main()
