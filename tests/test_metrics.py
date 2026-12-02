import numpy as np
import pytest
from src.metrics import ams, ams_score, threshold_curve, optimize_threshold

def test_formula():
    s,b=60.,100.
    assert ams(s,b)==pytest.approx(np.sqrt(2*((s+b+10)*np.log(1+s/(b+10))-s)))
    assert ams(0,20)==0
    assert ams(20,0)>ams(20,100)

def test_weighted_selection():
    assert ams_score([1,0,1],[1,1,0],[3,4,9])==pytest.approx(ams(3,4))

def test_exact_threshold_with_ties():
    y=np.array([1,0,1,0,1]); p=np.array([.8,.8,.7,.2,.1],dtype=np.float32).astype(float); w=np.array([4,10,5,90,2])
    ts,a=threshold_curve(y,p,w)
    assert len(ts)==len(np.unique(p))+1
    assert np.allclose(a,[ams_score(y,p>=t,w) for t in ts])
    t,best=optimize_threshold(y,p,w)
    assert best==pytest.approx(max(a)); assert best==pytest.approx(ams_score(y,p>=t,w))

def test_invalid():
    with pytest.raises(ValueError): ams_score([1],[1],[-2])
