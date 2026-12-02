import numpy as np
from src.data import load_data, training_weights, META
from tests.make_fixture import make

def test_split_and_features(tmp_path):
    p=tmp_path/'fixture.csv'; make(p); splits=load_data(p)
    assert [len(splits[k].y) for k in ['train','validation','test']]==[900,400,500]
    assert not set(META)&set(splits['train'].X.columns)
    assert splits['train'].X.isna().any().any()
    assert not set(splits['train'].ids)&set(splits['test'].ids)
    assert np.isclose(training_weights(splits['train'].w).mean(),1)
