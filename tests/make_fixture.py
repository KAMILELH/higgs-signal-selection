"""Artificial fixture for execution tests only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def make(path):
    rng=np.random.default_rng(42); n=1800
    y=rng.binomial(1,.35,n); X=rng.normal(size=(n,30)); X[:,:4]+=y[:,None]*.8; X[rng.random(X.shape)<.05]=-999
    df=pd.DataFrame(X,columns=[f'DER_fixture_{i}' for i in range(30)])
    df['EventId']=np.arange(n); df['Label']=np.where(y,'s','b'); df['KaggleSet']=np.repeat(['t','b','v'],[900,400,500]); df['Weight']=np.where(y,.4,4.); df['KaggleWeight']=df.Weight
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); df.to_csv(path,index=False)
if __name__=='__main__': make(sys.argv[1])
