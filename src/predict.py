"""Apply a saved model and frozen threshold to a CSV."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True); p.add_argument('--model',required=True); p.add_argument('--data',required=True); p.add_argument('--output',default='predictions.csv')
    args=p.parse_args(); run=Path(args.run)
    m=json.loads((run/'selected_models.json').read_text())[args.model]; features=json.loads((run/'run_metadata.json').read_text())['features']
    df=pd.read_csv(args.data,skipinitialspace=True); df.columns=df.columns.str.strip()
    X=df[features].apply(pd.to_numeric,errors='raise').replace(-999,np.nan).astype('float32')
    if args.model.startswith('logistic'): model=joblib.load(run/m['model_file'])
    else: model=XGBClassifier(); model.load_model(run/m['model_file'])
    score=model.predict_proba(X)[:,1].astype(float); ids=df.EventId if 'EventId' in df else np.arange(len(df))
    pd.DataFrame({'EventId':ids,'signal_score':score,'selected_as_signal':score>=m['threshold']}).to_csv(args.output,index=False)
if __name__=='__main__': main()
