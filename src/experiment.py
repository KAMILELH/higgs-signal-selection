"""Train and compare models using the official HiggsML splits."""
import argparse, hashlib, json, platform
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits
from .data import load_data, training_weights
from .metrics import optimize_threshold, ams_score, yields
from .models import logistic, xgb
from .plots import eda, comparison

SPACE = dict(n_estimators=[100,300,500], max_depth=[3,5,7], learning_rate=[.01,.05,.1], subsample=[.7,.8,1.], colsample_bytree=[.7,.8,1.], reg_lambda=[1,5,10], min_child_weight=[1,5,10])

def scores(model, X):
    return model.predict_proba(X)[:,1].astype(float)

def run(args):
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty; choose a new --output path.')
    path=Path(args.data); splits=load_data(path)
    train,val,test=[splits[k] for k in ('train','validation','test')]
    counts={k:len(v.y) for k,v in splits.items()}
    if not args.smoke_test and counts != {'train':250000,'validation':100000,'test':450000}:
        raise ValueError(f'Unexpected official split counts: {counts}. Use full CERN CSV.')
    out.mkdir(parents=True,exist_ok=True); figures=out/'figures'; figures.mkdir(); models=out/'models'; models.mkdir()
    print('Split sizes:',counts,flush=True); eda(train,figures)
    search_rows=[]; selected=[]
    for family in ('logistic','xgboost'):
        for weighted in (False,True):
            name=f'{family}_{"weighted" if weighted else "unweighted"}'
            candidates=[{}] if family=='logistic' else [{'n_estimators':args.base_trees}]+(list(ParameterSampler(SPACE,n_iter=args.trials,random_state=args.seed)) if args.trials else [])
            best=None; search_start=perf_counter()
            for i,params in enumerate(candidates):
                model=logistic(args.seed) if family=='logistic' else xgb(args.seed,args.jobs,**params)
                kwargs={}
                if weighted: kwargs['model__sample_weight' if family=='logistic' else 'sample_weight']=training_weights(train.w)
                start=perf_counter(); model.fit(train.X,train.y,**kwargs); seconds=perf_counter()-start
                p=scores(model,val.X); threshold,significance=optimize_threshold(val.y,p,val.w); auc=roc_auc_score(val.y,p)
                search_rows.append(dict(model=name,trial=i,params=json.dumps(params),validation_ams=significance,validation_auc=auc,threshold=threshold,fit_seconds=seconds))
                print(f'{name} trial {i}: validation AMS={significance:.5f}, AUC={auc:.5f}',flush=True)
                if best is None or (significance,auc)>(best['ams'],best['auc']):
                    best=dict(name=name,model=model,pv=p,threshold=threshold,ams=significance,auc=auc,fit_seconds=seconds,params=params)
            best['search_seconds']=perf_counter()-search_start; selected.append(best)
    # Freeze model selection and thresholds before test prediction.
    manifest={}
    for item in selected:
        name=item['name']; model=item['model']; filename=name+('.joblib' if name.startswith('logistic') else '.json')
        if name.startswith('logistic'): joblib.dump(model,models/filename)
        else: model.save_model(models/filename)
        manifest[name]={k:v for k,v in item.items() if k not in ('model','pv','name')}
        manifest[name]['model_file']='models/'+filename
    (out/'selected_models.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    pd.DataFrame(search_rows).to_csv(out/'validation_trials.csv',index=False)
    rows=[]; variants=[]
    for item in selected:
        name,model,pv,t=[item[k] for k in ('name','model','pv','threshold')]
        pt=scores(model,test.X); variants.append((name,model,pv,pt,t))
        thresholds=[('default',.5),('optimized',t)] if name.endswith('_unweighted') else [('optimized',t)]
        for kind,threshold in thresholds:
            pred=pt>=threshold; s,b=yields(test.y,pred,test.w)
            rows.append(dict(experiment=f'E{len(rows)+1:02}',model=name,threshold_type=kind,threshold=threshold,validation_ams=ams_score(val.y,pv>=threshold,val.w),test_ams=ams_score(test.y,pred,test.w),signal_yield=s,background_yield=b,selected_events=int(pred.sum()),accuracy=accuracy_score(test.y,pred),precision=precision_score(test.y,pred,zero_division=0),recall=recall_score(test.y,pred,zero_division=0),f1=f1_score(test.y,pred,zero_division=0),roc_auc=roc_auc_score(test.y,pt),average_precision=average_precision_score(test.y,pt),fit_seconds=item['fit_seconds'],search_seconds=item['search_seconds']))
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False)
    comparison(val,test,variants,figures)
    lr=max((m for m in selected if m['name'].startswith('logistic')),key=lambda m:(m['ams'],m['auc']))
    xb=max((m for m in selected if m['name'].startswith('xgboost')),key=lambda m:(m['ams'],m['auc']))
    def row(m): return metrics[(metrics.model==m['name']) & (metrics.threshold_type=='optimized')].iloc[0]
    l,x=row(lr),row(xb); gain=(x.test_ams/l.test_ams-1)*100 if l.test_ams>0 else None
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    metadata=dict(dataset=str(path),sha256=digest,split_counts=counts,features=list(train.X.columns),seed=args.seed,trials=args.trials,base_trees=args.base_trees,jobs=args.jobs,smoke_test=args.smoke_test,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    title='SYNTHETIC SMOKE TEST — NOT SCIENTIFIC RESULTS' if args.smoke_test else 'Higgs signal selection — benchmark report'
    display=metrics[['experiment','model','threshold_type','threshold','validation_ams','test_ams','roc_auc','f1','signal_yield','background_yield']]
    lines=['| '+' | '.join(display.columns)+' |','| '+' | '.join(['---']*len(display.columns))+' |']
    for r in display.itertuples(index=False,name=None): lines.append('| '+' | '.join(f'{v:.5f}' if isinstance(v,float) else str(v) for v in r)+' |')
    report=f'# {title}\n\n## Method\n\nOfficial t/b/v split. Train on t; tune models and thresholds on b; evaluate frozen choices on v. AMS uses unmodified KaggleWeight. Weighted fitting uses mean-one weights. Classification metrics are unweighted.\n\nSplit sizes: {counts}. Seed: {args.seed}.\n\n## Results\n\n'+'\n'.join(lines)+f'\n\n## Family comparison\n\nPreferred variants chosen by validation AMS, not test results.\n\n- Logistic regression: {lr["name"]}, held-out AMS {l.test_ams:.5f}.\n- XGBoost: {xb["name"]}, held-out AMS {x.test_ams:.5f}.\n- Relative AMS change: {f"{gain:+.2f}%" if gain is not None else "undefined (baseline zero)"}.\n\nSee figures/ for EDA, ROC, precision-recall, AMS curves, confusion matrices and feature importance.\n\n## Limitations\n\nSimulated benchmark, not a new Higgs discovery or production ATLAS analysis. AMS is a regularized challenge proxy, not a full uncertainty-aware significance calculation. Validation reuse may introduce optimism. Test results are descriptive for the predeclared comparisons, not a basis for further tuning. Feature importance is associative, not causal. No uncertainty intervals estimated.\n\n## Source\n\nATLAS HiggsML 2014, https://opendata.cern.ch/record/328.\n'
    (out/'report.md').write_text(report,encoding='utf-8')
    print(display.to_string(index=False)); print(f'Outputs: {out.resolve()}')
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/raw/atlas-higgs-challenge-2014-v2.csv.gz'); p.add_argument('--output',default='results/run')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--jobs',type=int,default=4); p.add_argument('--trials',type=int,default=5,help='Random candidates per XGBoost weighting variant, plus baseline'); p.add_argument('--base-trees',type=int,default=300)
    p.add_argument('--smoke-test',action='store_true',help='Allow artificial fixture counts, mark report synthetic')
    args=p.parse_args()
    if not 0<=args.trials<=2187 or args.jobs<1 or args.base_trees<1: p.error('Invalid trials, jobs or base-trees')
    with threadpool_limits(limits=args.jobs): run(args)

if __name__=='__main__': main()
