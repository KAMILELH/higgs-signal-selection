"""Headless plots for EDA (train only) and final test evaluation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
from .metrics import threshold_curve


def save(fig, folder, name):
    fig.tight_layout(); fig.savefig(folder / (name+'.png'), dpi=150); plt.close(fig)


def eda(train, folder):
    X,y,w = train.X,train.y,train.w
    fig,ax=plt.subplots(figsize=(8,6)); X.isna().mean().sort_values().plot.barh(ax=ax)
    ax.set_xlabel('Missing fraction'); save(fig,folder,'train_missingness')
    fig,ax=plt.subplots(); ax.bar(['Background','Signal'],np.bincount(y,minlength=2)); ax.set_ylabel('Events'); save(fig,folder,'train_class_counts')
    fig,ax=plt.subplots();
    for k,label in [(0,'Background'),(1,'Signal')]:
        z=w[(y==k)&(w>0)]; ax.hist(np.log10(z),bins=50,density=True,alpha=.5,label=label)
    ax.legend(); ax.set_xlabel('log10(KaggleWeight)'); save(fig,folder,'train_weights')
    cols=[c for c in ['DER_mass_MMC','DER_mass_vis','DER_mass_transverse_met_lep','PRI_tau_pt'] if c in X]
    if not cols: cols=list(X.columns[:4])
    fig,axes=plt.subplots(2,2,figsize=(10,7));
    for c,ax in zip(cols,axes.flat):
        for k,label in [(0,'Background'),(1,'Signal')]:
            z=X.loc[y==k,c].dropna(); ax.hist(z,bins=40,density=True,alpha=.5,label=label)
        ax.set_title(c); ax.legend(fontsize=8)
    save(fig,folder,'train_feature_distributions')
    fig,ax=plt.subplots(figsize=(11,10)); im=ax.imshow(X.corr(),vmin=-1,vmax=1,cmap='coolwarm');
    ax.set_xticks(range(len(X.columns)),X.columns,rotation=90,fontsize=6); ax.set_yticks(range(len(X.columns)),X.columns,fontsize=6); fig.colorbar(im,ax=ax); save(fig,folder,'train_correlations')


def comparison(val,test,variants,folder):
    fig,ax=plt.subplots();
    for name,model,pv,pt,t in variants:
        fpr,tpr,_=roc_curve(test.y,pt); ax.plot(fpr,tpr,label=name)
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate'); ax.legend(fontsize=8); save(fig,folder,'test_roc')
    fig,ax=plt.subplots();
    for name,model,pv,pt,t in variants:
        precision,recall,_=precision_recall_curve(test.y,pt); ax.plot(recall,precision,label=name)
    ax.set(xlabel='Recall',ylabel='Precision'); ax.legend(fontsize=8); save(fig,folder,'test_precision_recall')
    fig,ax=plt.subplots();
    for name,model,pv,pt,t in variants:
        ts,ams=threshold_curve(val.y,pv,val.w); ax.plot(ts,ams,label=name); ax.axvline(t,alpha=.2)
    ax.set(xlabel='Threshold (validation only)',ylabel='AMS'); ax.legend(fontsize=8); save(fig,folder,'validation_ams')
    for name,model,pv,pt,t in variants:
        fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(test.y,pt>=t,display_labels=['Background','Signal'],ax=ax,colorbar=False); ax.set_title(name+' (test)'); save(fig,folder,name+'_confusion')
        fig,ax=plt.subplots();
        for k,label in [(0,'Background'),(1,'Signal')]: ax.hist(pt[test.y==k],bins=50,density=True,alpha=.5,label=label)
        ax.axvline(t,color='black',linestyle='--'); ax.set_xlabel('Model score'); ax.legend(); save(fig,folder,name+'_scores')
        if name.startswith('logistic'):
            labels=model.named_steps['impute'].get_feature_names_out(test.X.columns); values=model.named_steps['model'].coef_[0]; xlabel='Standardized coefficient'
        else:
            labels=test.X.columns; values=model.feature_importances_; xlabel='XGBoost feature importance (gain)'
        order=np.argsort(np.abs(values))[-12:]; fig,ax=plt.subplots(figsize=(8,5)); ax.barh(np.asarray(labels)[order],values[order]); ax.set_xlabel(xlabel); save(fig,folder,name+'_importance')
