"""Reproducible exploratory Stage 6 benchmark with *held-out participants*.

Uses the feature tables exported by the verified Stage 5 experiment. Does NOT
claim PTSD detection, nor claim unseen protocol validation if model choice was
made with these datasets. Best used to identify whether advanced estimators
help before investing in raw-signal deep learning.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (balanced_accuracy_score, accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix)
from sklearn.base import clone
import joblib

FEATURES = ['eda_mean','eda_std','eda_range','eda_slope','eda_diff_std',
            'temp_mean','temp_std','temp_slope',
            'acc_mag_mean','acc_mag_std','acc_mag_range','acc_jerk_std']
ACCS=[s for s in FEATURES if s.startswith('acc_')]

def load_tables(folder):
    folder=Path(folder)
    w=pd.read_csv(folder/'wesad_features_60s_baseline_stress.csv')
    i=pd.read_csv(folder/'induced_labeled_features.csv')
    # Stage2 feature export kept E4 counts (64 counts = 1 g). Stage5 converted
    # these at training time, whereas induced CSV already contains acceleration in g.
    for a in ACCS:w[a]=w[a].astype(float)/64.
    w['subject']='WESAD_'+w.subject.astype(str)
    w['source']='WESAD'
    i['source']='induced'
    w=w[['subject','source','target']+FEATURES]
    i=i[['subject','source','target']+FEATURES]
    for x in (w,i):
        if not np.isfinite(x[FEATURES].to_numpy()).all():raise ValueError('NaN/inf feature')
        assert set(x.target.unique())=={0,1}
    assert set(w.subject).isdisjoint(set(i.subject)), 'participant ID collision'
    return w,i

def models():
    options={
      'random_forest':RandomForestClassifier(n_estimators=120,max_depth=4,min_samples_leaf=8,
                                             max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=-1),
      'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=160,learning_rate=.035,
                                              max_leaf_nodes=7,l2_regularization=4.0,random_state=42),
    }
    try:
        from catboost import CatBoostClassifier
        options['catboost']=CatBoostClassifier(iterations=240,depth=3,learning_rate=.035,
                  l2_leaf_reg=8,loss_function='Logloss',verbose=False,thread_count=2,random_seed=42)
    except ImportError: pass
    return options

def scores(y,p):
    pred=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':int(len(y)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'accuracy':float(accuracy_score(y,pred)),
            'stress_recall':float(recall_score(y,pred,pos_label=1,zero_division=0)),
            'baseline_recall':float(recall_score(y,pred,pos_label=0,zero_division=0)),
            'stress_precision':float(precision_score(y,pred,zero_division=0)),
            'stress_F1':float(f1_score(y,pred,zero_division=0)),
            'ROC_AUC':float(roc_auc_score(y,p)),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def weights_by_subject_and_source(w,i):
    # Each dataset contributes 1/2 total weight; subjects evenly weighted
    parts=[]
    for data in (w,i):
        weights=1/data.groupby('subject').subject.transform('size').to_numpy(dtype=float)
        weights=weights/(2.*data.subject.nunique())
        parts.append(weights)
    return np.concatenate(parts)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data');ap.add_argument('--out',default='results')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    w,induced=load_tables(a.data)
    gkf=GroupKFold(n_splits=5)
    y=induced.target.to_numpy(dtype=int)
    result=[];predictions=[]
    for name,prototype in models().items():
        probs=np.full(len(induced),np.nan)
        for fold,(tr,te) in enumerate(gkf.split(induced,y,induced.subject)):
            trdata=induced.iloc[tr];tedata=induced.iloc[te]
            train=pd.concat([w,trdata],ignore_index=True)
            if set(train.subject)&set(tedata.subject):raise RuntimeError('Subject leakage')
            clf=clone(prototype)
            sw=weights_by_subject_and_source(w,trdata)
            clf.fit(train[FEATURES],train.target,sample_weight=sw)
            probs[te]=clf.predict_proba(tedata[FEATURES])[:,1]
        assert np.isfinite(probs).all()
        result.append({'model':name,**scores(y,probs)})
        tmp=induced[['subject','source','target']].copy()
        tmp['model']=name;tmp['out_of_fold_score']=probs
        predictions.append(tmp)
        print(name,':',round(result[-1]['balanced_accuracy'],4), 'subject-held-out balanced acc')
        # Research-only trained on all available data for reproduction; do not
        # interpret as independently validated deployment model.
        final=clone(prototype)
        training=pd.concat([w,induced],ignore_index=True)
        final.fit(training[FEATURES],training.target,
                  sample_weight=weights_by_subject_and_source(w,induced))
        joblib.dump({'model':final,'features':FEATURES,'intended_use':'research stress task classification, NOT PTSD'},out/(name+'.joblib'))
    pd.DataFrame(result).to_csv(out/'model_comparison.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'held_subject_predictions.csv',index=False)
    with (out/'manifest.json').open('w') as f:
        json.dump({'protocol':'5 GroupKFold held induced participants; all WESAD subjects in training',
                   'caveat':'exploratory only; repeated reuse of existing datasets, selection bias, no patient labels',
                   'features':FEATURES,'units':'EDA µS / TEMP Celsius / ACC g; WESAD counts converted /64',
                   'metrics':result},f,indent=2)
    print(pd.DataFrame(result).round(3).to_string(index=False))
if __name__=='__main__':main()
