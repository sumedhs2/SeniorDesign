#!/usr/bin/env python3
"""Stage 6.3: subject-calibrated, leave-one-dataset-out physiological feature benchmark.

Requires Stage6 raw NPZ (BVP 64 Hz, EDA/TEMP 4 Hz, ACC 32 Hz).
One known baseline window per subject is held OUT of all training and scoring
and used as an optional supervised per-person calibration reference.
CATSA task-vs-baseline is a proxy task, not a physiological/PTSD gold standard.

This is exploratory: all three cohorts have already been examined previously.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RATE = {'BVP': 64, 'EDA': 4, 'TEMP': 4, 'ACC': 32}
REQUIRED = set(RATE)|{'subject','source','target'}


def load_data(paths):
    columns = {k:[] for k in REQUIRED}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            miss=REQUIRED.difference(z.files)
            if miss: raise ValueError(f'{p}: missing fields {sorted(miss)}')
            y=z['target']; n=len(y)
            want={'BVP':(n,3840),'EDA':(n,240),'TEMP':(n,240),'ACC':(n,1920,3)}
            for key,shape in want.items():
                if z[key].shape != shape: raise ValueError(f'{p}: {key} has {z[key].shape}, need {shape}')
            if not set(np.unique(y)).issubset({0,1}): raise ValueError(f'{p}: nonbinary targets')
            for k in REQUIRED:
                v=np.asarray(z[k]); columns[k].append(v)
    merged={k:np.concatenate(v) for k,v in columns.items()}
    subjects=merged['subject'].astype(str); sources=merged['source'].astype(str)
    # Guard against two studies reusing the same participant ID.
    owner={}
    for subj,source in zip(subjects,sources):
        if subj in owner and owner[subj] != source:
            raise ValueError(f'Subject ID {subj!r} appears in studies {owner[subj]!r} and {source!r}; rename IDs')
        owner[subj]=source
    if not all(np.isfinite(merged[k]).all() for k in RATE): raise ValueError('Non-finite raw signals')
    return merged


def slope(y, rate):
    # Half-vs-half is robust to edge artifacts; expressed per minute.
    m = len(y)//2
    return float(np.mean(y[m:])-np.mean(y[:m]))


def numeric_features(bvp,eda,temp,acc):
    """Compute non-fitted, per-window, device-robust (not invariant) features.

    BVP frequency is a proxy for pulse periodicity, NOT verified heart rate/HRV.
    No user label, task time, or study name is included in feature vectors.
    """
    bvp=np.asarray(bvp,dtype=np.float64)
    eda=np.asarray(eda,dtype=np.float64)
    temp=np.asarray(temp,dtype=np.float64)
    acc=np.asarray(acc,dtype=np.float64)
    if any(not np.isfinite(x).all() for x in (bvp,eda,temp,acc)):raise ValueError('Invalid signal')
    # EDA absolute physical units retained for calibration.
    e=np.maximum(eda,0)
    ef=np.diff(e)
    # TEMP physical units, robust spread and trend.
    t=temp
    # ACC in g, gravity/movement separated by first difference and de-meaned magnitude.
    am=np.linalg.norm(acc,axis=1)
    dyn=acc-acc.mean(axis=0,keepdims=True)
    dynmag=np.linalg.norm(dyn,axis=1)
    jerk=np.linalg.norm(np.diff(acc,axis=0),axis=1)
    # PPG/BVP frequency peak in plausible adult beat band with spectral quality ratio.
    b=bvp-np.mean(bvp)
    bsd=float(np.std(b))
    f,p=welch(b,fs=64,nperseg=min(1024,len(b)))
    mask=(f>=0.7)&(f<=3.0)
    band=p[mask]
    if band.size and np.max(band)>0:
        peak=float(f[mask][np.argmax(band)]*60)
        purity=float(np.max(band)/(np.mean(band)+1e-12))
        bandpower=float(np.trapezoid(band, f[mask]))
    else: peak=purity=bandpower=0.0
    quality=float(np.clip((purity-1)/10,0,1)) if bsd>1e-6 else 0.0
    return np.array([
        np.mean(e),np.std(e),np.percentile(e,90)-np.percentile(e,10),slope(e,4),
        np.percentile(ef,90),np.percentile(ef,10),np.mean(np.abs(ef)),
        np.mean(ef>0.01),np.percentile(e,90),
        np.mean(t),np.std(t),slope(t,4),np.percentile(t,90)-np.percentile(t,10),
        np.mean(am),np.std(am),np.mean(dynmag),np.percentile(dynmag,90),
        np.mean(jerk),np.percentile(jerk,90),
        peak, np.log1p(purity),np.log1p(bandpower),quality,
    ],dtype=np.float32)

FEATURE_NAMES=[
    'eda_mean','eda_std','eda_p90_p10','eda_half_delta','eda_diff_p90',
    'eda_diff_p10','eda_abs_diff','eda_rise_fraction','eda_p90',
    'temp_mean','temp_std','temp_half_delta','temp_p90_p10',
    'acc_magnitude_mean','acc_magnitude_std','acc_dynamic_mean','acc_dynamic_p90',
    'acc_jerk_mean','acc_jerk_p90',
    'bvp_freq_proxy_bpm','bvp_spectral_purity','bvp_bandpower_log','bvp_quality_proxy',
]


def extract_all(z, cache_path=None):
    expected=[(str(x),str(s),int(y)) for x,s,y in zip(z['subject'],z['source'],z['target'])]
    # Cache is only valid when exact caller-provided sources are unchanged.
    if cache_path and Path(cache_path).is_file():
        raise ValueError('Automatic feature-cache reuse disabled: raw data might have changed. '
                         'Delete old features and rebuild, or use --features-saved output.')
    feats=np.stack([numeric_features(z['BVP'][i],z['EDA'][i],z['TEMP'][i],z['ACC'][i])
                    for i in range(len(z['target']))])
    if feats.shape != (len(expected),len(FEATURE_NAMES)):raise AssertionError('Unexpected feature shape')
    return feats


def reserve_calibrations(feats,y,subjects,require_all=False):
    """Reserve earliest available baseline window as known calibration; never score it.

    The NPZ order isn't guaranteed chronological; 'earliest' means first in array,
    not actual acquisition time. Calibration is available only if a neutral window
    is explicitly identified. For clinical deployment it must be collected at setup.
    """
    baseline={}
    eval_mask=np.ones(len(y),dtype=bool)
    absent=[]
    for subj in sorted(set(subjects)):
        pos=np.flatnonzero((subjects==subj)&(y==0))
        if not len(pos):
            absent.append(subj)
            continue
        baseline[subj]=int(pos[0]); eval_mask[pos[0]]=False
    if require_all and absent: raise ValueError(f'No known baseline calibration for {len(absent)} subjects: {absent[:8]}')
    # Make per-user mean baseline features visible for both absolute and delta comparisons.
    reference=np.stack([feats[baseline[subj]] if subj in baseline else np.full(feats.shape[1],np.nan)
                        for subj in subjects])
    if absent:
        eval_mask[np.isin(subjects,absent)]=False
        # These rows are excluded from scoring/training, therefore finite placeholders
        # cannot affect model fitting or evaluation. No calibration is fabricated.
        reference[np.isin(subjects,absent)]=0.0
    return reference,eval_mask,baseline,absent


def features_view(features,baseline,mode):
    # All baseline features are measured from an exclusively reserved calibration window.
    # No label/score on the evaluated window is used to normalize itself.
    if mode=='absolute':return features
    if mode=='delta':return features-baseline
    if mode=='hybrid':return np.hstack([features,features-baseline])
    raise ValueError(mode)


def metrics(y,p,cut):
    y=np.asarray(y,int); p=np.asarray(p,float)
    pred=(p>=cut).astype(int)
    tn,fp,fn,tp=(int(i) for i in confusion_matrix(y,pred,labels=[0,1]).ravel())
    sens=tp/(tp+fn) if tp+fn else None
    spec=tn/(tn+fp) if tn+fp else None
    auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None
    return {'n':len(y),'baseline':int((y==0).sum()),'task':int((y==1).sum()),
            'balanced_accuracy':(sens+spec)/2 if sens is not None and spec is not None else None,
            'sensitivity':sens,'specificity':spec,'roc_auc':auc,
            'tn':tn,'fp':fp,'fn':fn,'tp':tp}


def tune_threshold(y,p, min_sensitivity=.55, min_specificity=.60):
    # Only training-source validation subjects are used here.
    choices=[]
    for c in np.arange(.10,.901,.025):
        score=metrics(y,p,float(c))
        if score['balanced_accuracy'] is None:continue
        feasible=score['sensitivity']>=min_sensitivity and score['specificity']>=min_specificity
        choices.append((feasible,score['balanced_accuracy'],score['sensitivity'],score['specificity'],float(c)))
    if not choices:raise ValueError('Validation subjects lack both classes')
    best=max(choices)
    return best[-1], {'feasible':best[0],'bacc':best[1],'sensitivity':best[2],'specificity':best[3]}


def new_model(name,seed):
    if name=='logistic':return make_pipeline(StandardScaler(),LogisticRegression(
        C=0.3,class_weight='balanced',max_iter=3000,random_state=seed))
    if name=='extra_trees':return ExtraTreesClassifier(n_estimators=180,max_features=.75,
        min_samples_leaf=3,class_weight='balanced',n_jobs=4,random_state=seed)
    if name=='hist_gb':return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=9,
        min_samples_leaf=12,l2_regularization=5,learning_rate=.045,random_state=seed)
    raise ValueError(name)


def training_split(train_ids, y,subjects, seed):
    splitter=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed)
    a,b=next(splitter.split(train_ids, y[train_ids],subjects[train_ids]))
    tr,va=train_ids[a],train_ids[b]
    if set(np.unique(y[tr]))!={0,1} or set(np.unique(y[va]))!={0,1}:
        raise ValueError('Training/validation splits missing binary classes; adjust --split-seed')
    assert set(subjects[tr]).isdisjoint(set(subjects[va]))
    return tr,va


def run(z, features, outdir, models, modes, seeds, split_seed):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    y=z['target'].astype(int);subjects=z['subject'].astype(str);sources=z['source'].astype(str)
    base,valid,base_indices,uncalibrated=reserve_calibrations(features,y,subjects)
    if uncalibrated:print(f'Excluded {len(uncalibrated)} subjects lacking neutral calibration: {uncalibrated}',flush=True)
    names=sorted(set(sources));
    if len(names)<3:raise ValueError(f'Require at least 3 distinct dataset sources; got {names}')
    all_rows=[];pred_rows=[]; fold_summaries=[]
    meta={'n_total':len(y),'n_calibration_windows':int((~valid).sum()),
          'n_evaluated_windows':int(valid.sum()),'subject_count':len(set(subjects)),
          'excluded_subjects_without_calibration':uncalibrated,
          'sources':dict(Counter(sources)), 'features':FEATURE_NAMES,
          'models':models,'modes':modes,'seeds':seeds,
          'calibration':'One known neutral task window per participant is excluded from all labels scored and reserved as calibration. Dataset array order may not equal acquisition time.',
          'calibration_required_at_deployment':True,
          'limitation':'Cognitive tasks vs baseline are proxies; no PTSD events. All studies have been viewed; results exploratory.'}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for heldout in names:
        idx_train=np.flatnonzero(valid&(sources!=heldout));idx_test=np.flatnonzero(valid&(sources==heldout))
        if len(idx_test)<1 or len(idx_train)<1:raise ValueError(f'Empty source fold {heldout}')
        tr,va=training_split(idx_train,y,subjects,split_seed)
        assert set(subjects[idx_test]).isdisjoint(set(subjects[tr]))
        assert set(subjects[idx_test]).isdisjoint(set(subjects[va]))
        print(f'\nHoldout {heldout}: train={len(tr)} val={len(va)} test={len(idx_test)}; '
              f'subjects={len(set(subjects[tr]))}/{len(set(subjects[va]))}/{len(set(subjects[idx_test]))}',flush=True)
        evaluated=[]
        for mode in modes:
            X=features_view(features,base,mode)
            for name in models:
                for seed in seeds:
                    model=new_model(name,seed)
                    model.fit(X[tr],y[tr])
                    prob=model.predict_proba(X[va])[:,1]
                    cut,vm=tune_threshold(y[va],prob)
                    rec={'holdout':heldout,'features':mode,'model':name,'seed':seed,'threshold':cut,
                         'val_bacc':vm['bacc'],'val_sensitivity':vm['sensitivity'],
                         'val_specificity':vm['specificity'],'val_feasible':vm['feasible']}
                    evaluated.append((rec,model,X))
                    all_rows.append(rec.copy())
                    print(f'  {mode:8s} {name:11s} seed={seed} val={vm["bacc"]:.3f}',flush=True)
        # Select using validation data only, do not evaluate held-out source in selection.
        feasible=[q for q in evaluated if q[0]['val_feasible']]
        candidates=feasible if feasible else evaluated
        best=max(candidates,key=lambda q:(q[0]['val_bacc'],q[0]['val_sensitivity'],q[0]['val_specificity']))
        record,model,X=best
        prob=model.predict_proba(X[idx_test])[:,1]
        test_stats=metrics(y[idx_test],prob,record['threshold'])
        warnings_for_fold=[]
        if test_stats['baseline']<10 or test_stats['task']<10:
            warnings_for_fold.append('Fewer than 10 windows in one held-out class after reserving calibration; balanced accuracy is highly unstable.')
        summary={'heldout':heldout,'selection':record,'test':test_stats,
                 'warnings':warnings_for_fold,
                 'train_sources':dict(Counter(sources[tr])),
                 'val_sources':dict(Counter(sources[va])),
                 'test_sources':dict(Counter(sources[idx_test])),
                 'n_calibration_subjects_test':len(set(subjects[idx_test]))}
        fold_summaries.append(summary)
        print('  WINNER',record['features'],record['model'],record['seed'],
              'validation',round(record['val_bacc'],3),'holdout',test_stats,flush=True)
        for i,p in zip(idx_test,prob):
            pred_rows.append({'heldout':heldout,'subject':subjects[i],'target':int(y[i]),
                              'score':float(p),'prediction':int(p>=record['threshold'])})
    pd.DataFrame(all_rows).to_csv(out/'validation_leaderboard.csv',index=False)
    pd.DataFrame(pred_rows).to_csv(out/'heldout_predictions.csv',index=False)
    (out/'leave_one_dataset_out.json').write_text(json.dumps(fold_summaries,indent=2)+'\n')
    print('\nSaved:',out.resolve(),flush=True)
    return fold_summaries


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--inputs',nargs='+',default=['data/raw_windows_all.npz','data/catsa_windows.npz'])
    p.add_argument('--out',default='results/stage63_domain')
    p.add_argument('--models',default='logistic,extra_trees,hist_gb')
    p.add_argument('--modes',default='absolute,delta,hybrid')
    p.add_argument('--seeds',default='42,123')
    p.add_argument('--split-seed',type=int,default=42)
    args=p.parse_args(argv)
    args.models=args.models.split(',');args.modes=args.modes.split(',');args.seeds=[int(s) for s in args.seeds.split(',')]
    for x in args.models:
        if x not in ('logistic','extra_trees','hist_gb'):p.error('Unknown model '+x)
    for x in args.modes:
        if x not in ('absolute','delta','hybrid'):p.error('Unknown mode '+x)
    return args


def main(argv=None):
    a=cli(argv)
    print('Loading:',a.inputs,flush=True)
    z=load_data(a.inputs)
    print('Extracting features from',len(z['target']),'60-second windows',flush=True)
    t=time.perf_counter();feat=extract_all(z)
    print('Feature extraction seconds:',round(time.perf_counter()-t,2),flush=True)
    run(z,feat,a.out,a.models,a.modes,a.seeds,a.split_seed)

if __name__=='__main__':main()
