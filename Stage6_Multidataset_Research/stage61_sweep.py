#!/usr/bin/env python3
"""Stage 6.1: exploratory, reproducible grouped raw-signal stress-classifier sweep.

Requires Stage 6 project's train_raw_fusion.py for its verified feature transforms
and original FusionNet baseline. Run inside Stage6_Multidataset_Research.

Important: WESAD/task labels are not PTSD episodes. The existing WESAD/induced
cohorts are exploratory and have been viewed during Stage 5/6 research.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F

try:
    from train_raw_fusion import FusionNet, data_arrays
except ImportError as exc:
    raise SystemExit(
        'Run from your Stage6_Multidataset_Research directory, beside '
        'train_raw_fusion.py; install Stage 6 requirements first.'
    ) from exc

ARCHITECTURES = ('fusion', 'residual', 'multiscale')
LOSSES = ('weighted_bce', 'bce', 'focal')
CAUTION = (
    'Experimental baseline/stress-task labels are NOT PTSD episodes. '
    'Existing WESAD/induced cohorts are exploratory, not an untouched external '
    'test. Test performance is not a clinical accuracy or false-alerts/day estimate.'
)


class ResidualUnit(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(ch, ch, 5, padding=2*dilation, dilation=dilation),
            nn.GroupNorm(4, ch), nn.GELU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.GroupNorm(4, ch),
        )
    def forward(self, x):
        return F.gelu(x + self.block(x))


class ResidualBranch(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, 9, stride=8, padding=4),
            nn.GroupNorm(4, 24), nn.GELU(),
            ResidualUnit(24, 1),
            nn.Conv1d(24, 32, 5, stride=4, padding=2),
            nn.GroupNorm(4, 32), nn.GELU(),
            ResidualUnit(32, 2),
            nn.AdaptiveAvgPool1d(1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


class ResidualFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(ResidualBranch(c) for c in (1,1,1,3))
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(.3), nn.Linear(64, 1)
        )
    def forward(self, *signals):
        z = torch.cat([b(x) for b,x in zip(self.branches, signals)], dim=1)
        return self.head(z).flatten()


class MultiScaleBranch(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 16, 9, stride=8, padding=4),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv1d(16, 16, 5, stride=4, padding=2),
            nn.GroupNorm(4, 16), nn.GELU(),
        )
        self.scales = nn.ModuleList(
            nn.Conv1d(16, 16, k, padding=k//2) for k in (3,7,15)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
    def forward(self, x):
        z = self.stem(x)
        return torch.cat([self.pool(F.gelu(layer(z))).flatten(1)
                          for layer in self.scales], dim=1)


class MultiScaleFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(MultiScaleBranch(c) for c in (1,1,1,3))
        self.head = nn.Sequential(
            nn.Linear(192, 80), nn.GELU(), nn.Dropout(.35),
            nn.Linear(80, 1),
        )
    def forward(self, *signals):
        return self.head(torch.cat([b(x) for b,x in zip(self.branches, signals)], dim=1)).flatten()


def build_model(name):
    if name == 'fusion': return FusionNet()
    if name == 'residual': return ResidualFusion()
    if name == 'multiscale': return MultiScaleFusion()
    raise ValueError(f'Unknown architecture: {name}')


def split_by_subject(y, subjects, seed=42):
    """Exact Stage 6 split recipe with independently fixed random seed.

    Split only on subject IDs. Changing initialization seeds does not change
    membership; every trial is evaluated on the same validation participants.
    """
    ids = np.arange(len(y))
    dev, test = next(GroupShuffleSplit(
        n_splits=1, test_size=.20, random_state=seed
    ).split(ids, y, subjects))
    tr_rel, val_rel = next(GroupShuffleSplit(
        n_splits=1, test_size=.25, random_state=seed+1
    ).split(dev, y[dev], subjects[dev]))
    indices = {'train': dev[tr_rel], 'val': dev[val_rel], 'test': test}
    for name, idx in indices.items():
        if set(np.unique(y[idx])) != {0,1}:
            raise ValueError(f'{name} has one target class; try another --split-seed')
    a,b,c = [set(subjects[indices[k]]) for k in ('train','val','test')]
    assert not a.intersection(b) and not a.intersection(c) and not b.intersection(c)
    return indices


def classification_metrics(y, p, cut):
    y=np.asarray(y, dtype=int)
    p=np.asarray(p, dtype=float)
    pred=(p>=cut).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    sens=tp/(tp+fn) if tp+fn else None
    spec=tn/(tn+fp) if tn+fp else None
    bacc=(sens+spec)/2 if sens is not None and spec is not None else None
    auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    return {
        'n':int(len(y)), 'n_baseline':int((y==0).sum()), 'n_stress':int((y==1).sum()),
        'tn':tn,'fp':fp,'fn':fn,'tp':tp,
        'balanced_accuracy':bacc, 'sensitivity':sens, 'specificity':spec,
        'precision':tp/(tp+fp) if tp+fp else None,
        'roc_auc':auc,
    }


def select_threshold(y, p, src, policy, min_sensitivity, min_specificity=0.0, cuts=None):
    """Tune threshold ONLY on validation labels; source-macro guards domain bias."""
    if cuts is None: cuts=np.linspace(.15,.85,29)
    records=[]
    for cut in cuts:
        pooled=classification_metrics(y,p,float(cut))
        by_source={str(s):classification_metrics(np.asarray(y)[src==s],
                                                   np.asarray(p)[src==s],float(cut))
                   for s in sorted(set(src))}
        complete=[v['balanced_accuracy'] for v in by_source.values()
                  if v['balanced_accuracy'] is not None]
        if policy=='source_macro' and len(complete)>=2:
            score=float(np.mean(complete))
        elif policy=='worst_source' and len(complete)>=2:
            score=float(np.min(complete))
        else:
            score=float(pooled['balanced_accuracy'])
        records.append({'threshold':float(cut),'objective':score,
                        'bacc':pooled['balanced_accuracy'],
                        'sensitivity':pooled['sensitivity'],
                        'specificity':pooled['specificity'],
                        'source_bacc':{k:v['balanced_accuracy'] for k,v in by_source.items()}})
    feasible=[r for r in records if r['sensitivity'] is not None and
              r['specificity'] is not None and
              r['sensitivity']>=min_sensitivity and
              r['specificity']>=min_specificity]
    candidates=feasible if feasible else records
    # Tie-break for improved stress recall, then balanced score, then fewer FPs.
    chosen=max(candidates,key=lambda r:(r['objective'],r['sensitivity'],
                                         r['bacc'],r['specificity']))
    return chosen, bool(feasible)


def signature(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class CachedSignals:
    def __init__(self, xs, y, device):
        self.device=device
        num=sum(x.nbytes for x in xs)+y.nbytes
        can_cache=False
        if device.type=='cuda':
            free,total=torch.cuda.mem_get_info(device)
            can_cache=num < .35 * free
        self.cached=can_cache
        loc=device if can_cache else torch.device('cpu')
        self.signals=[torch.from_numpy(np.ascontiguousarray(x)).to(loc) for x in xs]
        self.y=torch.tensor(y,dtype=torch.float32,device=loc)
        print(f'Samples cached on {loc}; stream size={num/2**20:.1f} MiB')
    def get(self, ids):
        idx=torch.as_tensor(ids,dtype=torch.long,device=self.y.device)
        xs=[x.index_select(0,idx).to(self.device) for x in self.signals]
        return xs,self.y.index_select(0,idx).to(self.device)


@torch.no_grad()
def infer_prob(model, ds, indices, batch_size):
    model.eval()
    out=[]
    for start in range(0,len(indices),batch_size):
        xs,_=ds.get(indices[start:start+batch_size])
        out.append(torch.sigmoid(model(*xs)).float().cpu().numpy())
    return np.concatenate(out)


def loss_for(logits, target, lossname, pos_weight):
    if lossname=='bce':return F.binary_cross_entropy_with_logits(logits,target)
    if lossname=='weighted_bce':
        return F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight)
    if lossname=='focal':
        base=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
        pt=torch.exp(-base)
        # Balance classes without assuming dataset prevalence is true prevalence.
        alpha=torch.where(target>0.5, .5, .5)
        return (alpha*((1-pt)**2)*base).mean()
    raise ValueError(lossname)


def train_trial(ds, y, src, ids, arch, lossname, seed, args):
    set_seed(seed)
    model=build_model(arch).to(ds.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    neg=int((y[ids['train']]==0).sum()); pos=int((y[ids['train']]==1).sum())
    pos_weight=torch.tensor(neg/max(1,pos),device=ds.device,dtype=torch.float32)
    use_amp=args.amp=='fp16' and ds.device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    best=-float('inf');best_feasible=False;best_state=None;best_epoch=None
    stagnant=0; history=[]
    started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        rng=np.random.default_rng(seed+epoch*10007)
        shuffled=rng.permutation(ids['train'])
        for start in range(0,len(shuffled),args.batch_size):
            xs,targets=ds.get(shuffled[start:start+args.batch_size])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=ds.device.type,
                                dtype=torch.float16 if ds.device.type=='cuda' else torch.bfloat16,
                                enabled=use_amp):
                logits=model(*xs)
                loss=loss_for(logits,targets,lossname,pos_weight)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Non-finite training loss: {arch}/{lossname}/{seed}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),5.0)
            scaler.step(optimizer);scaler.update()
            losses.append(float(loss.detach().cpu()))
        vp=infer_prob(model,ds,ids['val'],args.batch_size*2)
        choice,feasible=select_threshold(y[ids['val']],vp,src[ids['val']],
                                        args.objective,args.min_val_sensitivity,
                                        args.min_val_specificity)
        value=choice['objective']
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),
                        'val_objective':value,'val_balanced_accuracy':choice['bacc'],
                        'val_sensitivity':choice['sensitivity'],
                        'val_specificity':choice['specificity'],
                        'threshold':choice['threshold'],
                        'meets_constraints':feasible})
        if (best_state is None or (feasible and not best_feasible) or
            (feasible == best_feasible and value>best+args.min_delta)):
            best=value;best_feasible=feasible;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            stagnant=0
        else:
            stagnant+=1
        if stagnant>=args.patience:break
    duration=time.perf_counter()-started
    assert best_state is not None
    model.load_state_dict(best_state)
    vp=infer_prob(model,ds,ids['val'],args.batch_size*2)
    choice,feasible=select_threshold(y[ids['val']],vp,src[ids['val']],
                                    args.objective,args.min_val_sensitivity,
                                    args.min_val_specificity)
    row={
        'architecture':arch,'loss':lossname,'seed':int(seed),
        'best_epoch':int(best_epoch),'epochs_ran':int(len(history)),
        'threshold':choice['threshold'],'val_objective':choice['objective'],
        'val_balanced_accuracy':choice['bacc'],
        'val_sensitivity':choice['sensitivity'],'val_specificity':choice['specificity'],
        'val_source_bacc':choice['source_bacc'],
        'met_val_sensitivity_and_specificity_constraints':feasible,
        'duration_seconds':round(duration,3),
        'n_parameters':sum(v.numel() for v in model.parameters()),
    }
    return model, row, history


def save_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def cli(argv=None):
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--data',default='data/raw_windows_all.npz')
    ap.add_argument('--out',default='results/stage61_sweep')
    ap.add_argument('--architectures',default=','.join(ARCHITECTURES))
    ap.add_argument('--losses',default=','.join(LOSSES))
    ap.add_argument('--seeds',default='42,123,2026')
    ap.add_argument('--split-seed',type=int,default=42,
                    help='Subject split seed; 42 reproduces Stage 6 split.')
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--patience',type=int,default=12)
    ap.add_argument('--min-delta',type=float,default=1e-4)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--weight-decay',type=float,default=1e-3)
    ap.add_argument('--objective',choices=['source_macro','worst_source','global_bacc'],default='source_macro')
    ap.add_argument('--min-val-sensitivity',type=float,default=0.55)
    ap.add_argument('--min-val-specificity',type=float,default=0.65)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--amp',choices=['off','fp16'],default='off')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-trials',type=int,default=0,help='0=all; for smoke tests use 1')
    ap.add_argument('--resume',action='store_true',help='Skip completed trials if config/data hash matches')
    args=ap.parse_args(argv)
    args.architectures=[x.strip() for x in args.architectures.split(',') if x.strip()]
    args.losses=[x.strip() for x in args.losses.split(',') if x.strip()]
    args.seeds=[int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    if set(args.architectures)-set(ARCHITECTURES):ap.error('Unknown --architectures')
    if set(args.losses)-set(LOSSES):ap.error('Unknown --losses')
    if len(args.seeds)!=len(set(args.seeds)):ap.error('Duplicate seeds')
    if not (0<=args.min_val_sensitivity<=1):ap.error('Invalid min-val-sensitivity')
    if not (0<=args.min_val_specificity<=1):ap.error('Invalid min-val-specificity')
    if args.epochs<1 or args.patience<1 or args.batch_size<1:ap.error('Expected positive epochs/patience/batch')
    return args


def main(argv=None):
    args=cli(argv)
    torch.set_num_threads(max(1,args.threads))
    if args.device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but torch.cuda.is_available() is false')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    if device.type=='cuda':
        print('CUDA:',torch.cuda.get_device_name(0),
              f'visible VRAM {torch.cuda.get_device_properties(0).total_memory/2**30:.2f} GiB')
    else:print('CPU mode (smoke test suggested)')
    path=Path(args.data)
    if not path.is_file():raise SystemExit(f'Could not find {path}; run setup_stage6.py --build first')
    xs,y,subjects,src=data_arrays(path)
    ids=split_by_subject(y,subjects,args.split_seed)
    for label,idx in ids.items():
        print(f'{label}: {len(idx)} windows, {len(set(subjects[idx]))} subjects, '
              f'stress={int(y[idx].sum())}, '
              f'sources={dict(zip(*np.unique(src[idx],return_counts=True)))}')
    ds=CachedSignals(xs,y,device)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    trials=[(a,l,s) for a in args.architectures for l in args.losses for s in args.seeds]
    if args.max_trials:trials=trials[:args.max_trials]
    cfg={'data_sha256':signature(path), 'data_path':str(path.resolve()),
         'train_subjects':sorted(set(subjects[ids['train']])),
         'val_subjects':sorted(set(subjects[ids['val']])),
         'test_subjects':sorted(set(subjects[ids['test']])),
         'split_seed':args.split_seed, 'architectures':args.architectures,
         'losses':args.losses,'seeds':args.seeds,'epochs':args.epochs,
         'patience':args.patience,'min_delta':args.min_delta,
         'batch_size':args.batch_size,'lr':args.lr,
         'weight_decay':args.weight_decay,'objective':args.objective,
         'min_val_sensitivity':args.min_val_sensitivity,
         'min_val_specificity':args.min_val_specificity,
         'amp':args.amp,'max_trials':args.max_trials}
    cfgfile=out/'run_config.json'
    if cfgfile.exists():
        previous=json.loads(cfgfile.read_text())
        if previous!=cfg:
            raise SystemExit('Output folder has a different config/dataset. '
                             'Use a new --out directory to prevent mixed trials.')
    else:save_json(cfgfile,cfg)
    print(f'Starting {len(trials)} trials, validation-only selection. Test is evaluated once at the end.')
    rows=[]
    for i,(architecture,lossname,seed) in enumerate(trials,1):
        key=f'{architecture}_{lossname}_s{seed}'
        jpath=out/'trials'/f'{key}.json'; cpath=out/'checkpoints'/f'{key}.pt'
        print(f'[{i}/{len(trials)}] {key}',flush=True)
        if args.resume and jpath.is_file() and cpath.is_file():
            row=json.loads(jpath.read_text())
            print(f'  resumed: val_obj={row["val_objective"]:.3f}',flush=True)
        else:
            model,row,history=train_trial(ds,y,src,ids,architecture,lossname,seed,args)
            cpath.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'architecture':architecture,'loss':lossname,'seed':seed,
                        'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},cpath)
            save_json(jpath,row);save_json(out/'history'/f'{key}.json',history)
            del model
            print(f'  val_obj={row["val_objective"]:.3f} '
                  f'val_bacc={row["val_balanced_accuracy"]:.3f} '
                  f'val_rec={row["val_sensitivity"]:.3f} '
                  f'cut={row["threshold"]:.3f} '
                  f'best_epoch={row["best_epoch"]} '
                  f'elapsed={row["duration_seconds"]:.1f}s',flush=True)
        rows.append(row)
        pd.DataFrame(rows).drop(columns=['val_source_bacc']).to_csv(out/'leaderboard_progress.csv',index=False)
    leaderboard=pd.DataFrame(rows).sort_values(
        ['met_val_sensitivity_and_specificity_constraints','val_objective',
         'val_sensitivity','val_balanced_accuracy','val_specificity'],
        ascending=False
    ).reset_index(drop=True)
    leaderboard.to_csv(out/'leaderboard.csv',index=False)
    winner=leaderboard.iloc[0].to_dict()
    key=f'{winner["architecture"]}_{winner["loss"]}_s{winner["seed"]}'
    print('Winner selected on validation ONLY:',key,
          f'objective={winner["val_objective"]:.4f} threshold={winner["threshold"]:.3f}')
    ckpt=torch.load(out/'checkpoints'/f'{key}.pt',map_location='cpu',weights_only=True)
    set_seed(int(winner['seed']))
    bestmodel=build_model(winner['architecture']).to(device)
    bestmodel.load_state_dict(ckpt['state_dict'])
    threshold=float(winner['threshold'])
    vp=infer_prob(bestmodel,ds,ids['val'],args.batch_size*2)
    tp=infer_prob(bestmodel,ds,ids['test'],args.batch_size*2)
    report={
        'selection':'Architecture, loss, seed, epoch and threshold selected ONLY using validation subjects.',
        'status':'Exploratory; WESAD/induced datasets have been inspected in previous stages.',
        'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',
        'n_trials':len(trials), 'winning_trial':winner, 'threshold':threshold,
        'split':{k:{'n_windows':int(len(v)), 'n_subjects':int(len(set(subjects[v]))),
                     'source_counts':{str(s):int((src[v]==s).sum()) for s in sorted(set(src[v]))}}
                 for k,v in ids.items()},
        'validation':classification_metrics(y[ids['val']],vp,threshold),
        'test':classification_metrics(y[ids['test']],tp,threshold),
        'test_by_source':{str(s):classification_metrics(y[ids['test']][src[ids['test']]==s],
                                                        tp[src[ids['test']]==s],threshold)
                          for s in sorted(set(src[ids['test']]))},
        'caution':CAUTION,
    }
    save_json(out/'selected_model_report.json',report)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in bestmodel.state_dict().items()},
                'architecture':winner['architecture'], 'threshold':threshold,
                'source':'Stage 6.1 exploratory research',
                'preprocessing':'train_raw_fusion.data_arrays',
                'dataset_sha256':cfg['data_sha256']},out/'selected_model.pt')
    pd.DataFrame({'subject':subjects[ids['test']], 'source':src[ids['test']],
                  'target':y[ids['test']], 'score':tp,
                  'prediction':(tp>=threshold).astype(int)}).to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame({'subject':subjects[ids['val']], 'source':src[ids['val']],
                  'target':y[ids['val']], 'score':vp,
                  'prediction':(vp>=threshold).astype(int)}).to_csv(out/'validation_predictions.csv',index=False)
    print('\nSELECTED MODEL — EXPLORATORY HELD-SUBJECT TEST')
    print(json.dumps({'winner':key, 'test':report['test'],
                      'test_by_source':report['test_by_source']},indent=2))
    print('Saved:',out.resolve())
    return report


if __name__=='__main__':
    main()
