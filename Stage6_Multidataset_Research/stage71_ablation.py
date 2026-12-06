#!/usr/bin/env python3
"""Stage 7.1: controlled scratch-vs-SSL ablation using Stage 7's exact models.

No held-out dataset enters SSL, supervised fitting, or validation threshold selection.
The held-out source is exploratory when repeatedly studied (especially CATSA).
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from stage71_config import resolve, verify
from stage7_pipeline import (
    PhysioEncoder, build_ssl_from_ubfc, fit_ssl, load_labeled,
    load_ubfc_pairs, metrics, normalize_streams, run_predictions,
    set_seed, split_train_val, train_one,
)

TRIALS = [('residual','scratch'), ('transformer','scratch'),
          ('transformer','ssl'), ('hybrid','scratch'), ('hybrid','ssl')]


def concatenate_ssl(train_streams, ubfc_bundle):
    if ubfc_bundle is None:
        raise ValueError('Self-supervised experiment requested without valid UBFC BVP+EDA pairs')
    other, presence=ubfc_bundle
    streams=[torch.cat([s,x],dim=0) for s,x in zip(train_streams,other)]
    present=torch.cat([torch.ones((len(train_streams[0]),4)),presence],dim=0)
    return streams,present


def conduct(args):
    paths=resolve(args.config);verify(paths)
    labeled=load_labeled(paths['labeled_windows'])
    streams=normalize_streams(labeled)
    y=labeled['target'].astype(int)
    ubfc_pairs=load_ubfc_pairs(paths['ubfc']) if args.ssl_epochs else []
    ubfc=build_ssl_from_ubfc(ubfc_pairs) if ubfc_pairs else None
    if args.ssl_epochs and ubfc is None:
        raise SystemExit('No complete UBFC pairs found. Fix dataset path/file layout before SSL comparison.')
    ubfc_subjects=len(set(r[2] for r in ubfc_pairs))
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.set_num_threads(args.threads)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    selected=[x for x in TRIALS if x[0] in args.architectures.split(',')]
    if not args.ssl_epochs:
        selected=[x for x in selected if x[1]=='scratch']
    if not selected:raise SystemExit('No architectures selected')
    seeds=[int(x) for x in args.seeds.split(',')]
    print(f'Device={device} | UBFC pairs={len(ubfc_pairs)} | UBFC participants={ubfc_subjects}',flush=True)
    print('Holdout:',args.holdout,'| experiments:',len(selected)*len(seeds),flush=True)
    all_rows=[]
    for seed in seeds:
        set_seed(seed)
        tr,va,te=split_train_val(labeled,args.holdout,seed)
        split={'seed':seed,'train':sorted(set(labeled['subject'][tr])),
               'validation':sorted(set(labeled['subject'][va])),
               'heldout':sorted(set(labeled['subject'][te]))}
        (out/f'split_seed{seed}.json').write_text(json.dumps(split,indent=2))
        ssl_streams,ssl_presence=(concatenate_ssl([s[tr].clone() for s in streams],ubfc)
                                   if ubfc is not None else (None,None))
        for arch,mode in selected:
            tag=f'{arch}_{mode}_seed{seed}'; dest=out/tag
            report_file=dest/'report.json'
            if args.resume and report_file.exists():
                print('SKIP completed:',tag,flush=True)
                all_rows.append(json.loads(report_file.read_text()));continue
            dest.mkdir(parents=True,exist_ok=True)
            # Seed identically for scratch and pretraining starts; reproducible within env.
            set_seed(seed)
            init=None;t0=time.monotonic()
            if mode=='ssl':
                encoder=PhysioEncoder(arch).to(device)
                fit_ssl(encoder,ssl_streams,ssl_presence,args.ssl_epochs,args.batch,args.lr,device)
                init={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()}
                torch.save({'arch':arch,'seed':seed,'state_dict':init,'kind':'masked-patch reconstruction',
                            'ubfc_pairs':len(ubfc_pairs)},dest/'ssl_checkpoint.pt')
                del encoder
            model,cut,epoch,val_bacc=train_one(arch,streams,y,tr,va,device,args.epochs,
                         args.batch,args.lr,args.patience,init_state=init,loss_name=args.loss)
            presence=torch.ones((len(y),4),dtype=torch.float32) if arch!='residual' else None
            prob=run_predictions(model,streams,te,device,mask=presence)
            m=metrics(y[te],prob,cut)
            report={'name':tag,'architecture':arch,'initialization':mode,'seed':seed,
                    'holdout_source':args.holdout,'best_epoch':epoch,'threshold':cut,
                    'validation_balanced_accuracy':val_bacc,'test':m,
                    'training_subjects':len(set(labeled['subject'][tr])),
                    'validation_subjects':len(set(labeled['subject'][va])),
                    'holdout_subjects':len(set(labeled['subject'][te])),
                    'ubfc_subjects_ssl':ubfc_subjects if mode=='ssl' else 0,
                    'ubfc_windows_ssl':len(ubfc_pairs) if mode=='ssl' else 0,
                    'seconds':round(time.monotonic()-t0,2),
                    'warning':'Existing study labels are task proxies, not PTSD episodes. '
                              'Repeated holdout studies are exploratory; no clinical accuracy claim.'}
            torch.save({'arch':arch,'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'report':report},dest/'model.pt')
            np.savez_compressed(dest/'holdout_predictions.npz',index=te,probabilities=prob,
                        target=y[te],subject=labeled['subject'][te])
            report_file.write_text(json.dumps(report,indent=2))
            all_rows.append(report)
            print('FINISHED',tag,'bacc=',m['balanced_accuracy'],'auc=',m['roc_auc'],flush=True)
            del model
    (out/'all_trials.json').write_text(json.dumps(all_rows,indent=2))
    with (out/'leaderboard.csv').open('w',newline='') as f:
        cols=['name','holdout_source','architecture','initialization','seed','best_epoch',
              'threshold','validation_balanced_accuracy','test_balanced_accuracy',
              'test_sensitivity','test_specificity','test_roc_auc','seconds']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in all_rows:
            m=r['test'];w.writerow({'name':r['name'],'holdout_source':r['holdout_source'],
               'architecture':r['architecture'],'initialization':r['initialization'],
               'seed':r['seed'],'best_epoch':r['best_epoch'],'threshold':r['threshold'],
               'validation_balanced_accuracy':r['validation_balanced_accuracy'],
               'test_balanced_accuracy':m['balanced_accuracy'],
               'test_sensitivity':m['sensitivity'],'test_specificity':m['specificity'],
               'test_roc_auc':m['roc_auc'],'seconds':r['seconds']})
    aggregate=[]
    for arch,mode in selected:
        relevant=[r for r in all_rows if (r['architecture'],r['initialization'])==(arch,mode)]
        vals=[r['test']['balanced_accuracy'] for r in relevant if r['test']['balanced_accuracy'] is not None]
        aucs=[r['test']['roc_auc'] for r in relevant if r['test']['roc_auc'] is not None]
        if vals:aggregate.append({'architecture':arch,'initialization':mode,'n_seeds':len(vals),
                                  'test_bacc_mean':float(np.mean(vals)),
                                  'test_bacc_std':float(np.std(vals)),
                                  'test_auc_mean':float(np.mean(aucs)) if aucs else None})
    (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
    print('Results:',out/'aggregate.json',out/'leaderboard.csv',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='dataset_paths.json')
    p.add_argument('--holdout',default='CATSA')
    p.add_argument('--out',default='results/stage71_catsa')
    p.add_argument('--seeds',default='42,123,2026')
    p.add_argument('--architectures',default='residual,transformer,hybrid')
    p.add_argument('--ssl-epochs',type=int,default=25)
    p.add_argument('--epochs',type=int,default=55)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--loss',choices=['focal','weighted_bce'],default='focal')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--cpu',action='store_true')
    conduct(p.parse_args())
