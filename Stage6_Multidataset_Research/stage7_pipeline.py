#!/usr/bin/env python3
"""Stage 7: multimodal masked-patch pretraining + supervised Transformer/hybrid.

Run from Stage6_Multidataset_Research with stage61_sweep.py and train_raw_fusion.py.
The explicit holdout source is excluded from SSL, model fitting and threshold choice.
Task labels describe experimental conditions, not diagnosed stress/PTSD events.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, confusion_matrix

from stage61_sweep import ResidualFusion

RATES={'BVP':64,'EDA':4,'TEMP':4,'ACC':32}
KEYS=tuple(RATES)


def load_labeled(paths):
    buffers={k:[] for k in KEYS+('subject','source','target')}
    for file in paths:
        with np.load(file,allow_pickle=False) as z:
            for k in buffers:
                if k not in z:raise ValueError(f'{file}: missing {k}')
                buffers[k].append(z[k])
    result={k:np.concatenate(v,axis=0) for k,v in buffers.items()}
    n=len(result['target'])
    expected={'BVP':(n,3840),'EDA':(n,240),'TEMP':(n,240),'ACC':(n,1920,3)}
    for k,shape in expected.items():
        if result[k].shape!=shape:raise ValueError(f'{k} has {result[k].shape}, expected {shape}')
    # Prefix IDs even if external datasets happen to use identical subject strings.
    result['subject']=np.array([f'{s}:{g}' for s,g in zip(result['source'].astype(str),result['subject'].astype(str))])
    if not set(np.unique(result['target'])).issubset({0,1}):raise ValueError('Only binary labeled windows supported')
    for s in np.unique(result['source']):
        print(f'  source={s}: {sum(result["source"]==s)} windows; '
              f'{len(set(result["subject"][result["source"]==s]))} subjects')
    return result


def normalize_streams(data):
    """Fixed unsupervised transforms; no fitted test-source statistics."""
    b=np.asarray(data['BVP'],np.float32)
    b=(b-b.mean(axis=1,keepdims=True))/np.maximum(b.std(axis=1,keepdims=True),1e-4)
    b=np.clip(b,-8,8)
    e=np.log1p(np.maximum(np.asarray(data['EDA'],np.float32),0))
    t=(np.asarray(data['TEMP'],np.float32)-33)/8
    a=np.clip(np.asarray(data['ACC'],np.float32),-8,8)
    streams=[b[:,None,:],e[:,None,:],t[:,None,:],a.transpose(0,2,1)]
    if any(not np.isfinite(v).all() for v in streams):raise ValueError('Nonfinite raw data')
    return [torch.from_numpy(np.ascontiguousarray(v)) for v in streams]


def load_ubfc_pairs(root,hop=60):
    """Read ONLY complete BVP/EDA pairs. No video and no inferred stress labels.

    UBFC task duration and initial alignment are assessed from file lengths;
    sample alignment is assumed within each task because timestamps are absent.
    """
    root=Path(root)
    out=[]; stats={'subjects':set(),'pairs':0,'windows':0,'unpaired':0,'invalid':0}
    for folder in sorted(root.glob('s*')):
        if not folder.is_dir():continue
        for task in (1,2,3):
            bfile=folder/f'bvp_{folder.name}_T{task}.csv'
            efile=folder/f'eda_{folder.name}_T{task}.csv'
            if not (bfile.is_file() and efile.is_file()):
                stats['unpaired']+=1;continue
            try:
                b=np.loadtxt(bfile,delimiter=',',dtype=np.float32).reshape(-1)
                e=np.loadtxt(efile,delimiter=',',dtype=np.float32).reshape(-1)
                duration=min(len(b)/64,len(e)/4)
                if (not np.isfinite(b).all() or not np.isfinite(e).all()
                    or abs(len(b)/64-len(e)/4)>3 or duration<60
                    or e.min()<-.05 or e.max()>100):
                    stats['invalid']+=1;continue
                stats['pairs']+=1
                for start in range(0,int(duration)-59,hop):
                    b60=b[start*64:start*64+3840]
                    e60=e[start*4:start*4+240]
                    if len(b60)!=3840 or len(e60)!=240:continue
                    if b60.std()<1e-5:continue
                    out.append((b60.copy(),e60.copy(),folder.name,task))
                    stats['subjects'].add(folder.name);stats['windows']+=1
            except (OSError,ValueError):
                stats['invalid']+=1
    print('UBFC:',{k:(len(v) if isinstance(v,set) else v) for k,v in stats.items()})
    return out


def build_ssl_from_ubfc(pairs):
    if not pairs:return None
    b=np.stack([x[0] for x in pairs]);e=np.stack([x[1] for x in pairs]);n=len(pairs)
    data={'BVP':b,'EDA':e,'TEMP':np.zeros((n,240),np.float32),
          'ACC':np.zeros((n,1920,3),np.float32)}
    tensors=normalize_streams(data)
    return tensors, torch.tensor([[1,1,0,0]]*n,dtype=torch.float32)


class ResidualTokenBlock(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.conv1=nn.Conv1d(d,d,5,padding=2)
        self.conv2=nn.Conv1d(d,d,3,padding=1)
        self.norm1=nn.GroupNorm(8,d);self.norm2=nn.GroupNorm(8,d)
    def forward(self,x):
        z=F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(x+self.norm2(self.conv2(z)))


class PhysioEncoder(nn.Module):
    """60 one-second tokens; sensor masks for missing modalities.

    architecture='transformer': patch embedding + Transformer.
    architecture='hybrid': residual 1D CNN token encoder + Transformer.
    """
    PATCH_WIDTHS=(64,4,4,96)
    def __init__(self,architecture='hybrid',d=64,heads=4,layers=2,dropout=.15):
        super().__init__()
        if architecture not in ('hybrid','transformer'):raise ValueError(architecture)
        if d%heads:raise ValueError('d must be divisible by heads')
        self.architecture=architecture
        self.proj=nn.ModuleList([nn.Linear(n,d) for n in self.PATCH_WIDTHS])
        self.modality_embedding=nn.Parameter(torch.randn(4,d)*.02)
        self.mask_embedding=nn.Parameter(torch.randn(4,d)*.02)
        self.position=nn.Parameter(torch.randn(1,60,d)*.02)
        self.preconv=nn.Sequential(ResidualTokenBlock(d),ResidualTokenBlock(d)) if architecture=='hybrid' else None
        enc=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=4*d,
                    dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(enc,num_layers=layers,enable_nested_tensor=False)
        self.reconstruct=nn.ModuleList([nn.Linear(d,n) for n in self.PATCH_WIDTHS])
        self.classifier=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),
                                      nn.Dropout(dropout),nn.Linear(d,1))

    def patches(self,signals):
        b,e,t,a=signals
        n=b.shape[0]
        return [b.reshape(n,60,64),e.reshape(n,60,4),t.reshape(n,60,4),
                a.reshape(n,3,60,32).permute(0,2,1,3).reshape(n,60,96)]

    def encode(self,signals,presence,hidden=None):
        p=self.patches(signals)
        if hidden is None:hidden=torch.zeros((len(p[0]),60,4),dtype=torch.bool,device=p[0].device)
        pieces=[]
        for i,x in enumerate(p):
            exists=presence[:,i,None,None]
            is_hidden=hidden[:,:,i,None]
            v=self.proj[i](x)+self.modality_embedding[i]
            v=torch.where(is_hidden,self.mask_embedding[i].view(1,1,-1),v)
            pieces.append(v*exists)
        z=sum(pieces)/presence.sum(dim=1).clamp(min=1)[:,None,None]+self.position
        if self.preconv is not None:z=self.preconv(z.transpose(1,2)).transpose(1,2)
        return self.transformer(z),p

    def forward(self,signals,presence):
        z,_=self.encode(signals,presence)
        return self.classifier(z.mean(dim=1)).flatten()

    def masked_loss(self,signals,presence,mask_ratio=.3):
        b=signals[0].shape[0];device=signals[0].device
        random_mask=torch.rand((b,60,4),device=device)<mask_ratio
        active=random_mask & (presence[:,None,:]>0)
        z,targets=self.encode(signals,presence,active)
        loss=torch.zeros((),device=device);count=0
        for i,head in enumerate(self.reconstruct):
            valid=active[:,:,i]
            if valid.any():
                pred=head(z)
                # Average over patch dimensions then masked timesteps; each modality equal weight.
                loss=loss+F.smooth_l1_loss(pred[valid],targets[i][valid]);count+=1
        return loss/max(count,1)


def batches(indices,batch_size,shuffle=False):
    a=np.array(indices)
    if shuffle:np.random.shuffle(a)
    for start in range(0,len(a),batch_size):yield a[start:start+batch_size]


def run_predictions(model,streams,ids,device,batch=32,mask=None):
    model.eval();probs=[]
    with torch.no_grad():
        for ix in batches(ids,batch):
            sig=[x[ix].to(device) for x in streams]
            p=mask[ix].to(device) if mask is not None else None
            logits=model(*sig) if p is None else model(sig,p)
            probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs)


def metrics(y,p,cut):
    y=np.asarray(y).astype(int);pred=(p>=cut).astype(int)
    tn,fp,fn,tp=[int(v) for v in confusion_matrix(y,pred,labels=[0,1]).ravel()]
    sen=tp/(tp+fn) if tp+fn else None
    spe=tn/(tn+fp) if tn+fp else None
    return {'n':len(y),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'sensitivity':sen,
            'specificity':spe,'balanced_accuracy':(sen+spe)/2 if sen is not None and spe is not None else None,
            'roc_auc':float(roc_auc_score(y,p)) if len(set(y))==2 else None}


def threshold(y,p):
    opts=np.linspace(.1,.9,33)
    return float(max(opts,key=lambda t: (metrics(y,p,t)['balanced_accuracy'] or 0)))


def split_train_val(dataset,holdout,seed):
    src=dataset['source'].astype(str)
    hold=np.flatnonzero(src==holdout)
    remain=np.flatnonzero(src!=holdout)
    if not len(hold):raise ValueError(f'No holdout samples for {holdout}')
    if len(np.unique(dataset['subject'][remain]))<5:raise ValueError('Not enough nonholdout subjects')
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=seed).split(
        remain,dataset['target'][remain],dataset['subject'][remain]))
    tr,va=remain[tr],remain[va]
    for name,ix in [('train',tr),('val',va),('holdout',hold)]:
        if len(set(dataset['target'][ix]))!=2:raise ValueError(f'{name} has only one class; select another split seed')
    groups=[set(dataset['subject'][a]) for a in [tr,va,hold]]
    assert not any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2)))
    return tr,va,hold


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def fit_ssl(model,ssl_streams,ssl_mask,epochs,batch,lr,device):
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for epoch in range(epochs):
        model.train();losses=[]
        for ix in batches(np.arange(len(ssl_mask)),batch,shuffle=True):
            sig=[x[ix].to(device) for x in ssl_streams]
            presence=ssl_mask[ix].to(device)
            opt.zero_grad(set_to_none=True)
            loss=model.masked_loss(sig,presence)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();losses.append(float(loss.item()))
        print(f'SSL epoch {epoch+1}/{epochs} reconstruction loss={np.mean(losses):.4f}',flush=True)


def train_one(arch,streams,y,tr,val,device,epochs,batch,lr,patience,init_state=None,loss_name='focal'):
    model=ResidualFusion() if arch=='residual' else PhysioEncoder(arch)
    if init_state is not None:model.load_state_dict(init_state)
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
    n0=int((y[tr]==0).sum());n1=int((y[tr]==1).sum())
    pos_weight=torch.tensor(min(5.,n0/max(1,n1)),device=device)
    mask=torch.ones((len(y),4),dtype=torch.float32)
    best=-1;state=None;best_epoch=0;stale=0
    for epoch in range(epochs):
        model.train();losses=[]
        for ix in batches(tr,batch,True):
            xs=[x[ix].to(device) for x in streams]; yy=torch.as_tensor(y[ix],device=device,dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            logits=model(*xs) if arch=='residual' else model(xs,mask[ix].to(device))
            if loss_name=='focal':
                ce=F.binary_cross_entropy_with_logits(logits,yy,reduction='none')
                loss=(.5 * (1-torch.exp(-ce)).pow(2)*ce).mean()
            else:
                loss=F.binary_cross_entropy_with_logits(logits,yy,pos_weight=pos_weight)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();losses.append(loss.item())
        pv=run_predictions(model,streams,val,device,mask=None if arch=='residual' else mask)
        cut=threshold(y[val],pv);v=metrics(y[val],pv,cut)['balanced_accuracy']
        if v>best+1e-5:
            best=v;state={k:w.detach().cpu().clone() for k,w in model.state_dict().items()}
            best_epoch=epoch+1;stale=0
        else:stale+=1
        if epoch==0 or (epoch+1)%5==0:
            print(f'{arch} epoch {epoch+1:03} loss={np.mean(losses):.4f} val_bacc={v:.3f}',flush=True)
        if stale>=patience:break
    model.load_state_dict(state);model.to(device)
    pv=run_predictions(model,streams,val,device,mask=None if arch=='residual' else mask)
    return model,threshold(y[val],pv),best_epoch,best


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labeled',nargs='+',required=True,help='NPZ window files (WESAD/induced/CATSA)')
    ap.add_argument('--ubfc',default=None,help='UBFC sensor-only directory (optional SSL data)')
    ap.add_argument('--holdout',default='CATSA')
    ap.add_argument('--models',default='residual,transformer,hybrid')
    ap.add_argument('--pretrain-epochs',type=int,default=5)
    ap.add_argument('--epochs',type=int,default=35)
    ap.add_argument('--batch-size',type=int,default=12)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--loss',choices=['focal','weighted_bce'],default='focal')
    ap.add_argument('--out',default='results/stage7')
    ap.add_argument('--skip-pretrain',action='store_true')
    a=ap.parse_args()
    set_seed(a.seed)
    data=load_labeled(a.labeled)
    y=data['target'].astype(int);stream=normalize_streams(data)
    tr,va,hold=split_train_val(data,a.holdout,a.seed)
    print('Split:',len(tr),'train',len(va),'val',len(hold),'heldout',a.holdout)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    split_info={k:sorted(set(data['subject'][ix])) for k,ix in [('train',tr),('validation',va),('heldout',hold)]}
    (out/'split_subjects.json').write_text(json.dumps(split_info,indent=2))
    ssl_streams=[s[tr].clone() for s in stream]
    ssl_mask=torch.ones((len(tr),4),dtype=torch.float32)
    if a.ubfc and not a.skip_pretrain:
        ubfc=build_ssl_from_ubfc(load_ubfc_pairs(a.ubfc))
        if ubfc is not None:
            ubfc_stream,ubfc_mask=ubfc
            ssl_streams=[torch.cat([x,z],dim=0) for x,z in zip(ssl_streams,ubfc_stream)]
            ssl_mask=torch.cat([ssl_mask,ubfc_mask],dim=0)
    print('SSL windows:',len(ssl_mask),'(training supervised plus available UBFC)')
    architectures=[s.strip() for s in a.models.split(',')]
    if any(s not in ('residual','transformer','hybrid') for s in architectures):ap.error('Unknown architecture')
    results={}
    for arch in architectures:
        print('\nARCHITECTURE:',arch,flush=True)
        init=None
        if arch!='residual' and not a.skip_pretrain and a.pretrain_epochs:
            pretrained=PhysioEncoder(arch).to(device)
            fit_ssl(pretrained,ssl_streams,ssl_mask,a.pretrain_epochs,a.batch_size,a.lr,device)
            init={k:v.detach().cpu().clone() for k,v in pretrained.state_dict().items()}
            torch.save({'state_dict':init,'arch':arch,'kind':'masked_reconstruction'},out/f'{arch}_ssl.pt')
            del pretrained
        model,cut,best_epoch,val_bacc=train_one(arch,stream,y,tr,va,device,a.epochs,a.batch_size,a.lr,a.patience,init,loss_name=a.loss)
        presence=torch.ones((len(y),4),dtype=torch.float32) if arch!='residual' else None
        probs=run_predictions(model,stream,hold,device,mask=presence)
        report={'arch':arch,'loss':a.loss,'best_epoch':best_epoch,'validation_bacc':val_bacc,'threshold':cut,
                'holdout_source':a.holdout,'holdout_metrics':metrics(y[hold],probs,cut),
                'holdout_subjects':len(set(data['subject'][hold])),
                'caution':'Experimental task labels only. This is exploratory and not a PTSD episode detector. '
                          'Held-out source has been examined in previous stages.'}
        results[arch]=report
        torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'arch':arch,'report':report},out/f'{arch}_supervised.pt')
        (out/f'{arch}_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
        del model
    (out/'comparison.json').write_text(json.dumps(results,indent=2))
    print('\nComparison written:',out/'comparison.json')

if __name__=='__main__':main()
