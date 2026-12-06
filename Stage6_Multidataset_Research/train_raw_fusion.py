"""GPU-ready, multi-rate 1D-CNN for WESAD / E4 research windows.

* Data shapes from build_raw_windows.py: BVP [N,3840] (64Hz), EDA [N,240]
  (4Hz), TEMP [N,240] (4Hz), ACC [N,1920,3] (32Hz).
* Subject-disjoint train/validation/test split; no time/protocol identifiers input.
* Outputs research stress-task score, never a PTSD diagnosis.

Usage:
 python train_raw_fusion.py --data data/raw_windows.npz --epochs 40 --batch-size 16
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix

SEED=42

def data_arrays(path):
    z=np.load(path,allow_pickle=False)
    b=np.asarray(z['BVP'],dtype=np.float32);e=np.asarray(z['EDA'],dtype=np.float32)
    t=np.asarray(z['TEMP'],dtype=np.float32);a=np.asarray(z['ACC'],dtype=np.float32)
    y=np.asarray(z['target'],dtype=np.int64);group=z['subject'].astype(str);source=z['source'].astype(str)
    n=len(y)
    assert b.shape==(n,3840) and e.shape==(n,240) and t.shape==(n,240) and a.shape==(n,1920,3)
    assert set(np.unique(y))=={0,1}
    # BVP has arbitrary amplitude; normalize per-window without using global/test statistics.
    b=(b-b.mean(axis=1,keepdims=True))/np.maximum(b.std(axis=1,keepdims=True),1e-4)
    b=np.clip(b,-8,8)
    # Non-fitted physiologically-scaled transformations, not train/test leakage.
    e=np.log1p(np.maximum(e,0))
    t=(t-33.0)/8.0
    a=np.clip(a,-8,8)
    streams=[b[:,None,:],e[:,None,:],t[:,None,:],a.transpose(0,2,1)]
    if any(not np.isfinite(x).all() for x in streams):raise ValueError('Invalid values in raw input')
    return streams,y,group,source

class Branch(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(ch,16,9,stride=4,padding=4),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv1d(16,32,5,stride=4,padding=2),nn.GroupNorm(4,32),nn.GELU(),
            nn.Conv1d(32,32,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(1))
    def forward(self,x):return self.net(x).squeeze(-1)

class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches=nn.ModuleList([Branch(1),Branch(1),Branch(1),Branch(3)])
        self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.35),nn.Linear(64,1))
    def forward(self,bvp,eda,temp,acc):
        out=torch.cat([self.branches[i](x) for i,x in enumerate((bvp,eda,temp,acc))],dim=-1)
        return self.head(out).flatten()

def loaders(xs,y,train_idx,val_idx,test_idx, batch_size):
    arrays=[torch.from_numpy(x) for x in xs]
    ytorch=torch.as_tensor(y,dtype=torch.float32)
    def get(index,shuffle=False):
        dataset=TensorDataset(*(arr[index] for arr in arrays),ytorch[index])
        return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=0)
    return get(train_idx,True),get(val_idx),get(test_idx)

def predict(model,loader,device):
    model.eval();ys=[];ps=[]
    with torch.no_grad():
        for batch in loader:
            *arrays,labels=batch
            pred=torch.sigmoid(model(*(a.to(device) for a in arrays))).cpu().numpy()
            ps.extend(pred.tolist());ys.extend(labels.numpy().astype(int).tolist())
    return np.asarray(ys,dtype=int),np.asarray(ps,dtype=float)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/raw_windows.npz')
    ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--out',default='results/raw_fusion');a=ap.parse_args()
    np.random.seed(SEED);torch.manual_seed(SEED)
    xs,y,groups,source=data_arrays(a.data)
    if len(np.unique(groups))<10:raise ValueError('Require >=10 unique subjects for a credible split')
    gss=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
    devpool,test=next(gss.split(y,y,groups))
    gss2=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1)
    tr_rel,val_rel=next(gss2.split(y[devpool],y[devpool],groups[devpool]))
    train,val=devpool[tr_rel],devpool[val_rel]
    for idx in (train,val,test):
        if len(np.unique(y[idx]))!=2:raise ValueError('Selected subject split lacks class; change the seed')
    assert not (set(groups[train])&set(groups[test]) or set(groups[val])&set(groups[test]) or set(groups[val])&set(groups[train]))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device)
    if device.type=='cuda':
        p=torch.cuda.get_device_properties(0)
        print('GPU:',p.name, 'reported VRAM:',round(p.total_memory/2**30,2),'GiB')
    else:print('CPU fallback for testing; GPU is recommended for full raw training')
    train_loader,val_loader,test_loader=loaders(xs,y,train,val,test,a.batch_size)
    model=FusionNet().to(device)
    n0=int((y[train]==0).sum());n1=int((y[train]==1).sum())
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n0/max(n1,1),device=device,dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda'))
    best=-np.inf;best_state=None;best_epoch=None;best_cut=.5;stale=0
    for epoch in range(a.epochs):
        model.train();costs=[]
        for batch in train_loader:
            *signals,label=batch
            signals=[x.to(device) for x in signals];label=label.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                logits=model(*signals)
                loss=loss_fn(logits,label)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            costs.append(loss.item())
        vy,vp=predict(model,val_loader,device)
        # Candidate thresholds chosen ONLY from validation subjects.
        cuts=np.linspace(.3,.7,17)
        metrics=np.array([balanced_accuracy_score(vy,vp>=c) for c in cuts])
        valacc=float(metrics.max());cut=float(cuts[int(np.argmax(metrics))])
        if valacc>best+1e-5:
            best=valacc;best_cut=cut;best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if epoch==0 or (epoch+1)%5==0:
            print(f'epoch {epoch+1:03d} loss={np.mean(costs):.4f} val-balanced={valacc:.3f}')
        if stale>=10:break
    if best_state is None:raise RuntimeError('No valid model selected')
    model.load_state_dict(best_state)
    ty,tp=predict(model,test_loader,device)
    tn,fp,fn,tpn=confusion_matrix(ty,tp>=best_cut,labels=[0,1]).ravel()
    report={'model':'Four-branch raw 1D CNN','n_train':len(train),'n_val':len(val),'n_test':len(test),
            'subjects_train':int(len(np.unique(groups[train]))),
            'subjects_val':int(len(np.unique(groups[val]))),
            'subjects_test':int(len(np.unique(groups[test]))),
            'best_epoch':best_epoch,'validation_threshold':best_cut,
            'test_balanced_accuracy':float(balanced_accuracy_score(ty,tp>=best_cut)),
            'test_roc_auc':float(roc_auc_score(ty,tp)),
            'test_confusion':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tpn)},
            'test_sources':{v:int((source[test]==v).sum()) for v in np.unique(source[test])},
            'caution':'Test labels are experimental stress tasks, not PTSD episodes. This model is unvalidated on real wearables.'}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'report':report},out/'raw_model.pt')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
