"""Create causal 60s raw windows from WESAD .pkl and/or verified induced E4 ZIP.

Input labels: 0=experimental baseline, 1=experimental stress task. Does
NOT identify PTSD, and never relabels exercise as 'no stress'.

Usage:
 python build_raw_windows.py --induced wearable-device-dataset-1.0.1.zip
 python build_raw_windows.py --wesad-dir /path/to/WESAD --induced /path/to/zip

WESAD .pkl files are Python pickles: open ONLY trusted original download files.
WESAD wrist arrays are synchronized with labels by dataset creators.
"""
import argparse
import io
import pickle
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

RATES={'BVP':64,'EDA':4,'TEMP':4,'ACC':32}
DURATION=60
KEYS=['BVP','EDA','TEMP','ACC']

def _append(result,stream_dict,start,subject,source,y):
    values={}
    for name,rate in RATES.items():
        x=stream_dict[name];a=int(round(start*rate)); b=a+rate*DURATION
        if a<0 or b>len(x): return False
        values[name]=np.asarray(x[a:b],dtype=np.float32)
        # WESAD synchronized wrist channels often have shape (samples, 1),
        # while E4 CSVs are 1D. Normalize both to the same per-window shape.
        if name != 'ACC':
            values[name] = values[name].reshape(-1)
        if values[name].shape != ((rate * DURATION, 3) if name == 'ACC' else (rate * DURATION,)):
            return False
    if values['ACC'].shape!=(1920,3):return False
    values['ACC']=values['ACC']/64.0
    if not all(np.isfinite(v).all() for v in values.values()):return False
    if not (-0.05<=values['EDA'].min() and values['EDA'].max()<100):return False
    if not (20<values['TEMP'].min() and values['TEMP'].max()<45):return False
    if not (.2<float(np.mean(np.linalg.norm(values['ACC'],axis=1)))<3.0):return False
    for key in KEYS:result[key].append(values[key])
    result['subject'].append(subject);result['source'].append(source);result['target'].append(y)
    return True

def add_wesad(result,root):
    found=list(Path(root).glob('S*/S*.pkl'))
    if not found:raise FileNotFoundError('No WESAD S*/S*.pkl files were found')
    for path in sorted(found):
        with path.open('rb') as f:record=pickle.load(f,encoding='latin1')
        wrist=record['signal']['wrist']; lab=np.asarray(record['label']).reshape(-1)
        duration=min(len(lab)/700., *(len(np.asarray(wrist[s]))/r for s,r in RATES.items()))
        success=0
        for sec in range(0,int(duration)-DURATION+1,60):
            sl=lab[sec*700:(sec+DURATION)*700]
            if len(sl)!=700*DURATION or not np.all(sl==sl[0]) or sl[0] not in (1,2):continue
            if _append(result,wrist,sec,'WESAD_'+path.parent.name,'WESAD',int(sl[0]==2)):
                success+=1
        print(f'WESAD {path.parent.name}: {success} clean windows')

def read_e4(z, folder, name):
    with z.open(folder+'/'+name+'.csv') as f:
        first=f.readline().decode('utf-8').strip().split(',')[0]
        rate=float(f.readline().decode('utf-8').strip().split(',')[0])
        # Stage5 induced-stress source uses date-shifted timestamps, possibly as dates
        try: t0=float(first)
        except ValueError: t0=pd.Timestamp(first, tz='UTC').timestamp() if pd.Timestamp(first).tzinfo is None else pd.Timestamp(first).timestamp()
        if abs(rate-RATES[name])>1e-5:raise ValueError(f'{name} unexpected sample rate {rate}')
        arr=pd.read_csv(f,header=None).to_numpy(dtype=np.float32)
        if name!='ACC':arr=arr.reshape(-1)
    return t0,arr

def add_induced(result,zpath,labels_csv):
    labels=pd.read_csv(labels_csv)
    assert {'subject','start_unix','target'}.issubset(labels.columns)
    with zipfile.ZipFile(zpath) as z:
        roots={}
        for x in z.namelist():
            if '/Wearable_Dataset/STRESS/' in x and x.endswith('/EDA.csv'):
                roots[x.rsplit('/',1)[0].split('/')[-1]]=x.rsplit('/',1)[0]
        num=0;bad=0
        for s,rows in labels.groupby('subject'):
            base=s.removeprefix('INDUCED_')
            if base not in roots:
                raise RuntimeError(f'Expected labeled subject {s} not found in raw ZIP')
            folder=roots[base]
            streams={name:read_e4(z,folder,name) for name in RATES}
            for row in rows.itertuples():
                samples={}; ok=True
                for name,(t0,vals) in streams.items():
                    i=int(round((float(row.start_unix)-t0)*RATES[name])); k=i+RATES[name]*DURATION
                    if i<0 or k>len(vals):ok=False;break
                    samples[name]=vals[i:k]
                if not ok:bad+=1;continue
                # _append expects E4 stream origins to begin at the window origin.
                if _append(result,samples,0,s,'induced',int(row.target)):num+=1
                else:bad+=1
        print(f'Induced: {num} windows, excluded {bad} invalid/incomplete')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--wesad-dir',default=None)
    ap.add_argument('--induced',default=None)
    ap.add_argument('--induced-labels',default='data/induced_labeled_features.csv')
    ap.add_argument('--out',default='data/raw_windows.npz')
    a=ap.parse_args()
    if not (a.wesad_dir or a.induced):ap.error('Specify at least one source: --wesad-dir / --induced')
    result={s:[] for s in KEYS+['subject','source','target']}
    if a.wesad_dir:add_wesad(result,a.wesad_dir)
    if a.induced:add_induced(result,a.induced,a.induced_labels)
    if not result['target']:raise RuntimeError('No valid 60-second windows')
    packed={k:np.asarray(v,dtype=np.float32 if k in KEYS else (np.int64 if k=='target' else str)) for k,v in result.items()}
    print('Shape:',{k:x.shape for k,x in packed.items()})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**packed)
    print('Saved',out)
if __name__=='__main__':main()
