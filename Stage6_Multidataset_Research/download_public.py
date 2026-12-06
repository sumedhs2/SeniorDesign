"""Download a few verified public datasets to the user's machine, with size caps.

Usage:
    python download_public.py list
    python download_public.py inspect vitastress
    python download_public.py fetch vitastress
    python download_public.py fetch catsa --max-mb 5000
    python download_public.py fetch qol

Requires: pip install requests
NOTE: The publicly visible dataset page is not proof the contents have valid stress labels.
"""
import argparse
import json
from pathlib import Path
import requests

DATASETS = {
  'vitastress': {'provider': 'zenodo', 'id': 22206150, 'page': 'https://zenodo.org/records/22206150',
                 'description': '21 subjects; neutral / physical / cognitive / social stress; CC BY-NC 4.0'},
  'office': {'provider': 'zenodo', 'id': 15681263, 'page': 'https://zenodo.org/records/15681263',
             'description': '10 subjects; lab and in-the-wild office workload; 1.8 GB zip'},
  'catsa': {'provider': 'figshare', 'id': 28690988, 'page': 'https://doi.org/10.6084/m9.figshare.28690988.v1',
            'description': '50 subjects; E4 stress tasks; Figshare DOI from data paper'},
  'qol': {'provider': 'direct', 'url': 'https://www.physionet.org/content/qol-stress/get-zip/1.0.0/',
          'page': 'https://physionet.org/content/qol-stress/1.0.0/',
          'description': '66 subjects; intermittent EDA/ECG + continuous HR; CC BY 4.0'},
}
HEADERS={'User-Agent':'ISU-Senior-Design-Research/1.0 (non-commercial; please contact dataset owner for questions)'}

def entries(name):
    d=DATASETS[name]; prov=d['provider']; ses=requests.Session(); ses.headers.update(HEADERS)
    if prov=='zenodo':
        r=ses.get(f'https://zenodo.org/api/records/{d["id"]}',timeout=45);r.raise_for_status()
        data=r.json()
        files=data.get('files',[])
        return [{'name':v['key'].split('/')[-1],'url':v['links']['self'], 'size':v.get('size',0)} for v in files]
    if prov=='figshare':
        r=ses.get(f'https://api.figshare.com/v2/articles/{d["id"]}',timeout=45);r.raise_for_status()
        return [{'name':v['name'],'url':v['download_url'],'size':v.get('size',0)} for v in r.json().get('files',[])]
    # Direct ZIP endpoint is linked from the official PhysioNet download page.
    return [{'name':'qol-stress-1.0.0.zip','url':d['url'],'size':2_100_000}]

def fetch(name, destination, max_mb):
    folder=Path(destination)/name;folder.mkdir(parents=True,exist_ok=True)
    for f in entries(name):
        size=f['size']; print(f'{f["name"]}: {size / 1e6:.1f} MB')
        if size > max_mb*1e6:
            print(f'  SKIP: above --max-mb {max_mb}; request specific files or raise cap')
            continue
        dest=folder/Path(f['name']).name
        if dest.exists() and dest.stat().st_size==size and size>0:
            print('  Already present, length matches (verify checksum independently)')
            continue
        tmp=dest.with_suffix(dest.suffix+'.part')
        with requests.get(f['url'],stream=True,timeout=(30,180),headers=HEADERS) as r:
            r.raise_for_status()
            with tmp.open('wb') as out:
                for chunk in r.iter_content(chunk_size=1<<20):
                    if chunk:out.write(chunk)
        if size and abs(tmp.stat().st_size-size)>1 and name!='qol':
            raise RuntimeError(f'Downloaded length mismatch for {dest}')
        tmp.replace(dest);print(f'  Saved {dest}')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['list','inspect','fetch'])
    ap.add_argument('name',nargs='?',choices=list(DATASETS));ap.add_argument('--out',default='downloads')
    ap.add_argument('--max-mb',type=float,default=2048)
    args=ap.parse_args()
    if args.action=='list':
        for name,d in DATASETS.items():print(name, ': ',d['description'],'\n ',d['page'])
        print('Also research EmpaticaE4Stress: https://data.mendeley.com/datasets/kb42z77m2g/2 (manual download may be easiest)')
        return
    if not args.name:ap.error('Please specify a dataset name')
    if args.action=='inspect':print(json.dumps(entries(args.name),indent=2))
    else:fetch(args.name,args.out,args.max_mb)
if __name__=='__main__':main()
