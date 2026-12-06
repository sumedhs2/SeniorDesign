#!/usr/bin/env python3
"""Read-only VitaStress archive inventory. No assumptions about labels/sampling rates.

Records filenames, extensions, representative non-binary text headers and small metadata.
Never extracts videos. Does not train or assign stress labels.
"""
import argparse
import collections
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile


def inventory(path,peek=18):
    with ZipFile(path) as z:
        entries=[x for x in z.infolist() if not x.is_dir()]
        exts=collections.Counter(Path(x.filename).suffix.lower() or '[none]' for x in entries)
        samples=[]
        picks=[x for x in entries if Path(x.filename).suffix.lower() in ('.csv','.tsv','.txt','.json') and x.file_size<5_000_000]
        for item in picks[:peek]:
            with z.open(item) as f: sample=f.read(1200)
            try: sample=sample.decode('utf-8-sig',errors='replace')
            except Exception: sample='[unreadable]'
            samples.append({'path':item.filename,'size':item.file_size,'lines':sample.splitlines()[:4]})
        return {'zip':str(path),'members':len(entries),'extensions':dict(exts),
                'total_uncompressed_bytes':sum(x.file_size for x in entries),
                'example_paths':[x.filename for x in entries[:80]],
                'text_samples':samples,
                'status':'INSPECTION ONLY. VitaStress has not been ingested or given labels.'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive');p.add_argument('--out',default='results/stage71/vitastress_probe.json')
    a=p.parse_args()
    r=inventory(a.archive); out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,indent=2));print('Wrote',out)
    print('Extensions:',r['extensions']);print('Example files:',r['example_paths'][:10])
