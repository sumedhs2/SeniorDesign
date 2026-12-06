"""Non-destructive ZIP structure probe: no extraction, no download, no label guessing."""
import argparse,collections,zipfile,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('archives',nargs='+');ap.add_argument('--max-paths',type=int,default=55)
    args=ap.parse_args()
    for item in args.archives:
        p=Path(item)
        print('\nARCHIVE',p,'exists=',p.is_file())
        if not p.is_file():continue
        with zipfile.ZipFile(p) as z:
            files=[x for x in z.infolist() if not x.is_dir()]
            types=collections.Counter(Path(x.filename).suffix.lower() for x in files)
            print('Members:',len(files),'extensions:',dict(types))
            print('Uncompressed total GiB:',round(sum(x.file_size for x in files)/2**30,3))
            for f in files[:args.max_paths]:
                print(' ',f.filename, f.file_size,'bytes')
            if len(files)>args.max_paths:print(' ...',len(files)-args.max_paths,'more paths omitted')
if __name__=='__main__':main()
