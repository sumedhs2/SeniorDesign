"""List E-DAIC archives and optionally retrieve ONLY public label/metadata files.

E-DAIC interview archive contents are not wearable physiology, and are not
merged with Stage 7. No automatic downloading of hundreds of multi-GB archives.
"""
import argparse
import json
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE='https://dcapswoz.ict.usc.edu/wwwedaic/'

class Anchors(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.href=None;self.text=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.href=dict(attrs).get('href');self.text=[]
    def handle_data(self,data):
        if self.href is not None:self.text.append(data)
    def handle_endtag(self,tag):
        if tag=='a' and self.href is not None:
            self.links.append((self.href,''.join(self.text).strip()))
            self.href=None;self.text=[]

def inventory(url):
    req=urllib.request.Request(url,headers={'User-Agent':'Stage7-academic-dataset-inventory/1.0'})
    with urllib.request.urlopen(req,timeout=45) as resp:
        html=resp.read(2_000_000).decode('utf-8',errors='replace')
    parser=Anchors();parser.feed(html)
    return [{'name':name,'url':urllib.parse.urljoin(url,href)} for href,name in parser.links]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='datasets/manifests/edaic')
    ap.add_argument('--download-small-files',action='store_true',help='Fetch only small labels/metadata; no participant archives')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    data=[a for a in inventory(BASE+'?dir=data') if re.fullmatch(r'\d+_P\.tar\.gz',a['name'])]
    labels=inventory(BASE+'?dir=labels')
    root=inventory(BASE+'?dir=')
    (out/'manifest.json').write_text(json.dumps({'participant_archives':data,'label_listing':labels,'root_listing':root},indent=2))
    print(f'Indexed {len(data)} participant archives. Manifest: {out/"manifest.json"}')
    print('These are interview archives, not wearable signals; no archives downloaded.')
    if args.download_small_files:
        candidates=[a for a in labels+root if a['name'].lower().endswith(('.csv','.txt'))]
        for item in candidates:
            name=Path(urllib.parse.urlparse(item['url']).path).name
            if not name:continue
            # Restrict to a safe filename and bounded response size; skip existing.
            if not re.fullmatch(r'[\w.\-]+',name):continue
            dest=out/name
            if dest.exists():print('SKIP',dest);continue
            with urllib.request.urlopen(urllib.request.Request(item['url'],headers={'User-Agent':'Stage7-academic-label-fetch/1.0'}),timeout=45) as resp:
                body=resp.read(2_000_001)
            if len(body)>2_000_000:raise RuntimeError(f'Refusing unexpected >2MB response for {name}')
            dest.write_bytes(body);print('SAVED',dest,len(body))

if __name__=='__main__':main()
