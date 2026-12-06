"""Authorized IEEE DataPort sensor-only downloader for Windows/Firefox.

Run with Firefox visible and sign in normally; do not export credentials/cookies.
Stops immediately on 429/401/403, honors Retry-After without auto-circumventing rate limiting.
All completed valid files remain available for the next run.
"""
import argparse
import base64
import csv
import io
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode
from playwright.sync_api import sync_playwright

BASE = 'https://ieee-dataport.org'
DATASET = BASE + '/open-access/ubfc-phys-2'
DEST = Path(r'X:\SeniorDesign\datasets\raw\ubfc_phys')
PROFILE = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'ubfc_ieee_firefox'
MAX_BYTES = 2_000_000

class StopDownloads(Exception):
    pass

def entries(n):
    sid = f's{n}'
    return ([f'bvp_{sid}_T{x}.csv' for x in (1, 2, 3)]
            + [f'eda_{sid}_T{x}.csv' for x in (1, 2, 3)]
            + [f'selfReportedAnx_{sid}.csv', f'info_{sid}.txt'])

def url_for(n, filename):
    sid=f's{n}'
    path=f'open/49099/3658/{sid}_zip/{sid}/{filename}'
    return BASE + '/dataport/s3-download-url/3658?' + urlencode({
        'key': base64.b64encode(path.encode()).decode(), 'redirect': '1'})

def valid(filename, content):
    if not (0 < len(content) <= MAX_BYTES):
        return False
    start=content[:1024].lstrip().lower()
    if any(x in start for x in (b'<html', b'<!doctype', b'access denied', b'<body')):
        return False
    try:
        decoded=content.decode('utf-8-sig')
        if filename.endswith('.csv'):
            rows=csv.reader(io.StringIO(decoded))
            return any(any(c.strip() for c in r) for r in rows)
        return bool(decoded.strip())
    except (UnicodeDecodeError, csv.Error):
        return False

def retry_after(value):
    if not value: return None
    try:return max(0,int(value))
    except (ValueError, TypeError):
        try:return max(0,int((parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()))
        except Exception:return None

def write_manifest(path, entries):
    with path.open('w', newline='', encoding='utf8') as file:
        writer=csv.DictWriter(file, fieldnames=['subject','filename','status','bytes','detail','utc'])
        writer.writeheader();writer.writerows(entries)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--probe',action='store_true')
    mode.add_argument('--subjects',nargs='+',type=int)
    mode.add_argument('--all',action='store_true')
    ap.add_argument('--out',type=Path,default=DEST)
    ap.add_argument('--profile',type=Path,default=PROFILE)
    ap.add_argument('--delay',type=float,default=3.0,help='Conservative delay; respect the provider rate limits')
    ap.add_argument('--max-new',type=int,default=30,help='Cap new files per run (default 30)')
    args=ap.parse_args()
    if args.delay < 1.0:ap.error('--delay must be at least 1 second')
    if args.max_new < 1:ap.error('--max-new must be positive')
    subjects=list(range(1,57)) if args.all else args.subjects
    if args.probe: jobs=[(1,'bvp_s1_T2.csv')]
    else:
        if any(not 1<=s<=56 for s in subjects):ap.error('subject IDs must be 1..56')
        jobs=[(s,f) for s in sorted(set(subjects)) for f in entries(s)]
    args.out.mkdir(parents=True,exist_ok=True)
    args.profile.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'download_manifest_stage7.csv'
    records=[]; new=0; blocked=False
    with sync_playwright() as pw:
        context=pw.firefox.launch_persistent_context(user_data_dir=str(args.profile),headless=False,accept_downloads=True)
        page=context.pages[0] if context.pages else context.new_page()
        page.goto(DATASET,wait_until='domcontentloaded',timeout=60000)
        input('Sign into IEEE using Firefox if needed; press Enter in PowerShell when authorized... ')
        try:
            for i,(s,name) in enumerate(jobs,1):
                dest=args.out/f's{s}'/name
                stamp=datetime.now(timezone.utc).isoformat()
                if dest.is_file() and valid(name,dest.read_bytes()):
                    records.append(dict(subject=s,filename=name,status='existing',bytes=dest.stat().st_size,detail='',utc=stamp))
                    continue
                if new >= args.max_new:
                    print('Per-run new-file limit reached. Saved files are retained.');break
                resp=context.request.get(url_for(s,name),timeout=60000,max_redirects=10)
                if resp.status in (401,403,429):
                    after=retry_after(resp.headers.get('retry-after'))
                    detail=f'HTTP {resp.status}' + (f'; Retry-After {after} seconds' if after is not None else '; no Retry-After supplied')
                    print(f'STOP at [{i}/{len(jobs)}] s{s}/{name}: {detail}')
                    print('Do not make more requests until provider cooldown/authorization is satisfied.')
                    records.append(dict(subject=s,filename=name,status='stopped',bytes=0,detail=detail,utc=stamp))
                    blocked=True;break
                if not resp.ok:
                    print(f'[{i}/{len(jobs)}] HTTP {resp.status} for s{s}/{name}; skipping (no retry)')
                    records.append(dict(subject=s,filename=name,status='missing',bytes=0,detail=f'HTTP {resp.status}',utc=stamp))
                    time.sleep(args.delay);continue
                content=resp.body()
                if not valid(name,content):
                    print(f'STOP: Unexpected response for s{s}/{name}; refusing to save')
                    records.append(dict(subject=s,filename=name,status='invalid',bytes=len(content),detail='Unexpected content',utc=stamp))
                    blocked=True;break
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_name(dest.name+'.part');tmp.write_bytes(content);tmp.replace(dest)
                records.append(dict(subject=s,filename=name,status='downloaded',bytes=len(content),detail='',utc=stamp))
                new+=1
                print(f'[{i}/{len(jobs)}] OK s{s}/{name} ({len(content)} bytes)')
                time.sleep(args.delay)
        finally:
            write_manifest(manifest,records)
            context.close()
    print(f'New files: {new}; manifest: {manifest}; stopped on access/rate limit: {blocked}')

if __name__=='__main__':main()
