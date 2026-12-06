#!/usr/bin/env python3
"""Download only UBFC-Phys physiological CSV/TXT files from IEEE DataPort.

Uses the file URL pattern copied by an authorized user from IEEE DataPort.
Does NOT retrieve ZIP or video files. Verifies file size/content; no credential handling.

Examples:
  python download_ubfc_phys_sensors.py --probe
  python download_ubfc_phys_sensors.py --subjects 1 2 3
  python download_ubfc_phys_sensors.py --all

If access is denied, use the official site or its supported authenticated API;
do not attempt to evade access restrictions.
"""
import argparse
import base64
import csv
import json
import os
import pathlib
import re
import sys
import time
from urllib.parse import urlparse

try:
    import requests
except ImportError:
    raise SystemExit('Install requests: python -m pip install requests')

BASE = 'https://ieee-dataport.org/dataport/s3-download-url/3658'
ROOT = 'open/49099/3658'
# The copied example is the documented/observed s1_zip/s1/bvp_s1_T2.csv path.
# Other subjects follow a PATTERN ASSUMPTION that the --probe/--subjects tests verify.
MAX_BYTES = 2_000_000     # sensor CSVs were ~5-70 KB in shown participant
TIMEOUT = (15, 90)
USER_AGENT = 'UBFC-Phys-research-sensor-downloader/1.0'


def names(subject):
    return ([f'bvp_s{subject}_T{i}.csv' for i in (1, 2, 3)]
            + [f'eda_s{subject}_T{i}.csv' for i in (1, 2, 3)]
            + [f'info_s{subject}.txt', f'selfReportedAnx_s{subject}.csv'])


def file_url(subject, filename):
    inner = f'{ROOT}/s{subject}_zip/s{subject}/{filename}'
    key = base64.b64encode(inner.encode('ascii')).decode('ascii')
    return BASE, {'key': key, 'redirect': '1'}


def verify(path, filename):
    if not path.is_file() or path.stat().st_size == 0:
        return False, 'Empty file'
    if path.stat().st_size > MAX_BYTES:
        return False, 'Unexpectedly large file'
    blob = path.read_bytes()[:4096]
    small = blob.lstrip().lower()
    if (small.startswith((b'<html', b'<!doctype html', b'<?xml'))
            or b'<html' in small[:512]):
        return False, 'HTML login/error page, not sensor data'
    if b'\x00' in blob or blob.startswith((b'PK\x03\x04', b'RIFF')):
        return False, 'Unexpected binary/archive content'
    try:
        decoded = blob.decode('utf-8-sig')
    except UnicodeDecodeError:
        return False, 'Not UTF-8 text'
    if filename.endswith('.csv') and not any(c in decoded for c in ',\r\n'):
        return False, 'Not recognizable CSV'
    if not re.search(r'\d', decoded):
        return False, 'No numeric data detected'
    return True, 'ok'


def download(session, outdir, subject, filename, retries=3):
    directory = outdir / f's{subject}'
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / filename
    if dest.exists():
        valid, detail = verify(dest, filename)
        if valid:
            return 'existing', dest.stat().st_size, ''
        print(f'INVALID existing file {dest}: {detail}; retrying')
    url, params = file_url(subject, filename)
    for attempt in range(retries):
        tmp = dest.with_name(dest.name + '.part')
        tmp.unlink(missing_ok=True)
        try:
            with session.get(url, params=params, timeout=TIMEOUT,
                             allow_redirects=True, stream=True) as response:
                status = response.status_code
                if status in (401, 403):
                    return 'access_denied', 0, f'HTTP {status}; authorized login may be required'
                if status in (404, 410):
                    return 'not_found', 0, f'HTTP {status}; participant archive path may differ'
                if status == 429 or status >= 500:
                    if attempt + 1 < retries:
                        time.sleep(2 * (attempt + 1))
                        continue
                response.raise_for_status()
                ctype = response.headers.get('content-type', '').lower()
                size_header = response.headers.get('content-length')
                if size_header and size_header.isdigit() and int(size_header) > MAX_BYTES:
                    return 'oversize', 0, f'Content-Length {size_header}; refusing download'
                if 'text/html' in ctype:
                    return 'invalid', 0, 'Received HTML instead of CSV/TXT'
                count = 0
                with tmp.open('wb') as fh:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        count += len(chunk)
                        if count > MAX_BYTES:
                            return 'oversize', count, 'Exceeded 2 MB cap; interrupted'
                        fh.write(chunk)
            valid, detail = verify(tmp, filename)
            if not valid:
                return 'invalid', count, detail
            os.replace(tmp, dest)
            return 'downloaded', count, ''
        except requests.RequestException as error:
            if attempt + 1 == retries:
                return 'error', 0, str(error)
            time.sleep(attempt + 1)
        finally:
            tmp.unlink(missing_ok=True)
    return 'error', 0, 'Retries exhausted'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--probe', action='store_true', help='Download ONLY known s1 BVP T2 example')
    g.add_argument('--subjects', type=int, nargs='+', metavar='N', help='Download 8 sensor files per subject')
    g.add_argument('--all', action='store_true', help='Try subjects 1..56')
    p.add_argument('--out', type=pathlib.Path, default=pathlib.Path('datasets/raw/ubfc_phys'))
    p.add_argument('--delay', type=float, default=0.25, help='Delay between requests in seconds')
    args = p.parse_args()
    subjects = [1] if args.probe else (list(range(1, 57)) if args.all else args.subjects)
    if any(s < 1 or s > 56 for s in subjects):
        p.error('Subjects must be in the range 1..56')
    jobs = [(1, 'bvp_s1_T2.csv')] if args.probe else [(s, n) for s in subjects for n in names(s)]
    outdir = args.out.resolve()
    print(f'Files requested: {len(jobs)} | Output: {outdir}')
    print('Only .csv and .txt files; maximum 2 MB per file; ZIP/video files are not requested.')
    session = requests.Session()
    session.headers.update({'User-Agent': USER_AGENT})
    results = []
    for i, (subject, filename) in enumerate(jobs, 1):
        status, size, detail = download(session, outdir, subject, filename)
        results.append({'subject': subject, 'file': filename, 'status': status, 'bytes': size, 'detail': detail})
        print(f'[{i:>3}/{len(jobs)}] s{subject}/{filename}: {status} {size} B {detail}', flush=True)
        if status == 'access_denied':
            print('STOP: server requires authorization. Do not attempt to bypass authentication.', file=sys.stderr)
            break
        time.sleep(max(0, args.delay))
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = outdir / 'download_manifest.csv'
    with manifest.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['subject', 'file', 'status', 'bytes', 'detail'])
        w.writeheader()
        w.writerows(results)
    good = sum(r['status'] in ('downloaded', 'existing') for r in results)
    print(f'\nVerified: {good}/{len(results)} | Manifest: {manifest}')
    if good != len(jobs):
        print('Some downloads failed. This may mean the subject path differs, data is missing, or authorization is required.')
        sys.exit(1)

if __name__ == '__main__':
    main()
