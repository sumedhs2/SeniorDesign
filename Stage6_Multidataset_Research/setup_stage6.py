#!/usr/bin/env python3
"""One-command Stage 6 dataset preparation for a Linux SSH/Jupyter machine.

Reuses existing WESAD .pkl files. Downloads the public PhysioNet induced-stress
ZIP only if missing. Optional opt-in original WESAD download is ~2.5 GB.

  python setup_stage6.py --search-root "$HOME" --build
  python setup_stage6.py --wesad-dir /path/to/WESAD --build --train
  python setup_stage6.py --search-root "$HOME" --download-wesad --build

Only trust original-source WESAD pickle files. This is research code and the
labels represent lab protocol conditions, NOT PTSD events.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
import requests

HERE = Path(__file__).resolve().parent
DATASETS = HERE / 'data' / 'datasets'
INDUCED_NAME = 'wearable-device-dataset-1.0.1.zip'
INDUCED_URL = 'https://physionet.org/content/wearable-device-dataset/get-zip/1.0.1/'
WESAD_URL = 'https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download'
SKIP_DIRS = {'.git', '.cache', '.conda', 'node_modules', '__pycache__', '.venv', 'venv', 'site-packages', '.local'}
SUBJECTS = {2,3,4,5,6,7,8,9,10,11,13,14,15,16,17}


def subject_files(root: Path):
    return {i: root / f'S{i}' / f'S{i}.pkl' for i in SUBJECTS
            if (root / f'S{i}' / f'S{i}.pkl').is_file()}


def find_wesad(root: Path, maxdepth: int):
    """Find the most complete WESAD folder; do not crawl entire network storage."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        return None, {}
    best, found = None, {}
    for current, dirs, files in os.walk(root):
        path = Path(current)
        depth = len(path.relative_to(root).parts)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.')] if depth < maxdepth else []
        # A root typically contains one or more subject directories.
        candidate = path
        if any((candidate / f'S{i}' / f'S{i}.pkl').is_file() for i in (2, 3, 17)):
            sf = subject_files(candidate)
            if len(sf) > len(found):
                best, found = candidate, sf
                if len(found) == len(SUBJECTS):
                    break
    return best, found


def find_induced(searchroot: Path, maxdepth: int):
    # Choose local copy first; avoid downloading 70 MB repeatedly.
    for candidate in (HERE.parent / INDUCED_NAME, HERE / INDUCED_NAME, DATASETS / INDUCED_NAME):
        if candidate.exists() and zipfile.is_zipfile(candidate):
            return candidate
    searchroot = searchroot.expanduser().resolve()
    for current, dirs, files in os.walk(searchroot):
        path = Path(current)
        depth = len(path.relative_to(searchroot).parts)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.')] if depth < maxdepth else []
        if INDUCED_NAME in files:
            candidate = path / INDUCED_NAME
            if zipfile.is_zipfile(candidate):
                return candidate
    return None


def download_zip(url: str, dest: Path, *, min_bytes: int = 100_000):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes and zipfile.is_zipfile(dest):
        print('Already downloaded:', dest)
        return dest
    tmp = dest.with_suffix(dest.suffix + '.part')
    # Restart partial downloads rather than accidentally concatenate a full response
    # to a partial ZIP. This is safe but not resumable across dropped connections.
    headers = {'User-Agent': 'ISU-Senior-Design-Dataset-Prep/1.0'}
    print('Downloading official archive:', url)
    with requests.get(url, stream=True, timeout=(30, 180), headers=headers, allow_redirects=True) as response:
        response.raise_for_status()
        content_type = response.headers.get('Content-Type', '')
        if 'text/html' in content_type.lower():
            raise RuntimeError(f'Got an HTML page, not a ZIP from {response.url}; visit the dataset site.')
        with tmp.open('wb') as output:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    output.write(chunk)
    if tmp.stat().st_size < min_bytes or not zipfile.is_zipfile(tmp):
        raise RuntimeError(f'Invalid ZIP download: {tmp} (check campus network and access permissions)')
    tmp.replace(dest)
    print('Saved:', dest, f'({dest.stat().st_size/1e6:.1f} MB)')
    return dest


def extract_wesad_pickles(archive: Path, destroot: Path):
    """Extract only the 15 synchronized subject files, not the giant chest TXT files."""
    destroot.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            clean = member.filename.replace('\\', '/')
            match = re.search(r'(?:^|/)S(\d+)/S\1\.pkl$', clean)
            if not match:
                continue
            num = int(match.group(1))
            if num not in SUBJECTS:
                continue
            target = destroot / f'S{num}' / f'S{num}.pkl'
            if target.exists() and target.stat().st_size == member.file_size:
                count += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix('.pkl.part')
            with z.open(member) as src, part.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
            if part.stat().st_size != member.file_size:
                raise RuntimeError(f'Incomplete extraction: {target}')
            part.replace(target)
            count += 1
            print('Extracted:', target)
    if count == 0:
        raise RuntimeError('WESAD ZIP did not contain expected S2/S2.pkl files')
    print(f'WESAD synchronized pickle files available: {count}/{len(SUBJECTS)}')
    return destroot


def run(cmd):
    print('\n$', ' '.join(map(str, cmd)), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=HERE, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--wesad-dir', type=Path, help='Existing directory with S2/S2.pkl, S3/S3.pkl etc.')
    p.add_argument('--search-root', type=Path, default=Path.home(), help='Find local WESAD and existing PhysioNet ZIP here')
    p.add_argument('--max-search-depth', type=int, default=6)
    p.add_argument('--download-wesad', action='store_true', help='Opt in to ~2.5 GB original WESAD archive')
    p.add_argument('--no-download-induced', action='store_true', help='Skip automatic ~70 MB PhysioNet ZIP download')
    p.add_argument('--build', action='store_true', help='Create combined raw-window .npz')
    p.add_argument('--train', action='store_true', help='Train CNN (also implies --build)')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    if args.max_search_depth < 0 or args.max_search_depth > 15:
        p.error('--max-search-depth must be between 0 and 15')
    if args.wesad_dir:
        wesad = args.wesad_dir.expanduser().resolve()
        sf = subject_files(wesad)
        if not sf:
            p.error(f'No S*/S*.pkl files in --wesad-dir {wesad}')
    else:
        wesad, sf = find_wesad(args.search_root, args.max_search_depth)

    if args.download_wesad and len(sf) < len(SUBJECTS):
        print('NOTICE: Original WESAD ZIP is approximately 2.5 GB and may need several GB free disk space.')
        archive = download_zip(WESAD_URL, DATASETS / 'WESAD.zip', min_bytes=500_000_000)
        wesad = extract_wesad_pickles(archive, DATASETS / 'WESAD')
        sf = subject_files(wesad)

    print('WESAD:', wesad if wesad else 'not found')
    print('WESAD subjects:', f'{len(sf)}/{len(SUBJECTS)}', sorted(sf))
    if not sf:
        print('WARNING: No WESAD synchronized subject files found; any new raw windows will be induced-only.')
    elif len(sf) < len(SUBJECTS):
        print('WARNING: partial WESAD corpus; model generalization may be unreliable.')

    induced = find_induced(args.search_root, args.max_search_depth)
    if induced is None and not args.no_download_induced:
        induced = download_zip(INDUCED_URL, DATASETS / INDUCED_NAME, min_bytes=1_000_000)
    print('Induced-stress ZIP:', induced if induced else 'not found')
    print('Existing packaged raw sample:', HERE / 'data' / 'raw_windows.npz')

    if not (args.build or args.train):
        print('\nPreparation status only. Add --build to create combined training windows, or --train to train.')
        return
    if not (sf or induced):
        raise SystemExit('No raw dataset located. Supply --wesad-dir or permit a public download.')
    out = HERE / 'data' / 'raw_windows_all.npz'
    cmd = [sys.executable, HERE / 'build_raw_windows.py']
    if sf:
        cmd += ['--wesad-dir', wesad]
    if induced:
        cmd += ['--induced', induced]
    cmd += ['--induced-labels', HERE / 'data' / 'induced_labeled_features.csv', '--out', out]
    run(cmd)
    if args.train:
        run([sys.executable, HERE / 'train_raw_fusion.py', '--data', out,
             '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
             '--out', HERE / 'results' / 'raw_fusion_combined'])

if __name__ == '__main__':
    main()
