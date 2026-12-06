#!/usr/bin/env python3
"""Resolve existing dataset paths without copying/moving raw files."""
import argparse
import json
from pathlib import Path


def resolve(config_file):
    file = Path(config_file).expanduser().resolve()
    config = json.loads(file.read_text())
    root = Path(config['project_root']).expanduser()
    if not root.is_absolute():
        root = (file.parent / root).resolve()
    def convert(v):
        if isinstance(v, list):
            return [str(path(x)) for x in v]
        return str(path(v))
    def path(raw):
        p = Path(raw).expanduser()
        return p.resolve() if p.is_absolute() else (root / p).resolve()
    return {k: convert(v) for k,v in config.items() if k!='project_root'} | {'project_root':str(root)}


def verify(paths):
    expected = ['labeled_windows','ubfc','vitastress_archive','wesad','catsa_archive']
    for k in expected:
        values = paths[k] if isinstance(paths[k],list) else [paths[k]]
        for p in values:
            f=Path(p)
            status='FOUND' if f.exists() else 'MISSING'
            size=f'{f.stat().st_size:,} bytes' if f.is_file() else 'directory' if f.is_dir() else '-'
            print(f'{status:8} {k:20} {p} {size}')
    if any(not Path(p).is_file() for p in paths['labeled_windows']):
        raise SystemExit('Missing labeled NPZ; generate CATSA windows before training.')
    if not Path(paths['ubfc']).is_dir():
        raise SystemExit('UBFC directory unavailable; verify X: mapping before training.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='dataset_paths.json')
    a=ap.parse_args()
    verify(resolve(a.config))
