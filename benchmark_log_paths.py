#!/usr/bin/env python3
"""Shared campaign directory and collision-safe TXT allocation (Linux)."""
import argparse
import fcntl
import os
import re
from datetime import datetime
from pathlib import Path


def campaign(run_id='', explicit='', root='.'):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not run_id:
        # Without --id, make an independent campaign.
        p = root / ('idauto_' + datetime.now().strftime('%m%d%H%M%S_%f'))
        p.mkdir()
        return p
    if not re.fullmatch(r'[0-9]+', str(run_id)):
        raise ValueError('--id must be a nonnegative integer')
    with (root / '.benchmark_campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        matches = sorted(p for p in root.glob(f'id{run_id}_*') if p.is_dir() and re.fullmatch(rf'id{run_id}_[0-9]{{8}}', p.name))
        if len(matches) > 1:
            raise ValueError(f'Multiple directories for id{run_id}: specify --output-dir/LOG_DIR explicitly')
        if matches:
            return matches[0]
        p = root / f'id{run_id}_{datetime.now():%m%d%H%M}'
        p.mkdir()
        return p


def reserve(base, model, dataset, kind, layout, tc, name=''):
    model = {'ConvNet':'Conv', 'ViT':'ViT', 'ResNet18':'ResNet18', 'VGG11':'VGG11'}[model]
    dataset = {'CIFAR10':'Cifar', 'Tiny':'Tiny', 'ImageNet':'ImageNet'}[dataset]
    directory = Path(base) / model / dataset
    directory.mkdir(parents=True, exist_ok=True)
    label = re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('._-')
    stem = f'{kind}_{layout.upper()}_TC{tc.upper()}' + (f'_{label}' if label else '')
    stamp = datetime.now().strftime('%d%H%M')
    i = 0
    while True:
        suffix = '' if i == 0 else f'_{stamp}' if i == 1 else f'_{stamp}_{i}'
        path = directory / f'{stem}{suffix}.txt'
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            os.close(fd)
            return path
        except FileExistsError:
            i += 1


def csv_path(txt, suffix='summary'):
    txt = Path(txt)
    directory = txt.parent / 'csv'
    directory.mkdir(exist_ok=True)
    return directory / f'{txt.stem}_{suffix}.csv'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('campaign'); c.add_argument('id'); c.add_argument('explicit'); c.add_argument('root')
    r = sub.add_parser('reserve')
    for arg in ('base','model','dataset','kind','layout','tc','name'): r.add_argument(arg)
    c = sub.add_parser('csv'); c.add_argument('txt'); c.add_argument('suffix')
    a = p.parse_args()
    if a.action == 'campaign': print(campaign(a.id,a.explicit,a.root))
    elif a.action == 'reserve': print(reserve(a.base,a.model,a.dataset,a.kind,a.layout,a.tc,a.name))
    else: print(csv_path(a.txt,a.suffix))
