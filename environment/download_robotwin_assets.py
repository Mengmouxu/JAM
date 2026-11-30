"""Download only pinned official asset archives into an external RoboTwin checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from huggingface_hub import hf_hub_download

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robotwin',type=Path,required=True)
    args=p.parse_args();sim=args.robotwin.expanduser().resolve()
    if not (sim/'envs').is_dir():raise ValueError('provide an external RoboTwin checkout')
    manifest=json.loads((ROOT/'manifests/official-asset-download.json').read_text())
    assets=sim/'assets';assets.mkdir(exist_ok=True)
    for row in manifest['archives']:
        path=Path(hf_hub_download(manifest['repo'],row['path'],repo_type='dataset',revision=manifest['revision']))
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
        if path.stat().st_size!=row['bytes'] or digest.hexdigest()!=row['sha256']:
            raise ValueError(f'archive checksum mismatch: {row["path"]}')
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not (assets/name).resolve().is_relative_to(assets):raise ValueError('unsafe archive member')
            archive.extractall(assets)
    print('Official assets extracted. Continue with environment/setup_robotwin.py.')


if __name__=='__main__':main()
