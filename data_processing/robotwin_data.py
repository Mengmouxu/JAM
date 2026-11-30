#!/usr/bin/env python3
"""Inventory, rerender, validate and merge Clean50 and Random500 data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLEAN = 'aloha-agilex_clean_50'
RANDOM = 'aloha-agilex_randomized_500'
SUBSETS = {'clean': CLEAN, 'random': RANDOM}
COUNTS = {CLEAN: 50, RANDOM: 500}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def job_key(job):
    return f"{job['task']}/{job['subset']}/episode{int(job['episode'])}"


def episode_path(root, job):
    return Path(root)/job['task']/job['subset']/f"data/episode{job['episode']}.hdf5"


def read_json(path, *, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        if default is None:
            raise
        return default


def source_files(source, job):
    path = Path(source) / job['task'] / job['subset']
    stem = f"episode{job['episode']}"
    return dict(hdf5=path/'data'/f'{stem}.hdf5', plan=path/'_traj_data'/f'{stem}.pkl',
                instruction=path/'instructions'/f'{stem}.json',
                seed=path/'seed.txt', scene=path/'scene_info.json')


def source_options(parser):
    from eval.robotwin.prepare import episode_ids

    parser.add_argument('--source', type=Path, required=True, help='Root of the original RoboTwin trajectory dataset')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-assets', type=Path,
                        default=Path(os.environ.get('JAM_ROBOTWIN_SOURCE_ASSETS',
                                                    ROOT/'datasets/robotwin_random_source_assets')),
                        help='Directory containing the historical Random500 sampler list.json')
    parser.add_argument('--tasks', nargs='+', help='Select tasks for a smaller replay run')
    parser.add_argument('--subsets', choices=tuple(SUBSETS), nargs='+', default=tuple(SUBSETS))
    parser.add_argument('--episodes', type=episode_ids, help='Original IDs or ranges, e.g. 3,8-10')


def inventory(source, *, tasks=None, subsets=tuple(SUBSETS), episodes=None, source_assets=None):
    """Check original IDs, per-episode inputs, and the historical sampler metadata."""
    from eval.robotwin.cases import OFFICIAL_TASKS

    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(f'Original dataset directory is missing: {source}')
    if tasks is None:
        tasks = OFFICIAL_TASKS
    if not tasks or len(set(tasks)) != len(tasks) or any(not re.fullmatch(r'[a-z0-9_]+', task) for task in tasks):
        raise ValueError('Provide unique RoboTwin task names')
    if not subsets or len(set(subsets)) != len(subsets):
        raise ValueError('Select each subset once')
    selected_subsets = {SUBSETS[name] for name in subsets}
    counts = {subset: count for subset, count in COUNTS.items() if subset in selected_subsets}
    selections = {subset: sorted(episodes) if episodes is not None else list(range(count))
                  for subset, count in counts.items()}
    if any(not ids or len(ids) != len(set(ids)) or ids[0] < 0 or ids[-1] >= counts[subset]
           for subset, ids in selections.items()):
        raise ValueError('Original IDs must fall within each selected subset')

    sampler = source_assets / 'list.json' if source_assets is not None else None
    sampler_digest = sha256(sampler) if sampler is not None and RANDOM in counts and sampler.is_file() else None
    rows, metadata_errors, metadata_hashes = [], [], {}
    for task in sorted(tasks):
        for subset, ids in selections.items():
            directory = source / task / subset
            seed_file, scene_file = directory/'seed.txt', directory/'scene_info.json'
            try:
                # Keep tokens indexed by original ID, including a malformed seed.
                seeds = seed_file.read_text().split()
                if len(seeds) != counts[subset]:
                    metadata_errors.append(dict(task=task, subset=subset, error=f'Found {len(seeds)} seeds'))
                metadata_hashes[seed_file.relative_to(source).as_posix()] = sha256(seed_file)
            except OSError:
                seeds = []
            try:
                scenes = read_json(scene_file)
                if not isinstance(scenes, dict):
                    raise ValueError('Scene metadata must map original episode IDs')
                metadata_hashes[scene_file.relative_to(source).as_posix()] = sha256(scene_file)
            except (OSError, ValueError):
                scenes = {}
            names = {}
            for folder in ('data', '_traj_data', 'instructions'):
                try:
                    with os.scandir(directory/folder) as entries:
                        names[folder] = {entry.name for entry in entries if entry.is_file()}
                except FileNotFoundError:
                    names[folder] = set()
            for episode in ids:
                job = dict(task=task, subset=subset, episode=episode)
                files = source_files(source, job)
                missing = [path.relative_to(source).as_posix()
                           for path in (files['hdf5'], files['plan'], files['instruction'])
                           if path.name not in names[path.parent.name]]
                try:
                    int(seeds[episode])
                except (ValueError, IndexError):
                    missing.append(f'{seed_file.relative_to(source)}#episode_{episode}')
                scene = scenes.get(f'episode_{episode}')
                if not isinstance(scene, dict) or not isinstance(scene.get('info'), dict):
                    missing.append(f'{scene_file.relative_to(source)}#episode_{episode}')
                if subset == RANDOM and source_assets is not None and sampler_digest is None:
                    missing.append(f'historical sampler metadata: {sampler}')
                rows.append(dict(**job, missing=missing))
    return dict(schema='jam.robotwin.source_inventory.v1', tasks=sorted(tasks), task_count=len(tasks),
                counts=counts, expected_episodes=len(rows), source_metadata_sha256=metadata_hashes,
                source_sampler_sha256=sampler_digest, metadata_errors=metadata_errors, episodes=rows,
                complete=not metadata_errors and not any(row['missing'] for row in rows))


def fingerprint_hdf5(path):
    """Hash array dtype/shape/C-order bytes, encoded RGB and decoded RGB separately.

    JSON attributes are included as exact scalar bytes except known local path and
    wall-clock provenance. They are not used to assert physical replay correctness.
    """
    import h5py
    import numpy as np
    from jam.data.robotwin import decode_robotwin_rgb_bytes
    arrays, pixels = {}, {}
    def sequence_digest(values):
        digest=hashlib.sha256()
        for value in values:
            data=np.asarray(value).tobytes(order='C') if not isinstance(value,(bytes,str)) else (value.encode() if isinstance(value,str) else value)
            digest.update(struct.pack('<Q',len(data)));digest.update(data)
        return digest.hexdigest()
    with h5py.File(path,'r') as f:
        def visit(name, obj):
            if not isinstance(obj,h5py.Dataset):return
            value=obj[()]
            array=np.asarray(value)
            variable=array.dtype.kind in 'OU'
            digest=sequence_digest(array.reshape(-1)) if variable else hashlib.sha256(array.tobytes(order='C')).hexdigest()
            arrays[name]=dict(shape=list(obj.shape),dtype=str(obj.dtype),sha256=digest)
            if name.endswith('/rgb') or name=='third_view_rgb':
                frames=[];shapes=[]
                for blob in value:
                    frame=decode_robotwin_rgb_bytes(blob,color_space=f.attrs.get('rgb_encoding','legacy'))
                    frames.append(frame);shapes.append(list(frame.shape))
                pixels[name]=dict(frames=len(frames),shapes=shapes,dtype='uint8',sha256=sequence_digest(frames))
        f.visititems(visit)
        # Exact identity/clock metadata only; absolute paths and elapsed time move.
        names=('schema','complete','physics_dt_s','interval_ticks','source_first_tick','source_last_tick','rgb_encoding','scene_info_json','task','episode_index','source_plan_sha256','plan_sha256','seed','jpeg_quality')
        attrs={name:repr(f.attrs[name]) for name in names if name in f.attrs}
    return dict(container_sha256=sha256(path),arrays=arrays,decoded_rgb=pixels,identity_attributes=attrs)


def compare_hdf5(left, right):
    keys=set(left['arrays'])|set(right['arrays'])
    changed=sorted(k for k in keys if left['arrays'].get(k)!=right['arrays'].get(k))
    image_keys=set(left['decoded_rgb'])|set(right['decoded_rgb'])
    changed_pixels=sorted(k for k in image_keys if left['decoded_rgb'].get(k)!=right['decoded_rgb'].get(k))
    attributes_equal=left.get('identity_attributes')==right.get('identity_attributes')
    return dict(container_bitwise_equal=left['container_sha256']==right['container_sha256'],
                non_rgb_logical_bitwise_equal=not any(k not in image_keys for k in changed) and attributes_equal,
                encoded_rgb_bitwise_equal=not any(k in image_keys for k in changed),
                logical_bitwise_equal=not changed and attributes_equal, decoded_rgb_bitwise_equal=not changed_pixels,
                changed_arrays=changed,changed_decoded_rgb=changed_pixels,identity_attributes_equal=attributes_equal)


def create_manifest(root, jobs, *, source=None, asset_manifest=None):
    """Create a relocatable fingerprint: all internal paths are relative to roots."""
    root=Path(root);rows=[];identities=set()
    for job in jobs:
        identity=job_key(job)
        if identity in identities:raise ValueError(f'Duplicate episode identity: {identity}')
        identities.add(identity)
        path=episode_path(root,job)
        row={key:job[key] for key in ('task','subset','episode')}
        row.update(path=str(path.relative_to(root)))
        try:
            row['hdf5']=fingerprint_hdf5(path)
            row['source_files']={}
            if source is not None:
                directory=Path(source)/job['task']/job['subset']
                for name in (f'data/episode{job["episode"]}.hdf5',f'_traj_data/episode{job["episode"]}.pkl',f'instructions/episode{job["episode"]}.json','seed.txt','scene_info.json'):
                    item=directory/name
                    row['source_files'][str(item.relative_to(source))]=sha256(item)
            row['status']='fingerprinted'
        except (OSError,ValueError,KeyError) as error:
            row.update(status='missing_or_invalid',error=f'{type(error).__name__}: {error}')
        rows.append(row)
    return dict(schema='jam.robotwin.handover.bytes.v1', expected_episodes=len(jobs),episodes=rows,
                bytes_complete=bool(rows) and all(row['status']=='fingerprinted' for row in rows),physical_verified=False,physical_dataset_complete=False,full_dataset_ready=False,
                complete=bool(rows) and all(row['status']=='fingerprinted' for row in rows),
                asset_manifest_sha256=sha256(asset_manifest) if asset_manifest else None,
                source_hashes_included=source is not None, scope='exact file/array/pixel identity; not independent physical replay proof')


def require_complete(manifest):
    if not manifest.get('complete') or len(manifest.get('episodes',[]))!=manifest.get('expected_episodes',len(manifest.get('episodes',[]))):
        raise ValueError('Full dataset is incomplete: missing/failed/excluded episodes cannot be declared complete')
    identities=[job_key(row) for row in manifest.get('episodes',[])]
    if len(set(identities))!=len(identities):raise ValueError('Duplicate episode identities in complete manifest')


def check_manifest(root, manifest, *, source=None, asset_manifest=None):
    errors=[];differences=[]
    try:require_complete(manifest)
    except ValueError as error:errors.append(str(error))
    if manifest.get('source_hashes_included') and source is None:errors.append('--source is required to verify original saved-plan identities')
    if manifest.get('asset_manifest_sha256'):
        if asset_manifest is None or sha256(asset_manifest)!=manifest['asset_manifest_sha256']:errors.append('asset manifest identity differs or is missing')
    for row in manifest['episodes']:
        try:
            if row.get('status')!='fingerprinted':raise ValueError('reference episode is incomplete')
            actual=fingerprint_hdf5(Path(root)/row['path']);compared=compare_hdf5(row['hdf5'],actual)
            if not all(compared[k] for k in ('logical_bitwise_equal','decoded_rgb_bitwise_equal')):
                differences.append(dict(episode=job_key(row),**compared))
            if source is not None:
                for relative,digest in row.get('source_files',{}).items():
                    if sha256(Path(source)/relative)!=digest:raise ValueError(f'Source identity differs: {relative}')
        except (OSError,ValueError,KeyError) as error:errors.append(f'{job_key(row)}: {error}')
    return dict(passed=not errors and not differences,errors=errors,differences=differences,scope='logical HDF5 arrays and decoded RGB byte equality; physical replay has a separate audit')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['prepare']:
        from data_processing.robotwin_success_only import main as prepare
        return prepare(argv[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare', help='Replay and prepare training data')
    inspect = sub.add_parser('inventory', help='Check the original episode inputs without a GPU')
    source_options(inspect)
    create = sub.add_parser('create', help='Fingerprint a complete archive')
    create.add_argument('--root', type=Path, required=True)
    create.add_argument('--source', type=Path, required=True)
    create.add_argument('--asset-manifest', type=Path)
    create.add_argument('--output', type=Path, required=True)
    check = sub.add_parser('check', help='Verify a fingerprinted archive')
    check.add_argument('--root', type=Path, required=True)
    check.add_argument('--manifest', type=Path, required=True)
    check.add_argument('--source', type=Path)
    check.add_argument('--asset-manifest', type=Path)
    check.add_argument('--output', type=Path, required=True)
    compare = sub.add_parser('compare-files', help='Compare two HDF5 recordings')
    compare.add_argument('left', type=Path)
    compare.add_argument('right', type=Path)
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'inventory':
        result = inventory(args.source, tasks=args.tasks, subsets=args.subsets, episodes=args.episodes,
                           source_assets=args.source_assets)
        ok = result['complete']
    elif args.command == 'create':
        result = create_manifest(args.root, inventory(args.source)['episodes'],
                                 source=args.source, asset_manifest=args.asset_manifest)
        ok = result['complete']
    elif args.command == 'check':
        result = check_manifest(args.root, read_json(args.manifest), source=args.source,
                                asset_manifest=args.asset_manifest)
        ok = result['passed']
    else:
        result = compare_hdf5(fingerprint_hdf5(args.left), fingerprint_hdf5(args.right))
        ok = result['logical_bitwise_equal'] and result['decoded_rgb_bitwise_equal']
    write_json(args.output, result)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
