"""Export one inference-only checkpoint; preserve all EMA tensor bytes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_backbone_metadata(value, source, *, override=None):
    """Locate local training metadata, portable bundle metadata or a cached Hub snapshot."""
    if override is not None:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        return root
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd()/path, Path(source).resolve().parent/path]
    found = {candidate.resolve() for candidate in candidates if candidate.is_dir()}
    if len(found) > 1:
        raise ValueError(f'Ambiguous backbone metadata for {value}; provide its explicit metadata directory')
    if found:
        return found.pop()
    if not path.is_absolute() and len(str(value).split('/')) == 2:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=str(value), local_files_only=True,
            allow_patterns=['*.json', '*.model', '*.txt'])).resolve()
    raise FileNotFoundError(f'Backbone metadata not found: {value}; use --vision-backbone or --text-backbone')


def export_checkpoint(source, output, *, vision_backbone=None, text_backbone=None):
    """Write a self-contained EMA model bundle and return its checksums."""
    source, output = Path(source), Path(output)
    target = output/'model.ckpt'
    if target.exists():
        raise FileExistsError(target)
    payload = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    from jam.config import validate_transition_loss
    validate_transition_loss(payload['jam_config'].get('transition_loss'))
    output.mkdir(parents=True, exist_ok=True)
    state = payload.get('jam_ema_state')
    if not state:
        raise ValueError('requested checkpoint has no EMA')
    cfg = copy.deepcopy(payload['jam_config'])
    metadata = {}
    for section, folder in (('vision_backbone', 'dinov3'), ('instruction_conditioner', 'siglip')):
        override = vision_backbone if section == 'vision_backbone' else text_backbone
        origin = resolve_backbone_metadata(cfg[section]['name_or_path'], source, override=override)
        destination = output/'backbones'/folder
        destination.mkdir(parents=True,exist_ok=True)
        copied = []
        for path in origin.iterdir():
            if path.is_file() and path.suffix in ('.json','.model','.txt') and path.name != 'README.md':
                shutil.copyfile(path,destination/path.name)
                copied.append(path.name)
        if 'config.json' not in copied:
            raise FileNotFoundError(f'config metadata missing in {origin}')
        metadata[section] = dict(upstream_snapshot=origin.name,files=copied)
        cfg[section]['name_or_path'] = f'backbones/{folder}'
        cfg[section]['local_files_only'] = True
    # Training paths are portable defaults; learned settings and statistics stay exact.
    benchmark = cfg['data']['adapter']
    cfg['output_dir'] = f'outputs/{benchmark}'
    cfg['resume'] = None
    cfg['data']['root'] = f'datasets/{benchmark}'
    for key in ('controls_root', 'quality_report'):
        if key in cfg['data']:
            cfg['data'][key] = None
    if 'frame_cache' in cfg['data']:
        cfg['data']['frame_cache']['path'] = f'datasets/{benchmark}/_fastwam_frame_cache'
    for key in ('wandb_run_id', 'wandb_project'):
        cfg.get('logging', {})[key] = None
    exported = {k:payload[k] for k in ('jam_format_version','jam_action_stats_metadata','jam_proprio_stats_metadata','jam_action_prefix_version') if k in payload}
    stats = exported.get('jam_action_stats_metadata', {})
    delta = stats.get('command_delta')
    if delta and 'metadata' in delta:
        # The normalization buffers and statistics ID travel with the model.
        # The source file inventory belongs to the training dataset.
        spec = {key: value for key, value in delta['metadata'].items()
                if key not in ('indices', 'files', 'quality', 'bad_transitions')}
        exported['jam_action_stats_metadata'] = {
            **stats, 'command_delta': {**delta, 'metadata': spec},
        }
    exported.update(jam_config=cfg,jam_ema_state=state,
        state_dict={'model.'+k:v for k,v in state.items()},
        release_weight_selection='EMA only; both --use_ema and online branch contain identical EMA weights')
    torch.save(exported,target)
    reloaded = torch.load(target,map_location='cpu',mmap=True,weights_only=False)
    if set(reloaded['jam_ema_state']) != set(state):
        raise ValueError('export tensor keys changed')
    for name, tensor in state.items():
        actual = reloaded['jam_ema_state'][name]
        if tensor.dtype != actual.dtype or tensor.shape != actual.shape or tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() != actual.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes():
            raise ValueError(f'export changed tensor bytes: {name}')
    loop = payload.get('loops',{}).get('fit_loop',{})
    manifest = dict(schema_version=1,experiment=source.parent.name,
        original_sha256=sha256(source),exported_sha256=sha256(target),
        original_bytes=source.stat().st_size,exported_bytes=target.stat().st_size,
        ema_tensors=len(state),all_ema_tensor_bytes_identical=True,
        completed_batches=loop.get('epoch_loop.batch_progress',{}).get('total',{}).get('completed'),
        backbones=metadata,weights='EMA',checkpoint='model.ckpt')
    # Include every required backbone file's checksum, not only model.ckpt.
    manifest['files']={str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'checkpoint_manifest.json'}
    (output/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vision-backbone', type=Path, help='Explicit visual encoder metadata directory')
    parser.add_argument('--text-backbone', type=Path, help='Explicit text encoder/tokenizer metadata directory')
    args = parser.parse_args()
    manifest = export_checkpoint(args.source, args.output,
        vision_backbone=args.vision_backbone, text_backbone=args.text_backbone)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','backbones')}, indent=2))


if __name__ == '__main__':
    main()
