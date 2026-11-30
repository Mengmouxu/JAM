"""Download the pinned pretrained files used to initialize JAM training.

Released inference bundles already include their configuration/tokenizer files.
Use --metadata-only to obtain those small files without pretrained weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex


BACKBONES = {
    "small": {
        "repo_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "revision": "114c1379950215c8b35dfcd4e90a5c251dde0d32",
        "folder": "dinov3-vits16",
        "metadata": ("config.json",),
    },
    "base": {
        "repo_id": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "revision": "5931719e67bbdb9737e363e781fb0c67687896bc",
        "folder": "dinov3-vitb16",
        "metadata": ("config.json",),
    },
    "text": {
        "repo_id": "google/siglip-base-patch16-224",
        "revision": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
        "folder": "siglip-base-patch16-224",
        "metadata": ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "spiece.model"),
    },
}


def build_plan(model, output, *, metadata_only=False):
    if model not in {"small", "base"}:
        raise ValueError("model must be small or base")
    output = Path(output).expanduser().resolve()
    entries = []
    for key in (model, "text"):
        spec = BACKBONES[key]
        files = list(spec["metadata"])
        if not metadata_only:
            files.append("model.safetensors")
        entries.append({
            "repo_id": spec["repo_id"], "revision": spec["revision"],
            "directory": str(output / spec["folder"]), "files": files,
        })
    return {"model": model, "mode": "metadata" if metadata_only else "training",
            "backbones": entries, "environment_script": str(output / f"{model}.env.sh")}


def _validate_destination(entry):
    folder = Path(entry["directory"])
    marker = folder / "backbone_manifest.json"
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if any(saved.get(key) != entry[key] for key in ("repo_id", "revision")):
            raise ValueError(f"Backbone revision identity differs in {folder}; choose a new output directory")
    elif folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Nonempty backbone directory has no pinned identity: {folder}")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_backbones(model, output, *, metadata_only=False, local_files_only=False):
    plan = build_plan(model, output, metadata_only=metadata_only)
    for entry in plan["backbones"]:
        _validate_destination(entry)
    from huggingface_hub import snapshot_download

    for entry in plan["backbones"]:
        folder = Path(entry["directory"])
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "backbone_manifest.json"
        manifest = {"repo_id": entry["repo_id"], "revision": entry["revision"], "complete": False}
        marker.write_text(json.dumps(manifest, indent=2) + "\n")
        snapshot_download(repo_id=entry["repo_id"], revision=entry["revision"],
                          local_dir=folder, allow_patterns=entry["files"],
                          local_files_only=local_files_only)
        missing = [name for name in entry["files"]
                   if not (folder / name).is_file() or not (folder / name).stat().st_size]
        if missing:
            raise FileNotFoundError(f"Incomplete backbone download in {folder}: {missing}")
        manifest.update(complete=True, requested_files=entry["files"],
                        contains_pretrained_weights=(folder / "model.safetensors").is_file(),
                        sha256={name: _sha256(folder / name) for name in entry["files"]})
        marker.write_text(json.dumps(manifest, indent=2) + "\n")
    vision, text = [entry["directory"] for entry in plan["backbones"]]
    purpose = "evaluation metadata" if metadata_only else "training initialization"
    Path(plan["environment_script"]).write_text(
        f"# Pinned JAM backbone paths for {purpose}.\n"
        + f"export JAM_DINO_MODEL={shlex.quote(vision)}\n"
        + f"export JAM_TEXT_MODEL={shlex.quote(text)}\n"
    )
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("small", "base"), default="small")
    parser.add_argument("--output", type=Path, default=Path("pretrained"))
    parser.add_argument("--metadata-only", action="store_true",
                        help="Download inference configuration/tokenizer files; training mode includes pretrained weights.")
    parser.add_argument("--local-files-only", action="store_true", help="Use files already in the Hugging Face cache.")
    parser.add_argument("--dry-run", action="store_true", help="Print the pinned plan without network access or file writes.")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_plan(args.model, args.output, metadata_only=args.metadata_only), indent=2))
        return
    plan = download_backbones(args.model, args.output, metadata_only=args.metadata_only,
                              local_files_only=args.local_files_only)
    for entry in plan["backbones"]:
        print(f"{entry['repo_id']}@{entry['revision']} -> {entry['directory']}")
    if args.metadata_only:
        print("Evaluation metadata is ready. Training initialization uses the default mode with pretrained weights.")
    print(f"source {shlex.quote(plan['environment_script'])}")


if __name__ == "__main__":
    main()
