#!/usr/bin/env bash
# Provision the pinned native LIBERO runtime in the selected JAM environment.
set -euo pipefail

JAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
LIBERO_REF="8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_REPOSITORY="${JAM_LIBERO_REPOSITORY:-https://github.com/Lifelong-Robot-Learning/LIBERO.git}"
PYTHON_BIN="python"
SKIP_INSTALL=false

usage() {
    cat <<'EOF'
Usage: bash environment/setup_libero.sh [--python /path/to/python] [--skip-install]

Run after activating jam. Installs LIBERO dependencies and writes its path
configuration under .env/libero/. Set LIBERO_CONFIG_PATH to use another
configuration directory. --skip-install reuses installed dependencies.
JAM_LIBERO_REPOSITORY can point to a mirror of the pinned Git revision.
EOF
}

fail() { printf 'LIBERO setup: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            [[ $# -ge 2 ]] || fail "--python needs an executable"
            PYTHON_BIN="$2"
            shift 2
            ;;
        --skip-install) SKIP_INSTALL=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; fail "unknown argument: $1" ;;
    esac
done

command -v git >/dev/null || fail "git is required"
command -v "$PYTHON_BIN" >/dev/null || fail "Python executable not found: $PYTHON_BIN"
source "$JAM_ROOT/environment/checkout_source.sh"
checkout_source "$JAM_ROOT/third_party/LIBERO" "$LIBERO_REPOSITORY" "$LIBERO_REF"
if [[ -n "$(git -C "$JAM_ROOT/third_party/LIBERO" status --porcelain --untracked-files=no)" ]]; then
    fail "the LIBERO checkout has tracked local modifications"
fi
if [[ "$SKIP_INSTALL" == false ]]; then
    "$PYTHON_BIN" -m pip install -c "$JAM_ROOT/requirements.txt" -r "$JAM_ROOT/environment/libero-requirements.txt"
fi

JAM_CONFIG_DIR="${LIBERO_CONFIG_PATH:-$JAM_ROOT/.env/libero}"
"$PYTHON_BIN" - "$JAM_ROOT" "$JAM_CONFIG_DIR" <<'PY'
import json
import os
from pathlib import Path
import shlex
import sys

root = Path(sys.argv[1]).resolve()
config_dir = Path(sys.argv[2]).expanduser().resolve()
benchmark = root / "third_party/LIBERO/libero/libero"
config = {
    "benchmark_root": str(benchmark),
    "bddl_files": str(benchmark / "bddl_files"),
    "init_states": str(benchmark / "init_files"),
    "assets": str(benchmark / "assets"),
    "datasets": str(Path(os.environ.get("JAM_LIBERO_DATA", root / "datasets/LIBERO-fastwam")).expanduser().resolve()),
}
config_dir.mkdir(parents=True, exist_ok=True)
config_file = config_dir / "config.yaml"
if config_file.exists():
    try:
        saved = json.loads(config_file.read_text())
    except json.JSONDecodeError:
        import yaml
        saved = yaml.safe_load(config_file.read_text())
    if saved != config:
        raise SystemExit(f"Existing LIBERO config has different paths: {config_file}. Choose another LIBERO_CONFIG_PATH.")
else:
    # JSON is also valid YAML and needs no simulator import or interactive setup.
    config_file.write_text(json.dumps(config, indent=2) + "\n")
script = "# Source after activating the JAM environment.\n" + f"export LIBERO_CONFIG_PATH={shlex.quote(str(config_dir))}\n"
environment_file = config_dir / "env.sh"
environment_file.write_text(script)
print("Apply these LIBERO paths to your current shell:")
print(f"source {shlex.quote(str(environment_file))}")
PY
