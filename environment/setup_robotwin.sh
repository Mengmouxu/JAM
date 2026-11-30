#!/usr/bin/env bash
# Add RoboTwin to the active JAM environment.
set -euo pipefail

JAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$JAM_ROOT"
source "$JAM_ROOT/environment/checkout_source.sh"

checkout_source third_party/robotwin "${JAM_ROBOTWIN_REPOSITORY:-https://github.com/RoboTwin-Platform/RoboTwin.git}" c3ddfa8b97d5519efa828b075999bd0006778e5e
checkout_source third_party/RoboScope-Kit "${JAM_ROBOSCOPE_REPOSITORY:-https://github.com/MINT-SJTU/RoboScope-Kit.git}" 5f79ce2d1d186883039013ce977719db3f6792d5
bash environment/install_curobo.sh "$JAM_ROOT/third_party/curobo"

if ! python - <<'PY'
import json
from pathlib import Path

files = json.loads(Path("manifests/robotwin-assets.json").read_text())
raise SystemExit(0 if all((Path("third_party/robotwin") / name).is_file() for name in files) else 1)
PY
then
    python -m environment.download_robotwin_assets --robotwin third_party/robotwin
fi

python -m environment.setup_robotwin --robotwin third_party/robotwin
printf 'RoboTwin is installed. See docs/setup.md for the render preflight.\n'
