"""Portable, sealed inputs for the native official RoboTwin selection protocol.

This module is standard-library only. Loading a case set checks its task files;
it never imports the simulator, a model, or CUDA. Integrity is not physics proof.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile


OFFICIAL_ROBOTWIN_COMMIT = "c3ddfa8b97d5519efa828b075999bd0006778e5e"
OFFICIAL_EVAL_SHA256 = "8b16c766a9c401163418b425e413ebe7f4127d6b132b9c7c4d6b6f8752d57681"
SUITES = ("demo_clean", "demo_randomized")
# Pinned RoboScope Kit benchmark-manifest.json's authoritative task population.
# Keep the list local so checking saved inputs needs no external Kit checkout.
OFFICIAL_TASKS = (
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block",
    "handover_mic", "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad",
    "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
    "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
    "place_cans_plasticbox", "place_container_plate", "place_dual_shoes", "place_empty_cup",
    "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
    "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
    "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle_horizontally", "shake_bottle", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
)
MANIFEST_KEYS = {
    "schema_version", "protocol_id", "suite", "evaluation_seed", "episodes_per_task",
    "tasks", "runtime_identity", "records", "case_set_sha256",
}
RECORD_KEYS = {
    "task", "episode_id", "seed", "instruction", "instruction_sha256", "episode_info",
    "case_sha256",
}


def digest_json(value) -> str:
    """SHA256 of sorted, compact UTF-8 JSON, rejecting non-finite numbers."""
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_write_bytes(path, data):
    """Publish a fully written file using a temporary file in its own directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as target:
            temporary = Path(target.name)
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def seal_manifest(manifest) -> dict:
    """Return a deep copy with the canonical case-set digest; records stay exact."""
    sealed = deepcopy(manifest)
    sealed.pop("case_set_sha256", None)
    sealed["case_set_sha256"] = digest_json(sealed)
    return sealed


def _integer(value, *, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def validate_manifest(manifest, *, require_full=False) -> dict:
    """Validate sealed JSON and the exact task/trial population it declares.

    A task marker or a smoke set can be internally complete while still failing
    ``require_full``. A formal suite always requires these exact 50 tasks × 100.
    File integrity is additionally checked by ``load_manifest``.
    """
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        raise ValueError("case manifest has missing or unknown keys")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("unsupported case schema_version")
    suite = manifest["suite"]
    if suite not in SUITES:
        raise ValueError(f"unsupported suite: {suite!r}")
    evaluation_seed = _integer(manifest["evaluation_seed"], name="evaluation_seed")
    expected_protocol = f"robotwin-official-{suite}-seed{evaluation_seed}-native-v1"
    if manifest["protocol_id"] != expected_protocol:
        raise ValueError(f"case protocol_id must be {expected_protocol!r}")
    episodes = _integer(manifest["episodes_per_task"], name="episodes_per_task", minimum=1)
    tasks = manifest["tasks"]
    if (not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) for t in tasks)
            or len(set(tasks)) != len(tasks) or not set(tasks).issubset(OFFICIAL_TASKS)):
        raise ValueError("case tasks must be a unique subset of the exact official task set")
    if require_full and (set(tasks) != set(OFFICIAL_TASKS) or episodes != 100):
        raise ValueError("full official population requires the exact 50 tasks × 100 episodes")
    identity = manifest["runtime_identity"]
    if not isinstance(identity, dict) or identity.get("task_config") != suite:
        raise ValueError("runtime task_config does not match the suite")
    if identity.get("robotwin_commit") != OFFICIAL_ROBOTWIN_COMMIT:
        raise ValueError("runtime source commit is not the pinned official RoboTwin commit")
    if identity.get("official_eval_sha256") != OFFICIAL_EVAL_SHA256:
        raise ValueError("runtime official evaluation source SHA256 differs")
    for name in ("environment", "qualification"):
        if not isinstance(identity.get(name), dict) or not identity[name]:
            raise ValueError(f"runtime identity lacks {name}")
    for name in ("task_config_sha256", "asset_manifest_sha256"):
        value = identity.get(name)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"runtime identity lacks {name}")

    records = manifest["records"]
    if not isinstance(records, list) or len(records) != len(tasks) * episodes:
        raise ValueError("case record population is incomplete")
    by_task = {task: {} for task in tasks}
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ValueError("case record has missing or unknown keys")
        task = record["task"]
        if task not in by_task:
            raise ValueError(f"record task is outside the declared task population: {task!r}")
        trial = _integer(record["episode_id"], name="episode_id")
        if trial >= episodes or trial in by_task[task]:
            raise ValueError(f"duplicate or out-of-range trial for {task}: {trial}")
        _integer(record["seed"], name="case seed", minimum=100000 * (1 + evaluation_seed))
        text = record["instruction"]
        if not isinstance(text, str) or not text:
            raise ValueError("selected instruction must be non-empty text")
        if record["instruction_sha256"] != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise ValueError(f"selected instruction SHA256 differs for {task}/{trial}")
        info = record["episode_info"]
        if not isinstance(info, dict) or not isinstance(info.get("info"), dict):
            raise ValueError("case must preserve the full episode_info with its info dictionary")
        body = {k: v for k, v in record.items() if k != "case_sha256"}
        if record["case_sha256"] != digest_json(body):
            raise ValueError(f"case SHA256 differs for {task}/{trial}")
        by_task[task][trial] = record
    for task, trials in by_task.items():
        if set(trials) != set(range(episodes)):
            raise ValueError(f"incomplete trial population for {task}")
        seeds = [trials[trial]["seed"] for trial in range(episodes)]
        if any(left >= right for left, right in zip(seeds, seeds[1:])):
            raise ValueError(f"case seeds must be unique and strictly increasing for {task}")
    body = {k: v for k, v in manifest.items() if k != "case_set_sha256"}
    if manifest["case_set_sha256"] != digest_json(body):
        raise ValueError("case-set SHA256 differs")
    return manifest


def write_manifest(path, manifest):
    """Validate before atomically publishing the final marker."""
    validate_manifest(manifest)
    atomic_write_bytes(path, json_bytes(manifest))


def _validate_task_artifacts(root, manifest):
    if len(manifest["tasks"]) != 1:
        raise ValueError("a task artifacts index must describe exactly one task")
    raw = (root / "artifacts.json").read_bytes()
    index = json.loads(raw)
    if raw != json_bytes(index):
        raise ValueError("task artifacts index bytes differ from canonical serialization")
    body = {k: v for k, v in index.items() if k != "artifacts_sha256"}
    if index.get("artifacts_sha256") != digest_json(body):
        raise ValueError("task artifacts index SHA256 differs")
    task = manifest["tasks"][0]
    if (index.get("schema_version") != 1 or index.get("task") != task
            or index.get("case_set_sha256") != manifest["case_set_sha256"]):
        raise ValueError("task artifacts identity differs from the case marker")
    records = sorted(manifest["records"], key=lambda record: record["episode_id"])
    expected = {"seed.txt", "qualification.jsonl"}
    expected.update(f"instructions/episode{r['episode_id']}.json" for r in records)
    files = index.get("files")
    if not isinstance(files, dict) or set(files) != expected:
        raise ValueError("task artifacts population is incomplete")
    for name, wanted in files.items():
        if file_sha256(root / name) != wanted:
            raise ValueError(f"task artifact file SHA256 differs: {task}/{name}")
    try:
        seeds = [int(value) for value in (root / "seed.txt").read_text().split()]
    except ValueError as error:
        raise ValueError("task seed.txt contains invalid seeds") from error
    if seeds != [record["seed"] for record in records]:
        raise ValueError("task seed.txt differs from the case records")

    entries = [json.loads(line) for line in (root / "qualification.jsonl").read_text().splitlines()]
    accepted = []
    start = 100000 * (1 + manifest["evaluation_seed"])
    for offset, entry in enumerate(entries):
        if len(accepted) == len(records):
            raise ValueError("qualification ledger continues after its complete accepted population")
        if (entry.get("seed") != start + offset or entry.get("trial") != len(accepted)
                or type(entry.get("accepted")) is not bool
                or not {"stage", "exception_type", "exception_repr", "traceback"}.issubset(entry)):
            raise ValueError("qualification ledger candidate/trial population differs")
        if entry["accepted"]:
            if (entry["stage"] != "complete" or entry.get("initialization_unstable") is not False
                    or any(entry[name] is not None for name in ("exception_type", "exception_repr", "traceback"))
                    or "terminal_exception" in entry):
                raise ValueError("accepted qualification ledger entry lacks consistent successful completion")
            accepted.append(entry)
    if len(accepted) != len(records):
        raise ValueError("qualification ledger has an incomplete accepted case population")
    for record, entry in zip(records, accepted):
        name = f"instructions/episode{record['episode_id']}.json"
        if (entry["seed"] != record["seed"] or entry.get("case_sha256") != record["case_sha256"]
                or entry.get("instruction_file_sha256") != files[name]):
            raise ValueError("accepted qualification ledger record differs")
        payload = json.loads((root / name).read_text(encoding="utf-8"))
        if (payload.get("instruction") != record["instruction"]
                or payload.get("instruction_sha256") != record["instruction_sha256"]
                or record["instruction"] not in payload.get("seen", [])):
            raise ValueError("saved selected instruction differs from its case")


def load_manifest(path, *, require_full=False, verify_artifacts=True) -> dict:
    """Read and validate the case records, optionally auditing the archive receipts."""
    path = Path(path)
    manifest = validate_manifest(json.loads(path.read_text(encoding="utf-8")), require_full=require_full)
    if not verify_artifacts:
        return manifest
    if (path.parent / "artifacts.json").is_file():
        _validate_task_artifacts(path.parent, manifest)
    else:
        for task in manifest["tasks"]:
            child = load_manifest(path.parent / task / "cases.json")
            for name in ("protocol_id", "suite", "evaluation_seed", "episodes_per_task", "runtime_identity"):
                if child[name] != manifest[name]:
                    raise ValueError(f"task marker {name} differs for {task}")
            if child["tasks"] != [task]:
                raise ValueError(f"task marker declares the wrong task: {task}")
            records = [record for record in manifest["records"] if record["task"] == task]
            if sorted(child["records"], key=lambda r: r["episode_id"]) != sorted(records, key=lambda r: r["episode_id"]):
                raise ValueError(f"root and task case records differ for {task}")
    return manifest
