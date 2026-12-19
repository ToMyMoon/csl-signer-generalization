"""Verify the published M6 inventory and record one claim per held-out evaluation."""
import hashlib
import json
from pathlib import Path

import yaml

from src.training.sanity import ROOT, sha, write_json


FINAL_PROTOCOL = ROOT / "configs/final_protocol_m6.yaml"


def relative(path, root=ROOT):
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def load_freeze(path=FINAL_PROTOCOL, *, root=ROOT):
    frozen = yaml.safe_load(path.read_text(encoding="utf-8"))
    if frozen.get("stage") != "M6" or frozen.get("epoch") != 50:
        raise ValueError("Invalid final protocol")
    files = {**frozen["code_sha256"], **frozen["dataset_sha256"],
             **frozen["definition_sha256"], **frozen["v1_development_index"]}
    for entry in frozen["runs"].values():
        files[entry["config"]] = entry["config_sha256"]
    for entry in frozen["holdout"].values():
        if "training_config" in entry:
            files[entry["training_config"]] = entry["training_config_sha256"]
        files[entry["config"]] = entry["config_sha256"]
    for name, expected in files.items():
        if sha(root/name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    log = (root/"docs/experiment_log.md").read_text(encoding="utf-8")
    if frozen["log_marker"] not in log or sha(path) not in log:
        raise ValueError("Final configuration has not been recorded in the experiment log")
    roadmap = (root/"docs/project_roadmap.md").read_text(encoding="utf-8")
    decisions = roadmap.split("## 3.", 1)[1].split("## 4.", 1)[0].encode()
    if hashlib.sha256(decisions).hexdigest() != frozen["roadmap_decisions_sha256"]:
        raise ValueError("D1–D9 changed")
    return frozen


def authorize_holdout(config_path, checkpoint_path, output, *, protocol=FINAL_PROTOCOL, root=ROOT):
    frozen = load_freeze(protocol, root=root)
    cfg = relative(config_path, root)
    entries = [(key, row) for key, row in frozen["holdout"].items() if row["config"] == cfg]
    if len(entries) != 1:
        raise ValueError("This configuration is not on the frozen holdout roster")
    key, row = entries[0]
    if relative(checkpoint_path, root) != row["checkpoint"] or relative(output, root) != row["output"]:
        raise ValueError("The frozen holdout requires the roster checkpoint and output directory")
    run_root = root/frozen["output_dir"]
    ready = json.loads((run_root/"holdout_ready.json").read_text(encoding="utf-8"))
    if ready.get("freeze_sha256") != sha(protocol) or set(ready["checkpoint_sha256"]) != set(frozen["holdout"]):
        raise ValueError("The frozen development-side runs have not all been validated")
    if sha(checkpoint_path) != ready["checkpoint_sha256"][key]:
        raise ValueError("The held-out checkpoint does not match its locked hash")
    if row.get("checkpoint_sha256", ready["checkpoint_sha256"][key]) != ready["checkpoint_sha256"][key]:
        raise ValueError("Historical checkpoint differs from the original freeze")
    receipt = run_root/"holdout_receipts"/f"{key}.json"
    if receipt.exists() or Path(output).exists():
        raise FileExistsError("This held-out evaluation has already been claimed")
    training_config = root/row.get("training_config", row["config"])
    return training_config, receipt, key


def claim_holdout(receipt, key, checkpoint_path):
    receipt.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents concurrent and repeated evaluations of the same model.
    write_json(receipt, {"id":key,"checkpoint_sha256":sha(checkpoint_path),"status":"claimed"})
