"""Configuration, data loading, training and isolated evaluation for the GRU baseline."""
import csv
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
import yaml

from src.datasets.landmark_sequences import LandmarkSequenceDataset, collate_sequences
from src.datasets.protocol_sequences import check_partition, load_split, read_vocabulary
from src.features.landmark_augmentation import augment_sequence
from src.features.representations import representation_for
from src.models.sequence_gru import SequenceGRU
from src.training.sanity import ROOT, metrics, sha, write_json
# P03 extension begin
from src.training.legacy_provenance import matches_historical_source
# P03 extension end
# P04 extension begin
from src.training.legacy_provenance import matches_pre_region_source
# P04 extension end


PROTOCOL_SHA = "4232abcee2422356ef778f1547602c8a193f7bbd1e1f1d8488176f473ba45fe7"
TENSOR_FIELDS = ("hand_xyz", "hand_mask", "pose_xyz", "pose_mask", "time_mask", "target")
CODE = (
    "src/training/baseline.py", "src/models/sequence_gru.py", "src/features/representations.py",
    "src/features/landmark_augmentation.py", "src/datasets/landmark_sequences.py",
    "src/datasets/protocol_sequences.py", "src/training/sanity.py",
    # P03 extension begin
    "src/training/legacy_provenance.py",
    # P03 extension end
)


def check_evaluation_access(stage, split, final_test=False, fold=None):
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test split")
    if split == "test" and (stage != "M6" or not final_test):
        raise ValueError("Test evaluation requires both --final-test and stage: M6")
    if split == "test" and fold is not None:
        raise ValueError("CV excludes the test split")


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def setup(config):
    t, dataset = config["training"], config["dataset"]
    if config["stage"] not in ("M2", "M3", "M4", "M5", "M6"):
        raise ValueError("Unknown formal stage")
    if dataset["sampling"] != "full" or (config["stage"] != "M6" and dataset["vocabulary"] != "V1"):
        raise ValueError("Use complete sequences and V1 in M2–M5")
    if t["device"] != "cpu" or t["optimizer"] != "AdamW" or not t["deterministic"]:
        raise ValueError("Use AdamW and deterministic CPU")
    if t["seed"] not in (0, 1, 2) or min(t["num_threads"], t["epochs"], t["batch_size"]) < 1:
        raise ValueError("Invalid seed or training budget")
    if t["checkpoint_selection"] != "highest_val_top1_then_earliest_epoch":
        raise ValueError("Unsupported checkpoint rule")
    if t["shuffle_training_labels"] and (config["stage"] != "M2" or config.get("frozen")):
        raise ValueError("Shuffled labels are reserved for the M2 leakage control")
    a = config["augmentation"]
    if not (0 <= a["speed_jitter"] < 1 and 0 <= a["scale_jitter"] < 1
            and 0 <= a["frame_drop_probability"] <= 1 and a["translation"] >= 0
            and a["rotation_degrees"] >= 0):
        raise ValueError("Invalid augmentation values")
    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    torch.set_num_threads(t["num_threads"])
    torch.use_deterministic_algorithms(True)


def output_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to((ROOT / "outputs").resolve()) or path == ROOT / "outputs":
        raise ValueError("Outputs must stay in a new directory below outputs/")
    return path


class ProtocolData:
    """Load the frozen feature bundle once and expose only selected sequences to the model."""
    def __init__(self, config):
        dataset = config["dataset"]
        self.protocol_path = ROOT / dataset["protocol"]
        if sha(self.protocol_path) != PROTOCOL_SHA:
            raise ValueError("Frozen protocol checksum mismatch")
        self.protocol = read_config(self.protocol_path)
        check_partition(self.protocol)
        self.version = dataset["vocabulary"]
        self.spec = self.protocol["vocabularies"][self.version]
        self.vocab = read_vocabulary(ROOT, self.spec)
        self.classes = sorted(self.vocab)
        self.labels = {c: self.vocab[c]["gloss"] for c in self.classes}
        feature_dir = ROOT / self.protocol["feature_dir"]
        paths = [self.protocol_path, ROOT / self.spec["path"]]
        paths.extend(feature_dir / p for p in ("records.json", "landmarks.npz", "assigned_hands.npz"))
        self.hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
        self.features = LandmarkSequenceDataset.from_directory(feature_dir)
        self._cache = {}
        # P04 extension begin
        self.face = None
        if "face_bundle" in config["representation"]:
            from src.datasets.region_face_anchors import FaceAnchors
            self.face = FaceAnchors(config["representation"], self)
        # P04 extension end

    def selections(self, fold, split):
        ds = load_split(self.protocol_path, self.version, split, fold=fold, features=self.features)
        path = self.spec["splits"][split] if fold is None else self.spec["cv_groups"]
        metadata = dict(
            manifest=path, manifest_sha256=sha(ROOT / path),
            signers=sorted({s.split("/")[0] for s in ds.sequence_ids}), samples=len(ds),
        )
        return ds, metadata

    def samples(self, fold, split):
        key = (fold, split)
        if key not in self._cache:
            ds, info = self.selections(fold, split)
            self._cache[key] = ([ds[i] for i in range(len(ds))], info)
            # P04 extension begin
            if self.face is not None:
                self._cache[key] = ([self.face.add_to_sample(s) for s in self._cache[key][0]], info)
            # P04 extension end
        return self._cache[key]


def build_model(config, classes):
    rep = representation_for(config["representation"])
    settings = dict(config["model"])
    if settings.pop("name") != "sequence_gru":
        raise ValueError("Expected a GRU backbone")
    # P04 extension begin
    if isinstance(rep.transform, torch.nn.Module):
        from src.features.gruber_regions import RegionSequenceModel
        return RegionSequenceModel(rep.transform, SequenceGRU(rep.size, len(classes), **settings)), rep
    # P04 extension end
    return SequenceGRU(rep.size, len(classes), **settings), rep


def tensors(samples):
    batch = collate_sequences(samples)
    # P04 extension begin
    if "face_xy" in samples[0]:
        shape = batch["time_mask"].shape
        points = np.zeros((*shape, *samples[0]["face_xy"].shape[1:]), dtype=np.float32)
        masks = np.zeros(points.shape[:-1], dtype=bool)
        for i,sample in enumerate(samples):
            n = len(sample["time_mask"])
            points[i,:n],masks[i,:n] = sample["face_xy"],sample["face_mask"]
        batch.update(face_xy=points, face_mask=masks)
        return {key: torch.from_numpy(batch[key]) for key in (*TENSOR_FIELDS,"face_xy","face_mask")}
    # P04 extension end
    return {key: torch.from_numpy(batch[key]) for key in TENSOR_FIELDS}


def batches(samples, batch_size):
    for offset in range(0, len(samples), batch_size):
        yield tensors(samples[offset:offset + batch_size])


def forward(model, rep, batch):
    # P04 extension begin
    if isinstance(rep.transform, torch.nn.Module):
        return model(batch)
    # P04 extension end
    return model(rep.transform(batch), batch["time_mask"])


@torch.inference_mode()
def predict(model, rep, prepared_batches):
    model.eval()
    scores, targets, loss = [], [], 0.0
    for batch in prepared_batches:
        logits, target = forward(model, rep, batch), batch["target"]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        loss += float(F.cross_entropy(logits, target, reduction="sum"))
        scores.append(logits.cpu().numpy())
        targets.append(target.cpu().numpy())
    truth = np.concatenate(targets)
    return np.concatenate(scores), truth, loss / len(truth)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def result_metrics(logits, truth, samples, data):
    result = metrics(logits, truth, {"signer_id": [s["signer_id"] for s in samples]},
                     data.classes, data.labels)
    result.pop("scope")
    result["macro_per_class_top1"] = float(np.mean([r["top1"] for r in result["per_class"] if r["samples"]]))
    return result


# P05 extension begin
def build_formal_optimizer(model, config):
    training = config["training"]
    encoder = getattr(model, "encoder", None)
    learnable_geometry = encoder is not None and hasattr(encoder, "regularizers")
    if learnable_geometry:
        # Keep the classifier's AdamW policy. The geometry has the same LR and no decay.
        params = [{"params": model.backbone.parameters(), "weight_decay": training["weight_decay"]},
                  {"params": encoder.parameters(), "weight_decay": 0.0}]
    else:
        params = model.parameters()
    return torch.optim.AdamW(params, lr=training["learning_rate"], weight_decay=training["weight_decay"])


# P05 extension end
def fit(config_path, config=None, data=None):
    started = time.perf_counter()
    config = read_config(config_path) if config is None else config
    setup(config)
    t, a, fold = config["training"], config["augmentation"], config.get("fold")
    code_hashes = {p: sha(ROOT / p) for p in CODE}
    # P04 extension begin
    if "face_bundle" in config["representation"]:
        code_hashes.update({p:sha(ROOT/p) for p in ("src/features/gruber_regions.py",
                                                  "src/datasets/region_face_anchors.py")})
    # P04 extension end
    # P05 extension begin
    if "learnable" in config["representation"]:
        code = "src/features/learnable_regions.py"
        code_hashes[code] = sha(ROOT / code)
    # P05 extension end
    data = data or ProtocolData(config)
    train, train_info = data.samples(fold, "train")
    val, val_info = data.samples(fold, "val")
    test_signers = set(data.protocol["roles"]["test"])
    if (set(train_info["signers"]) & set(val_info["signers"])
            or test_signers & (set(train_info["signers"]) | set(val_info["signers"]))):
        raise ValueError("Signer roles overlap")
    if t["shuffle_training_labels"]:
        y = np.random.default_rng(t["seed"]).permutation([x["target"] for x in train])
        assignments = [[sample["sample_id"], int(sample["target"]), int(target)] for sample, target in zip(train, y)]
        train = [dict(s, target=target) for s, target in zip(train, y)]
    out = output_path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_bytes(Path(config_path).read_bytes())
    if t["shuffle_training_labels"]:
        write_csv(out / "shuffled_labels.csv", ["sample_id", "source_target", "shuffled_target"], assignments)
    model, rep = build_model(config, data.classes)
    # P05 extension begin
# Original:     optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    optimizer = build_formal_optimizer(model, config)
    encoder = getattr(model, "encoder", None)
    learnable_geometry = encoder is not None and hasattr(encoder, "regularizers")
    # P05 extension end
    params = sum(p.numel() for p in model.parameters())
    config_hash = sha(config_path)
    provenance = dict(features=data.hashes, train=train_info, val=val_info, class_order=data.classes, fold=fold)
    val_batches = list(batches(val, t["batch_size"]))
    original_batches = list(batches(train, t["batch_size"]))
    initial_logits, initial_truth, initial_loss = predict(model, rep, original_batches)
    initial_top1 = float((initial_logits.argmax(axis=1) == initial_truth).mean())
    rng = np.random.default_rng(t["seed"])
    aug_rng = np.random.default_rng(t["seed"])
    best_top1, best_epoch, history = -1.0, None, []

    def save_checkpoint(path, epoch, best_accuracy):
        torch.save(dict(schema_version=2, config_sha256=config_hash, fold=fold, epoch=epoch,
                        val_top1=best_accuracy, model_state=model.state_dict(),
                        data=provenance, code_sha256=code_hashes), path)

    for epoch in range(1, t["epochs"] + 1):
        model.train()
        total_loss, correct, max_norm = 0.0, 0, 0.0
        # P05 extension begin
        if learnable_geometry:
            total_ce = total_prior = total_symmetry = 0.0
        # P05 extension end
        order = rng.permutation(len(train))
        for start in range(0, len(order), t["batch_size"]):
            selected = [augment_sequence(train[i], a, aug_rng) for i in order[start:start+t["batch_size"]]]
            batch = tensors(selected)
            optimizer.zero_grad(set_to_none=True)
            logits, target = forward(model, rep, batch), batch["target"]
            loss = F.cross_entropy(logits, target)
            # P05 extension begin
            if learnable_geometry:
                prior, symmetry = encoder.regularizers()
                total_ce += float(loss.detach()) * len(selected)
                total_prior += float(prior.detach()) * len(selected)
                total_symmetry += float(symmetry.detach()) * len(selected)
                loss = loss + prior + symmetry
            # P05 extension end
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            max_norm = max(max_norm, float(norm))
            total_loss += float(loss.detach()) * len(selected)
            correct += int((logits.detach().argmax(dim=1) == target).sum())
        logits, truth, val_loss = predict(model, rep, val_batches)
        val_top1 = float((logits.argmax(axis=1) == truth).mean())
        line = dict(epoch=epoch, train_loss=total_loss/len(train), train_top1=correct/len(train),
                    val_loss=val_loss, val_top1=val_top1, max_gradient_norm=max_norm)
        # P05 extension begin
        if learnable_geometry:
            line.update(train_cross_entropy=total_ce/len(train), train_prior_penalty=total_prior/len(train),
                        train_symmetry_penalty=total_symmetry/len(train))
        # P05 extension end
        history.append(line)
        if val_top1 > best_top1:
            best_top1, best_epoch = val_top1, epoch
            save_checkpoint(out / "best.pt", epoch, val_top1)
    final_logits, final_truth, final_loss = predict(model, rep, original_batches)
    final_top1 = float((final_logits.argmax(axis=1) == final_truth).mean())
    if t["shuffle_training_labels"]:
        # Predeclared last epoch for the leakage test avoids selecting a random spike.
        save_checkpoint(out / "leakage_final.pt", t["epochs"], history[-1]["val_top1"])
    # P03 extension begin
    if config["stage"] in ("M3", "M4", "M5", "M6"):
        save_checkpoint(out / "last.pt", t["epochs"], history[-1]["val_top1"])
    # P03 extension end
    write_csv(out / "history.csv", list(history[0]), (h.values() for h in history))
    summary = dict(fold=fold, seed=t["seed"], params=params, best_epoch=best_epoch, best_val_top1=best_top1,
                   initial_train_loss=initial_loss, initial_train_top1=initial_top1,
                   final_train_loss=final_loss, final_train_top1=final_top1, data=provenance,
                   seconds=time.perf_counter()-started, config_sha256=config_hash, code_sha256=code_hashes,
                   environment=dict(device="cpu", python=platform.python_version(), torch=str(torch.__version__),
                                    numpy=np.__version__, threads=torch.get_num_threads(), deterministic=True))
    write_json(out / "training.json", summary)
    return summary


def confusion_pairs(matrix, classes, labels):
    """Combine both directions and keep the directional counts for interpretation."""
    result = []
    for i, a in enumerate(classes):
        for j in range(i+1, len(classes)):
            b = classes[j]
            ab, ba = int(matrix[i][j]), int(matrix[j][i])
            if ab + ba:
                result.append(dict(class_a=a, gloss_a=labels[a], class_b=b, gloss_b=labels[b],
                                   a_as_b=ab, b_as_a=ba, count=ab+ba))
    return sorted(result, key=lambda r: (-r["count"], r["class_a"], r["class_b"]))


def confusion_png(path, matrix, classes):
    cell = max(7, min(17, 800 // len(classes)))
    margin = 78
    side = len(classes) * cell
    image = Image.new("RGB", (margin + side + 18, margin + side + 25), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((12, 10), "Confusion matrix  |  rows: true class  /  columns: predicted class", fill="#17324f")
    max_count = max(1, int(matrix.max()))
    stride = max(1, (len(classes) + 23) // 24)
    for i, cls in enumerate(classes):
        y = margin + i * cell
        if i % stride == 0:
            draw.text((margin - 35, y + cell / 2), cls, anchor="lm", fill="#17324f")
            draw.text((margin + i * cell + cell / 2, margin - 8 - 12*(i % 2)),
                      cls, anchor="mb", fill="#17324f")
        for j, count in enumerate(matrix[i]):
            shade = int(240 - 190 * (int(count)/max_count)**0.5)
            x = margin + j * cell
            draw.rectangle((x, y, x+cell-1, y+cell-1), fill=(shade, shade+10, min(255, shade+32)))
            if count and cell >= 16:
                draw.text((x+cell/2, y+cell/2), str(count), anchor="mm", fill="white" if shade < 110 else "#132b43")
    image.save(path)


def evaluate(config_path, checkpoint_path, split, *, final_test=False, output_dir=None, config=None, data=None):
    started = time.perf_counter()
    config = read_config(config_path) if config is None else config
    fold = config.get("fold")
    check_evaluation_access(config.get("stage"), split, final_test, fold)
    # P06 extension begin
    training_config = config_path
    checkpoint_stage = config["stage"]
    if split == "test":
        from src.training.final_protocol import authorize_holdout, claim_holdout
        destination = output_path(output_dir or Path(config["output_dir"]) / "evaluation_test")
        training_config, receipt, holdout_key = authorize_holdout(config_path,checkpoint_path,destination)
        training_settings = read_config(training_config)
        checkpoint_stage = training_settings["stage"]
        if dict(training_settings,stage="M6") != config:
            raise ValueError("The final evaluation must use the checkpoint's original training configuration")
    # P06 extension end
    setup(config)
    data = data or ProtocolData(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # P06 extension begin
# Original:     if (checkpoint["schema_version"] != 2 or checkpoint["config_sha256"] != sha(config_path)
    if (checkpoint["schema_version"] != 2 or checkpoint["config_sha256"] != sha(training_config)
    # P06 extension end
            or checkpoint["fold"] != fold):
        raise ValueError("Checkpoint and configuration disagree")
    expected = checkpoint["data"]
    # P03 extension begin
# Original:     if (expected["features"] != data.hashes or expected["class_order"] != data.classes
# Original:             or any(sha(ROOT / k) != v for k, v in checkpoint["code_sha256"].items())):
    # P04 extension begin
# Original:     if config.get("stage") == "M2" and config["representation"]["name"] == "e0_hand_image_xyz":
# Original:         valid_code = all(matches_historical_source(k, v, revision="P03 extension")
# Original:                          for k, v in checkpoint["code_sha256"].items())
    # P05 extension begin
# Original:     if config.get("stage") in ("M2","M3"):
    # P06 extension begin
# Original:     if config.get("stage") in ("M2","M3","M4"):
    if checkpoint_stage in ("M2","M3","M4","M5"):
    # P06 extension end
    # P05 extension end
        # P06 extension begin
# Original:         valid_code = all(matches_pre_region_source(k,v,config["stage"])
        valid_code = all(matches_pre_region_source(k,v,checkpoint_stage)
        # P06 extension end
                         for k,v in checkpoint["code_sha256"].items())
    # P04 extension end
    else:
        valid_code = all(sha(ROOT / k) == v for k, v in checkpoint["code_sha256"].items())
    if expected["features"] != data.hashes or expected["class_order"] != data.classes or not valid_code:
    # P03 extension end
        raise ValueError("Checkpoint provenance differs from the current features or code")
    # P06 extension begin
    if split == "test":
        if checkpoint["epoch"] != 50 or fold is not None:
            raise ValueError("Holdout requires a fixed-split epoch-50 checkpoint")
        if expected["train"] != data.selections(None,"train")[1] or expected["val"] != data.selections(None,"val")[1]:
            raise ValueError("The checkpoint was not trained on the frozen fixed split")
        claim_holdout(receipt,holdout_key,checkpoint_path)
    # P06 extension end
    samples, selection = data.samples(fold, split)
    if split != "test" and expected[split] != selection:
        raise ValueError("Split manifest or selection changed since training")
    model, rep = build_model(config, data.classes)
    model.load_state_dict(checkpoint["model_state"])
    scores, truth, loss = predict(model, rep, batches(samples, config["training"]["batch_size"]))
    result = result_metrics(scores, truth, samples, data)
    if split == "val" and result["top1"] != checkpoint["val_top1"]:
        raise ValueError("Reloaded validation accuracy differs from the checkpoint")
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :min(5, len(data.classes))]
    predictions = [dict(sample_id=s["sample_id"], signer_id=s["signer_id"], true_class=s["class_id"],
                        true_gloss=data.labels[s["class_id"]], predicted_class=data.classes[row[0]],
                        predicted_gloss=data.labels[data.classes[row[0]]],
                        top5_classes=[data.classes[i] for i in row],
                        top5_glosses=[data.labels[data.classes[i]] for i in row])
                   for s, row in zip(samples, rank)]
    matrix = np.array(result["confusion_matrix"], dtype=np.int64)
    pairs = confusion_pairs(matrix, data.classes, data.labels)
    out = output_path(output_dir or Path(config["output_dir"]) / f"evaluation_{split}")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "confusion_matrix.csv", ["true_class"] + data.classes,
              ([c, *r] for c, r in zip(data.classes, matrix.tolist())))
    # P06 extension begin
# Original:     confusion_png(out / "confusion_matrix.png", matrix, data.classes)
    if split != "test":
        confusion_png(out / "confusion_matrix.png", matrix, data.classes)
    # P06 extension end
    write_json(out / "predictions.json", predictions)
    write_json(out / "confusion_pairs.json", pairs)
    result.update(split=split, fold=fold, seed=config["training"]["seed"], vocabulary=data.version,
                  epoch=checkpoint["epoch"], cross_entropy=loss, selection=selection,
                  checkpoint_sha256=sha(checkpoint_path), seconds=time.perf_counter()-started)
    write_json(out / "metrics.json", result)
    return result
