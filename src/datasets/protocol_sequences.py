"""Read frozen sequence manifests against their shared landmark feature version."""
from copy import copy
import csv
from pathlib import Path

import yaml

from src.datasets.landmark_sequences import LandmarkSequenceDataset


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('sample_id', 'signer_id', 'class_id', 'gloss', 'frames',
          'feature_dir', 'row_start', 'row_stop')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_vocabulary(root, spec):
    rows = read_csv(root / spec['path'])
    vocab = {r['class_id']: r for r in rows}
    if len(vocab) != len(rows) or len(vocab) != spec['classes']:
        raise ValueError('Duplicate or missing vocabulary entries')
    return vocab


def check_partition(protocol):
    roles = protocol['roles']
    all_people = [p for role in ('train', 'val', 'test') for p in roles[role]]
    if len(set(all_people)) != len(all_people) or set(all_people) != set(protocol['participants']):
        raise ValueError('Overlapping or incomplete frozen roles')
    non_test = set(roles['train']) | set(roles['val'])
    val_fold = {}
    folds = protocol['cv_folds']
    if sorted(f['fold'] for f in folds) != [1, 2, 3, 4]:
        raise ValueError('Invalid frozen fold IDs')
    for f in folds:
        val = set(f['val'])
        if (set(f['train']) != non_test - val or not val <= non_test
                or val.intersection(val_fold) or len(val) != 2):
            raise ValueError('Overlapping or incomplete frozen CV roles')
        val_fold.update({signer: f['fold'] for signer in val})
    if set(val_fold) != non_test:
        raise ValueError('Frozen CV does not cover all non-test signers')
    return val_fold


def manifest_row(features, protocol, vocab, signer, class_id):
    sequence = f"{signer}/{protocol['view']}/{class_id}"
    rows = features.groups.get(sequence)
    expected = int(vocab[class_id][f'{signer}_frames'])
    if not rows or len(rows) != expected or rows != list(range(rows[0], rows[0] + expected)):
        raise ValueError(f'Incomplete or noncontiguous feature sequence: {sequence}')
    return dict(sample_id=sequence, signer_id=signer, class_id=class_id,
                gloss=vocab[class_id]['gloss'], frames=str(expected),
                feature_dir=protocol['feature_dir'], row_start=str(rows[0]),
                row_stop=str(rows[-1] + 1))


def check_manifest(rows, features, protocol, vocab, signers, val_fold=None):
    """Validate role × class coverage, label text, and half-open global row ranges."""
    expected = {(s, c) for s in signers for c in vocab}
    if len(rows) != len(expected) or {(r['signer_id'], r['class_id']) for r in rows} != expected:
        raise ValueError('Duplicate, missing or out-of-split sequence')
    for r in rows:
        canonical = manifest_row(features, protocol, vocab, r['signer_id'], r['class_id'])
        if val_fold is not None:
            canonical['validation_fold'] = str(val_fold[r['signer_id']])
        if r != canonical:
            raise ValueError(f"Feature locator, label or fold mismatch: {r['sample_id']}")


def load_split(protocol_path, version, role, *, fold=None, sample_count=None,
               root=ROOT, features=None):
    """Load one fixed or CV split. Immutable full feature arrays retain global row IDs."""
    root = Path(root)
    protocol = yaml.safe_load((root / protocol_path).read_text(encoding='utf-8'))
    val_fold = check_partition(protocol)
    spec = protocol['vocabularies'][version]
    vocab = read_vocabulary(root, spec)
    if features is None:
        features = LandmarkSequenceDataset.from_directory(root / protocol['feature_dir'], sample_count)
    elif features.sample_count != sample_count:
        raise ValueError('Shared feature dataset uses another sampling setting')
    if fold is None:
        rows = read_csv(root / spec['splits'][role])
        check_manifest(rows, features, protocol, vocab, protocol['roles'][role])
    else:
        if fold not in val_fold.values() or role not in ('train', 'val'):
            raise ValueError('Invalid CV fold or role')
        rows = read_csv(root / spec['cv_groups'])
        check_manifest(rows, features, protocol, vocab, val_fold, val_fold)
        rows = [r for r in rows if (int(r['validation_fold']) == fold) == (role == 'val')]
    # Only selected sequence IDs can be sampled. The original loader supplies
    # masks, immutable coordinates, source-row references and temporal sampling.
    view = copy(features)
    view.sequence_ids = [r['sample_id'] for r in rows]
    view.groups = {s: features.groups[s] for s in view.sequence_ids}
    view.class_to_index = {c: i for i, c in enumerate(sorted(vocab))}
    return view
