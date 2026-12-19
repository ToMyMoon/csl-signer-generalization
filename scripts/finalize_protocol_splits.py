"""Publish or verify the frozen V1/V2 sequence manifests from measured features."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.inspect_public_data import new_file
from src.datasets.landmark_sequences import LandmarkSequenceDataset, collate_sequences
from src.datasets.protocol_sequences import (
    FIELDS, check_manifest, check_partition, load_split, manifest_row, read_vocabulary,
)


def csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def check_batches(dataset):
    frames = 0
    batch_size = 16
    for start in range(0, len(dataset), batch_size):
        samples = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collate_sequences(samples)
        for i, sequence in enumerate(batch['sample_id']):
            rows = dataset.groups[sequence]
            mask = batch['time_mask'][i]
            if (not np.array_equal(batch['source_rows'][i, mask], rows)
                    or not np.all(batch['source_rows'][i, ~mask] == -1)
                    or not np.array_equal(batch['source_indices'][i, mask], np.arange(len(rows)))
                    or batch['target'][i] != dataset.class_to_index[batch['class_id'][i]]):
                raise ValueError('Wrong sequence, source row, frame order or target in batch')
            frames += len(rows)
        for prefix in ('hand', 'pose'):
            xyz = batch[prefix + '_xyz']
            valid = batch[prefix + '_mask']
            if not np.isfinite(xyz).all() or np.any(xyz[~valid]) or np.any(valid[~batch['time_mask']]):
                raise ValueError('Invalid masked coordinates or padding in batch')
    return {'sequences': len(dataset), 'frames': frames}


def finalize(config, *, root=ROOT, check_only=False):
    root = Path(root)
    protocol = yaml.safe_load((root / config).read_text(encoding='utf-8'))
    folds = check_partition(protocol)
    dataset = LandmarkSequenceDataset.from_directory(root / protocol['feature_dir'])
    files = {}
    for version, spec in protocol['vocabularies'].items():
        vocab = read_vocabulary(root, spec)
        rows = [manifest_row(dataset, protocol, vocab, signer, cls)
                for signer in sorted(protocol['participants']) for cls in sorted(vocab)]
        if version == 'V2' and {r['sample_id'] for r in rows} != set(dataset.sequence_ids):
            raise ValueError('The unified features must cover exactly the complete V2 dataset')
        for role, path in spec['splits'].items():
            subset = [r for r in rows if r['signer_id'] in protocol['roles'][role]]
            check_manifest(subset, dataset, protocol, vocab, protocol['roles'][role])
            files[root / path] = csv_bytes(subset, FIELDS)
        cv_rows = [dict(r, validation_fold=str(folds[r['signer_id']]))
                   for r in rows if r['signer_id'] in folds]
        check_manifest(cv_rows, dataset, protocol, vocab, folds, folds)
        files[root / spec['cv_groups']] = csv_bytes(cv_rows, (*FIELDS, 'validation_fold'))

    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'Existing manifest differs from validated content: {path}')
        if check_only and not path.is_file():
            raise FileNotFoundError(path)
    if not check_only:
        for path, content in files.items():
            new_file(path, content)

    counts = {}
    for version in protocol['vocabularies']:
        counts[version] = {}
        for role in protocol['roles']:
            split = load_split(config, version, role, root=root, features=dataset)
            counts[version][role] = check_batches(split)
        for fold in protocol['cv_folds']:
            for role in ('train', 'val'):
                split = load_split(config, version, role, fold=fold['fold'], root=root, features=dataset)
                if {s.split('/')[0] for s in split.sequence_ids} != set(fold[role]):
                    raise ValueError('Loaded CV sequence IDs do not represent the frozen fold')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/protocol_v1.yaml')
    parser.add_argument('--check', action='store_true', help='Verify existing manifests without writing')
    args = parser.parse_args()
    print(json.dumps(finalize(args.config, check_only=args.check), indent=2))


if __name__ == '__main__':
    main()
