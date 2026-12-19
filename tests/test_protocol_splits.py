"""Frozen protocol rules; full artifact checks activate after M1 data exists."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from src.datasets.protocol import signer_partition,load_protocol
from scripts.finalize_protocol_splits import finalize
from src.datasets.protocol_sequences import load_split

ROOT=Path(__file__).resolve().parents[1]


class ProtocolRuleTests(unittest.TestCase):
    def test_roles_are_reproducible_and_previously_viewed_people_train(self):
        people=[f'Participant_{i:02d}' for i in range(1,11)]
        a=signer_partition(people);b=signer_partition(reversed(people))
        self.assertEqual(a,b)
        self.assertEqual(set(a['roles']['test']),{'Participant_06','Participant_07'})
        self.assertEqual(set(a['roles']['val']),{'Participant_08','Participant_10'})
        self.assertTrue(set(people[:3])<=set(a['roles']['train']))
        groups=[set(v) for v in a['roles'].values()]
        self.assertTrue(all(not groups[i]&groups[j] for i in range(3) for j in range(i+1,3)))

    def test_cv_excludes_test_and_each_non_test_person_validates_once(self):
        p=signer_partition([f'Participant_{i:02d}' for i in range(1,11)])
        validators=[]
        for fold in p['cv_folds']:
            self.assertEqual((len(fold['train']),len(fold['val'])),(6,2))
            self.assertFalse(set(fold['train'])&set(fold['val']))
            self.assertFalse(set(fold['train']+fold['val'])&set(p['roles']['test']))
            validators.extend(fold['val'])
        self.assertEqual(len(validators),len(set(validators)))
        self.assertEqual(set(validators),set(p['participants'])-set(p['roles']['test']))

    def test_actual_id_strings_cannot_be_silently_changed(self):
        people=[f'Participant_{i:02d}' for i in range(1,11)];people[-1]='Participant10'
        with self.assertRaises(ValueError):signer_partition(people)

    def test_frozen_config_and_vocabularies_match_rules(self):
        p=load_protocol(ROOT/'configs/protocol_v1.yaml')
        vocab={}
        for version,size in [('V1',47),('V2',200)]:
            with (ROOT/p['vocabularies'][version]['path']).open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),size)
            vocab[version]={r['class_id'] for r in rows}
            self.assertEqual(len(vocab[version]),size)
            self.assertTrue(all(len(r['class_id'])==4 for r in rows))
            self.assertTrue(all(int(r[s+'_frames'])>0 for r in rows for s in p['participants']))
        self.assertTrue(vocab['V1']<=vocab['V2'])
        self.assertEqual(len(vocab['V2']-vocab['V1']),153)


class ProtocolManifestTests(unittest.TestCase):
    def setUp(self):
        # Two fixture vocabularies share one feature archive. V1's first
        # class has a different target index in V2.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        config = yaml.safe_load((ROOT / 'configs/protocol_v1.yaml').read_text(encoding='utf-8'))
        config['feature_dir'] = 'features'
        classes = ('0003', '0015', '0067')
        for version, used in [('V1', classes[1:]), ('V2', classes)]:
            spec = config['vocabularies'][version]
            spec['classes'] = len(used)
            path = self.root / spec['path']
            path.parent.mkdir(parents=True)
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['class_id', 'gloss', *(p+'_frames' for p in config['participants'])])
                for c in used:
                    writer.writerow([c, '词'+c, *([classes.index(c)+1]*10)])
        (self.root / 'protocol.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        records = []
        for signer in config['participants']:
            for length, cls in enumerate(classes, 1):
                for i in range(length):
                    records.append(dict(row=len(records), sequence=f'{signer}/front/{cls}',
                                        frame_index=i, sequence_frames=length))
        directory = self.root / config['feature_dir']
        directory.mkdir()
        (directory / 'records.json').write_text(json.dumps(records), encoding='utf-8')
        n = len(records)
        np.savez(directory/'landmarks.npz', pose_xyz=np.zeros((n,1,33,3), np.float32),
                 pose_usable=np.ones((n,1,33), bool))
        np.savez(directory/'assigned_hands.npz', xyz=np.full((n,2,21,3), np.nan, np.float32),
                 usable=np.zeros((n,2,21), bool), side_to_detection=np.full((n,2), -1, np.int64))
        self.config = config
        self.counts = finalize('protocol.yaml', root=self.root)

    def test_all_splits_and_cv_load_with_original_row_and_version_labels(self):
        self.assertEqual(self.counts['V1']['train'], {'sequences': 12, 'frames': 30})
        self.assertEqual(self.counts['V2']['test'], {'sequences': 6, 'frames': 12})
        data = load_split('protocol.yaml', 'V1', 'train', root=self.root, sample_count=4)
        self.assertEqual(data[0]['sample_id'], 'Participant_01/front/0015')
        self.assertEqual(data[0]['target'], 0)
        np.testing.assert_array_equal(data[0]['source_rows'], [1,2,-1,-1])
        for f in self.config['cv_folds']:
            datasets = {r: load_split('protocol.yaml', 'V1', r, fold=f['fold'], root=self.root)
                        for r in ('train', 'val')}
            train = set(datasets['train'].sequence_ids)
            val = set(datasets['val'].sequence_ids)
            self.assertFalse(train & val)
            self.assertEqual({s.split('/')[0] for s in val}, set(f['val']))
            self.assertFalse({s.split('/')[0] for s in train | val} & set(self.config['roles']['test']))

    def test_reject_corrupt_locator_without_overwriting(self):
        path = self.root / self.config['vocabularies']['V1']['splits']['test']
        data = path.read_bytes().replace(b',features,', b',other_features,', 1)
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            load_split('protocol.yaml', 'V1', 'test', root=self.root)
        with self.assertRaises(ValueError):
            finalize('protocol.yaml', root=self.root)
        self.assertEqual(path.read_bytes(), data)

    def test_reject_missing_or_duplicate_sequence(self):
        path = self.root / self.config['vocabularies']['V1']['splits']['val']
        lines = path.read_bytes().splitlines(keepends=True)
        for changes in (lines[:-1], lines[:-1]+[lines[1]]):
            path.write_bytes(b''.join(changes))
            with self.assertRaisesRegex(ValueError, 'Duplicate, missing'):
                load_split('protocol.yaml', 'V1', 'val', root=self.root)


class PublishedManifestTests(unittest.TestCase):
    def test_actual_manifests_cover_features_and_load_all_fixed_splits(self):
        config = yaml.safe_load((ROOT/'configs/protocol_v1.yaml').read_text(encoding='utf-8'))
        paths = [ROOT / path for s in config['vocabularies'].values()
                 for path in [*s['splits'].values(), s['cv_groups']]]
        if not any(p.exists() for p in paths):
            self.skipTest('Full protocol manifests have not been published on this checkout')
        counts = finalize('configs/protocol_v1.yaml', check_only=True)
        self.assertEqual([counts['V1'][r]['sequences'] for r in ('train','val','test')], [282,94,94])
        self.assertEqual([counts['V2'][r]['sequences'] for r in ('train','val','test')], [1200,400,400])


if __name__=='__main__':unittest.main()
